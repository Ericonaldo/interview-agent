"""
Tensor Parallel (TP) 训练示例 — 与 `train_fsdp.py` 同结构的 toy 训练脚本。

布局（Megatron 风格 MLP 子模块）：
- 每个 `MLPBlock` 内：`fc1` 列切、`fc2` 行切；`fc2` 之后激活在 TP 组内为 Replicate，便于 `LayerNorm`。
- `embed` / `head` 不做 TP（小层、且避免「Colwise → Colwise」之间缺 Rowwise 的 layout 断裂）。
  生产里常对 `head` 做 `ColwiseParallel(output_layouts=Replicate())` 或 vocab parallel CE。

并行拓扑：
- 2D DeviceMesh：`(dp, tp)`。同一 `dp` 组内各 `tp` rank 吃同一批数据；数据按 `dp` 维用 `DistributedSampler` 划分。

运行（示例：2×2 = 4 卡，TP=2）：
  TP_SIZE=2 torchrun --standalone --nproc_per_node=4 train_tp.py

依赖：PyTorch >= 2.3，CUDA + NCCL。
"""

from __future__ import annotations

import os

import torch
import torch.nn as nn
import torch.distributed as dist
from torch.utils.data import DataLoader, Dataset, DistributedSampler

from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.tensor.parallel import (
    ColwiseParallel,
    RowwiseParallel,
    parallelize_module,
)


# -------------------------
# 1) init / cleanup
# -------------------------
def setup():
    dist.init_process_group(backend="nccl")
    rank = dist.get_rank()
    local_rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local_rank)
    device = torch.device("cuda", local_rank)
    return rank, local_rank, device


def cleanup():
    dist.destroy_process_group()


# -------------------------
# 2) dummy dataset
# -------------------------
class RandomSequenceDataset(Dataset):
    def __init__(self, n_samples=10000, seq_len=32, in_dim=128, n_classes=10):
        self.x = torch.randn(n_samples, seq_len, in_dim)
        self.y = torch.randint(0, n_classes, (n_samples,))

    def __len__(self):
        return self.x.size(0)

    def __getitem__(self, idx):
        return self.x[idx], self.y[idx]


# -------------------------
# 3) model（block 内结构适配 Colwise → Rowwise）
# -------------------------
class MLPBlock(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.fc1 = nn.Linear(d, 4 * d)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(4 * d, d)
        self.norm = nn.LayerNorm(d)

    def forward(self, x):
        # fc1 Colwise → fc2 Rowwise 后本 rank 上为完整 hidden，再做 LN
        h = self.fc2(self.act(self.fc1(x)))
        return self.norm(h)


class ToyClassifierTP(nn.Module):
    def __init__(self, in_dim=128, d_model=256, n_blocks=6, n_classes=10):
        super().__init__()
        self.embed = nn.Linear(in_dim, d_model)
        self.blocks = nn.ModuleList([MLPBlock(d_model) for _ in range(n_blocks)])
        self.norm = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, n_classes)

    def forward(self, x):
        # x: [B, T, in_dim]，embed 输出在 TP 维上 replicate，供第一个 Colwise fc1 使用
        x = self.embed(x)
        for blk in self.blocks:
            x = blk(x)
        x = self.norm(x)
        x = x.mean(dim=1)
        return self.head(x)


def build_tp_model(model: nn.Module, tp_mesh, device: torch.device) -> nn.Module:
    model = model.to(device)
    plan = {}
    for i in range(len(model.blocks)):
        plan[f"blocks.{i}.fc1"] = ColwiseParallel()
        plan[f"blocks.{i}.fc2"] = RowwiseParallel()
    parallelize_module(model, tp_mesh, plan)
    return model


# -------------------------
# 4) training loop
# -------------------------
def train():
    rank, local_rank, device = setup()
    world = dist.get_world_size()
    tp_size = int(os.environ.get("TP_SIZE", "2"))
    if world % tp_size != 0:
        raise ValueError(f"world_size={world} must be divisible by TP_SIZE={tp_size}")
    dp_size = world // tp_size

    mesh = init_device_mesh("cuda", (dp_size, tp_size), mesh_dim_names=("dp", "tp"))
    tp_mesh = mesh["tp"]
    # 同一 dp 组内所有 tp rank 使用相同 dp 坐标，从而拿到同一 mini-batch
    dp_rank = mesh.get_local_rank("dp")
    tp_rank = mesh.get_local_rank("tp")

    # TP 分片前各 rank 必须是同一组全局权重；勿用 rank 区分 seed
    torch.manual_seed(42)

    dataset = RandomSequenceDataset()
    sampler = DistributedSampler(
        dataset,
        num_replicas=dp_size,
        rank=dp_rank,
        shuffle=True,
        drop_last=True,
    )

    loader = DataLoader(
        dataset,
        batch_size=32,
        sampler=sampler,
        num_workers=2,
        pin_memory=True,
    )

    model = build_tp_model(ToyClassifierTP(), tp_mesh, device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-2)

    epochs = 3
    model.train()

    for epoch in range(epochs):
        sampler.set_epoch(epoch)
        running_loss = 0.0

        for step, (x, y) in enumerate(loader):
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)

            logits = model(x)
            loss = criterion(logits.float(), y)

            loss.backward()
            optimizer.step()

            # 同一 (dp,·) 组内各 tp rank 的 loss 相同，只计一次避免日志/聚合翻倍
            if tp_rank == 0:
                running_loss += loss.item()

            if step % 50 == 0 and rank == 0:
                print(f"[epoch={epoch} step={step}] loss={loss.item():.4f}")

        loss_tensor = torch.tensor(running_loss, device=device)
        dist.all_reduce(loss_tensor, op=dist.ReduceOp.SUM)
        avg_loss = loss_tensor.item() / dp_size

        if rank == 0:
            print(f"Epoch {epoch} loss_sum_over_dp / dp_size = {avg_loss:.4f}")

    cleanup()


if __name__ == "__main__":
    train()
