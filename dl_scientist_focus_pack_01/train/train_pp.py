"""
Pipeline Parallel (PP) 训练示例 — 使用 torch.distributed.pipelining（GPipe 式 fill-drain）。

要点：
- 每个 rank 持有一个 pipeline stage；相邻 stage 之间 P2P 传 activation。
- 所有 rank 对同一次 step 传入相同的整批 (x, y)；调度器在本地切成 micro-batch。
- 与 `08_pipeline_parallel_schedule.py` 中的 fill-drain 时间表对应（实现上是 ScheduleGPipe）。

运行（2 卡，两 stage）：
  torchrun --standalone --nproc_per_node=2 train_pp.py

可选：micro-batch 数（默认 4，建议 >= stage 数以减轻 bubble）：
  NUM_MICROBATCHES=8 torchrun --standalone --nproc_per_node=2 train_pp.py

依赖：PyTorch >= 2.3，CUDA + NCCL。
"""

from __future__ import annotations

import os

import torch
import torch.distributed as dist
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset, DistributedSampler

from torch.distributed.pipelining import PipelineStage, ScheduleGPipe


def setup():
    dist.init_process_group(backend="nccl")
    rank = dist.get_rank()
    local_rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local_rank)
    device = torch.device("cuda", local_rank)
    # 整网作为一条 pipeline 的通信组（仅 PP、无 DP/TP 子组）
    pp_group = dist.new_group()
    stage_index = rank
    num_stages = world
    return rank, local_rank, device, pp_group, stage_index, num_stages


def cleanup():
    dist.destroy_process_group()


class RandomSequenceDataset(Dataset):
    def __init__(self, n_samples=4096, seq_len=32, in_dim=128, n_classes=10):
        self.x = torch.randn(n_samples, seq_len, in_dim)
        self.y = torch.randint(0, n_classes, (n_samples,))

    def __len__(self):
        return self.x.size(0)

    def __getitem__(self, idx):
        return self.x[idx], self.y[idx]


class MLPBlock(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.fc1 = nn.Linear(d, 4 * d)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(4 * d, d)
        self.norm = nn.LayerNorm(d)

    def forward(self, x):
        h = self.fc2(self.act(self.fc1(x)))
        return self.norm(x + h)


class PPClassifier(nn.Module):
    """与 pipelining 教程一致：用 None 表示本 stage 不存在的子模块。"""

    def __init__(self, in_dim=128, d_model=256, n_blocks=8, n_classes=10):
        super().__init__()
        self.embed = nn.Linear(in_dim, d_model)
        self.layers = nn.ModuleDict(
            {str(i): MLPBlock(d_model) for i in range(n_blocks)}
        )
        self.norm = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, n_classes)

    def forward(self, x):
        if self.embed is not None:
            x = self.embed(x)
        for key in sorted(self.layers.keys(), key=int):
            x = self.layers[key](x)
        if self.norm is not None:
            x = self.norm(x)
        if self.head is not None:
            x = x.mean(dim=1)
            x = self.head(x)
        return x


def _layer_ranges(n_blocks: int, num_stages: int) -> list[tuple[int, int]]:
    sizes = [n_blocks // num_stages] * num_stages
    for i in range(n_blocks % num_stages):
        sizes[i] += 1
    bounds = [0]
    for s in sizes:
        bounds.append(bounds[-1] + s)
    return list(zip(bounds[:-1], bounds[1:], strict=True))


def manual_pp_split(model: PPClassifier, stage_index: int, num_stages: int) -> None:
    n_blocks = len(model.layers)
    ranges = _layer_ranges(n_blocks, num_stages)
    lo, hi = ranges[stage_index]
    keep = {str(i) for i in range(lo, hi)}
    for i in range(n_blocks):
        k = str(i)
        if k not in keep:
            del model.layers[k]

    if stage_index != 0:
        model.embed = None
    if stage_index != num_stages - 1:
        model.norm = None
        model.head = None


def train():
    rank, _local_rank, device, pp_group, stage_index, num_stages = setup()
    torch.manual_seed(42)

    in_dim, d_model, n_blocks, n_classes = 128, 256, 8, 10
    n_micro = int(os.environ.get("NUM_MICROBATCHES", "4"))

    model = PPClassifier(in_dim, d_model, n_blocks, n_classes)
    manual_pp_split(model, stage_index, num_stages)
    model.to(device)

    stage = PipelineStage(
        model,
        stage_index,
        num_stages,
        device,
        group=pp_group,
    )

    def loss_fn(logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        return nn.functional.cross_entropy(logits.float(), targets)

    schedule = ScheduleGPipe(stage, n_microbatches=n_micro, loss_fn=loss_fn)

    # 纯 PP：无 DP，各 rank 使用同一数据划分（等价全局 batch 复制到每卡）
    dataset = RandomSequenceDataset()
    sampler = DistributedSampler(
        dataset,
        num_replicas=1,
        rank=0,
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

    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-2)

    epochs = 2
    model.train()

    for epoch in range(epochs):
        sampler.set_epoch(epoch)
        for step, (x, y) in enumerate(loader):
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            losses: list[torch.Tensor] = []
            schedule.step(x, target=y, losses=losses)
            optimizer.step()

            if step % 20 == 0 and rank == 0:
                mean_loss = torch.stack(losses).mean().item() if losses else 0.0
                print(f"[epoch={epoch} step={step}] mean_mb_loss={mean_loss:.4f}")

    cleanup()


if __name__ == "__main__":
    train()
