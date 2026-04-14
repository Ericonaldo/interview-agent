"""
FSDP + Tensor Parallel + Pipeline Parallel + 混合精度（bfloat16）组合示例。

拓扑（3D DeviceMesh）：
  world_size = PP_SIZE × DP_SIZE × TP_SIZE
  mesh 维度顺序：(pp, dp, tp)
  - pp：stage 间 P2P（PipelineStage 的 group=mesh.get_group("pp")）
  - dp：FSDP 分片（fully_shard(..., mesh=mesh["dp"])）
  - tp：Linear 列切/行切（parallelize_module + ColwiseParallel / RowwiseParallel）

数据：
  DistributedSampler 按 dp 维划分；同一 (dp, tp) 上不同 pp 的 rank 共享同一条 micro-batch 流水线。

模型：
  与 `train_tp.py` 类似，block 内仅 Colwise→Rowwise，避免残差与 sharded activation 混用；PP 仍用 ModuleDict + manual split。

运行（默认 2×2×2 = 8 卡）：
  torchrun --standalone --nproc_per_node=8 train_fsdp_tp_pp_mp.py

2 卡烟测（PP=2, DP=1, TP=1，无 TP / 退化为单卡 FSDP 维）：
  PP_SIZE=2 DP_SIZE=1 TP_SIZE=1 torchrun --standalone --nproc_per_node=2 train_fsdp_tp_pp_mp.py

4 卡示例（PP=2, DP=2, TP=1）：
  PP_SIZE=2 DP_SIZE=2 TP_SIZE=1 torchrun --standalone --nproc_per_node=4 train_fsdp_tp_pp_mp.py

依赖：PyTorch >= 2.4（pipelining + fully_shard + TP 组合），CUDA + NCCL。
"""

from __future__ import annotations

import os

import torch
import torch.nn as nn
import torch.distributed as dist
from torch.utils.data import DataLoader, Dataset, DistributedSampler

from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.fsdp import MixedPrecisionPolicy, fully_shard
from torch.distributed.pipelining import PipelineStage, ScheduleGPipe
from torch.distributed.tensor.parallel import (
    ColwiseParallel,
    RowwiseParallel,
    parallelize_module,
)


def setup():
    dist.init_process_group(backend="nccl")
    rank = dist.get_rank()
    local_rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local_rank)
    device = torch.device("cuda", local_rank)
    return rank, local_rank, device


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


class MLPBlockTP(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.fc1 = nn.Linear(d, 4 * d)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(4 * d, d)
        self.norm = nn.LayerNorm(d)

    def forward(self, x):
        h = self.fc2(self.act(self.fc1(x)))
        return self.norm(h)


class PPClassifierTP(nn.Module):
    def __init__(self, in_dim=128, d_model=256, n_blocks=8, n_classes=10):
        super().__init__()
        self.embed = nn.Linear(in_dim, d_model)
        self.layers = nn.ModuleDict(
            {str(i): MLPBlockTP(d_model) for i in range(n_blocks)}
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


def manual_pp_split(model: PPClassifierTP, stage_index: int, num_stages: int) -> None:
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


def _apply_tp(model: PPClassifierTP, tp_mesh) -> None:
    plan = {}
    for k in model.layers.keys():
        plan[f"layers.{k}.fc1"] = ColwiseParallel()
        plan[f"layers.{k}.fc2"] = RowwiseParallel()
    parallelize_module(model, tp_mesh, plan)


def _apply_fsdp(
    model: PPClassifierTP,
    dp_mesh,
    mp_policy: MixedPrecisionPolicy,
) -> None:
    for k in sorted(model.layers.keys(), key=int):
        fully_shard(
            model.layers[k],
            mesh=dp_mesh,
            mp_policy=mp_policy,
            reshard_after_forward=True,
        )
    if model.embed is not None:
        fully_shard(model.embed, mesh=dp_mesh, mp_policy=mp_policy, reshard_after_forward=True)
    if model.norm is not None:
        fully_shard(model.norm, mesh=dp_mesh, mp_policy=mp_policy, reshard_after_forward=True)
    if model.head is not None:
        fully_shard(model.head, mesh=dp_mesh, mp_policy=mp_policy, reshard_after_forward=True)
    fully_shard(model, mesh=dp_mesh, mp_policy=mp_policy, reshard_after_forward=True)


def train():
    rank, _local_rank, device = setup()
    world = dist.get_world_size()

    pp_size = int(os.environ.get("PP_SIZE", "2"))
    dp_size = int(os.environ.get("DP_SIZE", "2"))
    tp_size = int(os.environ.get("TP_SIZE", "2"))
    if pp_size * dp_size * tp_size != world:
        raise ValueError(
            f"PP_SIZE×DP_SIZE×TP_SIZE={pp_size * dp_size * tp_size} != WORLD_SIZE={world}"
        )

    mesh = init_device_mesh(
        "cuda",
        (pp_size, dp_size, tp_size),
        mesh_dim_names=("pp", "dp", "tp"),
    )
    pp_rank = mesh.get_local_rank("pp")
    dp_rank = mesh.get_local_rank("dp")
    tp_rank = mesh.get_local_rank("tp")
    pp_group = mesh.get_group("pp")
    dp_mesh = mesh["dp"]
    tp_mesh = mesh["tp"]

    torch.manual_seed(42)

    in_dim, d_model, n_blocks, n_classes = 128, 256, 8, 10
    n_micro = int(os.environ.get("NUM_MICROBATCHES", "4"))

    model = PPClassifierTP(in_dim, d_model, n_blocks, n_classes)
    manual_pp_split(model, pp_rank, pp_size)
    model.to(device)

    if tp_size > 1:
        _apply_tp(model, tp_mesh)

    mp_policy = MixedPrecisionPolicy(
        param_dtype=torch.bfloat16,
        reduce_dtype=torch.bfloat16,
        output_dtype=torch.float32,
    )
    _apply_fsdp(model, dp_mesh, mp_policy)

    stage = PipelineStage(
        model,
        pp_rank,
        pp_size,
        device,
        group=pp_group,
    )

    def loss_fn(logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        return nn.functional.cross_entropy(logits.float(), targets)

    schedule = ScheduleGPipe(stage, n_microbatches=n_micro, loss_fn=loss_fn)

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

            if (
                step % 20 == 0
                and pp_rank == pp_size - 1
                and tp_rank == 0
                and dp_rank == 0
                and losses
            ):
                mean_loss = torch.stack(losses).mean().item()
                print(f"[epoch={epoch} step={step}] mean_mb_loss={mean_loss:.4f}")

    cleanup()


if __name__ == "__main__":
    train()
