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
from collections import OrderedDict

import torch
import torch.distributed as dist
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset, DistributedSampler

from torch.distributed.pipelining import PipelineStage, ScheduleGPipe


def setup():
    dist.init_process_group(backend="nccl")
    rank = dist.get_rank()
    world = dist.get_world_size()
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
    """完整模型定义；manual/auto 切分都基于此模型。"""

    def __init__(self, in_dim=128, d_model=256, n_blocks=8, n_classes=10):
        super().__init__()
        self.embed = nn.Linear(in_dim, d_model)
        self.layers = nn.ModuleDict(
            {str(i): MLPBlock(d_model) for i in range(n_blocks)}
        )
        self.norm = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, n_classes)

    def forward(self, x):
        x = self.embed(x)
        for key in sorted(self.layers.keys(), key=int):
            x = self.layers[key](x)
        x = self.norm(x)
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


class ManualStageModule(nn.Module):
    """手动切分后的单 stage 子图。"""

    def __init__(
        self,
        full_model: PPClassifier,
        stage_index: int,
        num_stages: int,
        lo: int,
        hi: int,
    ) -> None:
        super().__init__()
        self.has_embed = stage_index == 0
        self.has_head = stage_index == num_stages - 1
        if self.has_embed:
            self.embed = full_model.embed
        self.layers = nn.ModuleDict(
            OrderedDict(
                (k, full_model.layers[k]) for k in sorted(full_model.layers.keys(), key=int) if lo <= int(k) < hi
            )
        )
        if self.has_head:
            self.norm = full_model.norm
            self.head = full_model.head

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.has_embed:
            x = self.embed(x)
        for key in sorted(self.layers.keys(), key=int):
            x = self.layers[key](x)
        if self.has_head:
            x = self.norm(x)
            x = x.mean(dim=1)
            x = self.head(x)
        return x


def manual_pp_split(
    model: PPClassifier, stage_index: int, num_stages: int
) -> ManualStageModule:
    n_blocks = len(model.layers)
    ranges = _layer_ranges(n_blocks, num_stages)
    lo, hi = ranges[stage_index]
    return ManualStageModule(model, stage_index, num_stages, lo, hi)


def auto_pp_split_example(device: torch.device, n_micro: int = 4) -> None:
    """
    自动切分 PP 示例（不参与上面的 train 主流程）。

    用法示例：
      # 每个 rank 启动后都执行此函数（这里只演示构建，不跑训练）
      # torchrun --standalone --nproc_per_node=2 train_pp.py
      auto_pp_split_example(torch.device("cuda", int(os.environ["LOCAL_RANK"])))

    说明：
    - `split_spec` 定义切点（按子模块边界切分）。
    - `pipeline(...)` 会基于样例输入 tracing 后自动生成 Pipe。
    - 后续可选择 GPipe / 1F1B 等 schedule；这里仅示意自动切分入口。
    """
    try:
        from torch.distributed.pipelining import SplitPoint, pipeline
    except ImportError as exc:
        raise RuntimeError(
            "当前 PyTorch 版本不包含 torch.distributed.pipelining.pipeline 前端。"
        ) from exc

    model = PPClassifier(in_dim=128, d_model=256, n_blocks=8, n_classes=10).to(device)
    sample_x = torch.randn(32, 32, 128, device=device)

    # 例子：在 layers.4 前切一刀，形成 2 个 stage：
    # stage0: embed + layers.0~3
    # stage1: layers.4~7 + norm + head
    split_spec = {"layers.4": SplitPoint.BEGINNING}

    pipe = pipeline(
        module=model,
        mb_args=(sample_x,),
        split_spec=split_spec,
    )

    # 仅做示意：展示自动切分后的 stage 数与 chunks。
    if dist.is_initialized() and dist.get_rank() == 0:
        print(
            f"[auto-pp-example] n_stages={pipe.num_stages} n_microbatches={n_micro}"
        )


def even_block_split_policy(model: PPClassifier, num_stages: int) -> dict[str, object]:
    """
    split_policy 示例：按 block 数均分，产出 split_spec。

    对于 PPClassifier，切点都在 `layers.<idx>` 的 BEGINNING。
    例如 n_blocks=8,num_stages=4 -> 在 layers.2/layers.4/layers.6 前切分。
    """
    from torch.distributed.pipelining import SplitPoint

    n_blocks = len(model.layers)
    ranges = _layer_ranges(n_blocks, num_stages)
    cut_indices = [ranges[i][0] for i in range(1, num_stages)]
    return {f"layers.{idx}": SplitPoint.BEGINNING for idx in cut_indices}


def train():
    rank, _local_rank, device, pp_group, stage_index, num_stages = setup()
    torch.manual_seed(42)

    in_dim, d_model, n_blocks, n_classes = 128, 256, 8, 10
    n_micro = int(os.environ.get("NUM_MICROBATCHES", "4"))

    split_mode = os.environ.get("PP_SPLIT_MODE", "manual").strip().lower()
    full_model = PPClassifier(in_dim, d_model, n_blocks, n_classes).to(device)

    if split_mode == "manual":
        local_model: nn.Module = manual_pp_split(full_model, stage_index, num_stages).to(
            device
        )
        stage = PipelineStage(
            local_model,
            stage_index,
            num_stages,
            device,
            group=pp_group,
        )
    else:
        from torch.distributed.pipelining import SplitPoint, pipeline

        sample_x = torch.randn(32, 32, in_dim, device=device)
        if split_mode == "auto_spec":
            # 示例：固定切点（2-stage 典型写法；多 stage 时可按需扩展）
            split_spec = {"layers.4": SplitPoint.BEGINNING}
        elif split_mode == "auto_policy":
            split_spec = even_block_split_policy(full_model, num_stages)
        else:
            raise ValueError(
                f"unknown PP_SPLIT_MODE={split_mode}, expected manual|auto_spec|auto_policy"
            )

        pipe = pipeline(module=full_model, mb_args=(sample_x,), split_spec=split_spec)
        local_model = pipe.get_stage_module(stage_index).to(device)
        stage = pipe.build_stage(stage_index, device, group=pp_group)

    def loss_fn(logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        return nn.functional.cross_entropy(logits.float(), targets)

    schedule = ScheduleGPipe(stage, n_microbatches=n_micro, loss_fn=loss_fn)

    # 纯 PP：无 DP，各 rank 使用同一数据划分（等价全局 batch 复制到每卡）
    dataset = RandomSequenceDataset()
    sampler = DistributedSampler(
        dataset,
        # num_replicas=1,  # 这里只有1代表“数据没有被分分，所有rank都用同一份数据”，这里纯Pipeline Parallel，没有Data Parallel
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

    optimizer = torch.optim.AdamW(local_model.parameters(), lr=1e-3, weight_decay=1e-2)

    epochs = 2
    local_model.train()

    for epoch in range(epochs):
        sampler.set_epoch(epoch)
        for step, (x, y) in enumerate(loader):
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            losses: list[torch.Tensor] = []
            schedule.step(x, target=y, losses=losses)
            optimizer.step()

            if step % 20 == 0 and stage_index == num_stages - 1:
                mean_loss = torch.stack(losses).mean().item() if losses else 0.0
                print(f"[epoch={epoch} step={step}] mean_mb_loss={mean_loss:.4f}")

    cleanup()


if __name__ == "__main__":
    train()
