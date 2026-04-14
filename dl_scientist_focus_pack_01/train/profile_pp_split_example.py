"""
Pipeline Parallel split profiling example.

目的：
- 基于与 `train_pp.py` 类似的模型，先 profile 每个 block 的代价；
- 再按代价均衡自动生成 `split_spec`；
- 最后可选地调用 `pipeline(...)` 验证切分是否可构建。

运行（单卡即可）：
  python profile_pp_split_example.py

可选环境变量：
- NUM_STAGES=4                  目标 stage 数（默认 2）
- PROFILE_ITERS=30              每层计时迭代数（默认 30）
- PROFILE_WARMUP=8              预热轮数（默认 8）
- BATCH_SIZE=32
- SEQ_LEN=32
"""

from __future__ import annotations

import os
import time

import torch
import torch.nn as nn


class MLPBlock(nn.Module):
    def __init__(self, d: int) -> None:
        super().__init__()
        self.fc1 = nn.Linear(d, 4 * d)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(4 * d, d)
        self.norm = nn.LayerNorm(d)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.fc2(self.act(self.fc1(x)))
        return self.norm(x + h)


class PPClassifier(nn.Module):
    def __init__(self, in_dim: int = 128, d_model: int = 256, n_blocks: int = 8, n_classes: int = 10) -> None:
        super().__init__()
        self.embed = nn.Linear(in_dim, d_model)
        self.layers = nn.ModuleDict({str(i): MLPBlock(d_model) for i in range(n_blocks)})
        self.norm = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, n_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.embed(x)
        for key in sorted(self.layers.keys(), key=int):
            x = self.layers[key](x)
        x = self.norm(x)
        x = x.mean(dim=1)
        x = self.head(x)
        return x


@torch.no_grad()
def profile_block_costs(
    model: PPClassifier,
    sample_x: torch.Tensor,
    warmup: int,
    iters: int,
) -> dict[int, float]:
    """
    返回每个 block 的平均 forward 时间（秒）。
    """
    model.eval()
    device = sample_x.device
    costs: dict[int, float] = {}

    x = model.embed(sample_x)

    # 全局预热，减少首次 kernel 启动和缓存抖动影响
    for _ in range(warmup):
        y = x
        for key in sorted(model.layers.keys(), key=int):
            y = model.layers[key](y)
    if device.type == "cuda":
        torch.cuda.synchronize(device)

    # 逐层计时，并推进输入到下一层
    for key in sorted(model.layers.keys(), key=int):
        idx = int(key)
        layer = model.layers[key]

        for _ in range(3):
            _ = layer(x)
        if device.type == "cuda":
            torch.cuda.synchronize(device)

        t0 = time.perf_counter()
        for _ in range(iters):
            _ = layer(x)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        t1 = time.perf_counter()

        costs[idx] = (t1 - t0) / iters
        x = layer(x)

    return costs


def build_split_spec_greedy(costs: dict[int, float], num_stages: int) -> dict[str, object]:
    """
    贪心均衡：把各层按顺序分到 num_stages 段，尽量让每段总代价接近。
    返回给 `pipeline(..., split_spec=...)` 的字典。
    """
    if num_stages < 1:
        raise ValueError("num_stages must be >= 1")

    from torch.distributed.pipelining import SplitPoint

    layer_ids = sorted(costs.keys())
    if num_stages == 1 or len(layer_ids) <= 1:
        return {}

    total = sum(costs[i] for i in layer_ids)
    target = total / num_stages

    cut_indices: list[int] = []
    stage_id = 0
    acc = 0.0
    for layer_id in layer_ids:
        if stage_id < num_stages - 1 and acc >= target:
            cut_indices.append(layer_id)  # 在当前层开始处切
            stage_id += 1
            acc = 0.0
        acc += costs[layer_id]

    return {f"layers.{i}": SplitPoint.BEGINNING for i in cut_indices}


def main() -> None:
    num_stages = int(os.environ.get("NUM_STAGES", "2"))
    warmup = int(os.environ.get("PROFILE_WARMUP", "8"))
    iters = int(os.environ.get("PROFILE_ITERS", "30"))
    batch_size = int(os.environ.get("BATCH_SIZE", "32"))
    seq_len = int(os.environ.get("SEQ_LEN", "32"))

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(42)

    model = PPClassifier(in_dim=128, d_model=256, n_blocks=8, n_classes=10).to(device)
    sample_x = torch.randn(batch_size, seq_len, 128, device=device)

    costs = profile_block_costs(model, sample_x, warmup=warmup, iters=iters)
    split_spec = build_split_spec_greedy(costs, num_stages=num_stages)

    print("Per-block forward cost (ms):")
    for idx in sorted(costs.keys()):
        print(f"  layer {idx}: {costs[idx] * 1000.0:.3f}")
    print(f"Generated split_spec for NUM_STAGES={num_stages}:")
    print(split_spec)

    # 可选：验证自动切分前端能否成功构建 Pipe
    try:
        from torch.distributed.pipelining import pipeline

        pipe = pipeline(module=model, mb_args=(sample_x,), split_spec=split_spec)
        print(f"pipeline build ok, num_stages={pipe.num_stages}")
    except Exception as exc:  # pragma: no cover - demo fallback
        print(f"pipeline build skipped/failed: {type(exc).__name__}: {exc}")


if __name__ == "__main__":
    main()
