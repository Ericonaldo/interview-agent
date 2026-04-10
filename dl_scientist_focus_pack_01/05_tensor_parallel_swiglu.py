"""
Round: Focus Pack 01 / Q5
Title: Tensor-Parallel SwiGLU MLP Forward
Suggested time: 45 min
Difficulty: Medium-Hard

Problem:
Implement the forward pass of a tensor-parallel SwiGLU MLP block without
materializing the full intermediate hidden state.

Full reference computation:

`hidden = silu(x @ W_gate) * (x @ W_up)`
`out = hidden @ W_down`

Tensor-parallel layout:
- `W_gate` and `W_up` are column-sharded across ranks
- `W_down` is row-sharded across the same split

Inputs:
- `x`: `[B, T, D_model]`
- `w_gate_shards`: list of `[D_model, D_ff_local]`
- `w_up_shards`: list of `[D_model, D_ff_local]`
- `w_down_shards`: list of `[D_ff_local, D_model]`

Requirements:
- Do not concatenate a full `[B, T, D_ff]` hidden tensor
- Compute the local partial on each shard
- Sum the row-parallel outputs to form the final result
- Match a reference implementation built from concatenated full weights

Follow-up discussion:
- Which collective is typically needed after the row-parallel projection?
- How would sequence parallelism change activation memory?
"""

from __future__ import annotations

import torch
import torch.nn.functional as F


def swiglu_reference(
    x: torch.Tensor,
    w_gate: torch.Tensor,
    w_up: torch.Tensor,
    w_down: torch.Tensor,
) -> torch.Tensor:
    """
    Full non-sharded reference implementation.
    """
    hidden = F.silu(x @ w_gate) * (x @ w_up)
    return hidden @ w_down


def tensor_parallel_swiglu(
    x: torch.Tensor,
    w_gate_shards: list[torch.Tensor],
    w_up_shards: list[torch.Tensor],
    w_down_shards: list[torch.Tensor],
) -> torch.Tensor:
    """
    - `x`: `[B, T, D_model]`
    - `w_gate_shards`: list of `[D_model, D_ff_local]`
    - `w_up_shards`: list of `[D_model, D_ff_local]`
    - `w_down_shards`: list of `[D_ff_local, D_model]`

    `hidden = silu(x @ W_gate) * (x @ W_up)`
    `out = hidden @ W_down`

    Tensor-parallel layout:
    - `W_gate` and `W_up` are column-sharded across ranks
    - `W_down` is row-sharded across the same split

    Requirements:
    - Do not concatenate a full `[B, T, D_ff]` hidden tensor
    - Compute the local partial on each shard
    - Sum the row-parallel outputs to form the final result
    - Match a reference implementation built from concatenated full weights

    Returns:
        out: `[B, T, D_model]`
    """
    # TODO:
    # 1. Validate that all shard lists have the same length.
    # 2. Compute the local SwiGLU hidden state on each shard.
    # 3. Project each local hidden state with the matching row-parallel shard.
    # 4. Sum the partial outputs across shards.
    assert len(w_gate_shards) == len(w_up_shards) == len(w_down_shards)
    N = len(w_gate_shards)
    
    shard_outs = torch.zeros_like(x, device=x.device, dtype=x.dtype)
    for idx in range(N):
        hiddens = F.silu(x @ w_gate_shards[idx]) * (x @ w_up_shards[idx])
        shard_outs += hiddens @ w_down_shards[idx]
    return shard_outs


if __name__ == "__main__":
    torch.manual_seed(0)
    x = torch.randn(2, 3, 8)
    w_gate = torch.randn(8, 16)
    w_up = torch.randn(8, 16)
    w_down = torch.randn(16, 8)

    w_gate_shards = list(torch.chunk(w_gate, chunks=4, dim=1))
    w_up_shards = list(torch.chunk(w_up, chunks=4, dim=1))
    w_down_shards = list(torch.chunk(w_down, chunks=4, dim=0))

    try:
        out = tensor_parallel_swiglu(x, w_gate_shards, w_up_shards, w_down_shards)
    except NotImplementedError as exc:
        print(exc)
    else:
        ref = swiglu_reference(x, w_gate, w_up, w_down)
        print("out shape:", out.shape)
        print("max error vs ref:", (out - ref).abs().max().item())
