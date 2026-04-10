"""
Round: Focus Pack 01 / Q0
Title: `einops` Warmup: `rearrange`, `repeat`, `reduce`, `einsum`
Suggested time: 15-20 min
Difficulty: Easy-Medium

Problem:
Implement four short tensor helpers. Each helper must use the specific `einops`
primitive named in the task.

Implement:

1. `flatten_patches`
- Input: `x` with shape `[B, C, H, W]`
- Use `rearrange`
- Return shape `[B, H * W, C]`

2. `expand_attention_mask`
- Input: `mask` with shape `[B, T]`
- Use `repeat`
- Return shape `[B, num_heads, 1, T]`

3. `mean_pool_spatial`
- Input: `x` with shape `[B, C, H, W]`
- Use `reduce`
- Return the per-channel spatial mean with shape `[B, C]`

4. `attention_scores`
- Inputs: `q` and `k` with shapes `[B, H, T_q, D]` and `[B, H, T_k, D]`
- Use `einsum`
- Return attention scores with shape `[B, H, T_q, T_k]`

Requirements:
- Use the requested `einops` primitive in each function
- No Python loops
- Preserve dtype and device
- Keep the output shape exactly as specified

Follow-up discussion:
- When is `einops` clearer than raw `view/permute/unsqueeze`, and when is it not?
- What kinds of bugs become less likely when shape intent is written in the pattern string?
"""

from __future__ import annotations

import torch
from einops import einsum, rearrange, reduce, repeat


def flatten_patches(x: torch.Tensor) -> torch.Tensor:
    """
    Args:
        x: `[B, C, H, W]`

    Returns:
        `[B, H * W, C]`
    """
    # TODO:
    # Use `rearrange`.
    return rearrange(x, "b c h w -> b (h w) c")


def expand_attention_mask(mask: torch.Tensor, num_heads: int) -> torch.Tensor:
    """
    Args:
        mask: `[B, T]`
        num_heads: number of heads

    Returns:
        `[B, num_heads, 1, T]`
    """
    # TODO:
    # Use `repeat`.
    return repeat(mask, "b t -> b h c t", h=num_heads, c=1)


def mean_pool_spatial(x: torch.Tensor) -> torch.Tensor:
    """
    Args:
        x: `[B, C, H, W]`

    Returns:
        `[B, C]`
    """
    # TODO:
    # Use `reduce` with mean reduction.
    return reduce(x, "b c h w -> b c", 'mean')


def attention_scores(q: torch.Tensor, k: torch.Tensor) -> torch.Tensor:
    """
    Args:
        q: `[B, H, T_q, D]`
        k: `[B, H, T_k, D]`

    Returns:
        `[B, H, T_q, T_k]`
    """
    # TODO:
    # Use `einsum`.
    return einsum(q, k, "b h i d, b h j d -> b h i j")


if __name__ == "__main__":
    torch.manual_seed(0)

    x = torch.randn(2, 3, 4, 5)
    mask = torch.tensor([[1, 1, 0, 0], [1, 0, 1, 0]], dtype=torch.bool)
    q = torch.randn(2, 4, 3, 8)
    k = torch.randn(2, 4, 5, 8)

    try:
        flat = flatten_patches(x)
        mask_4d = expand_attention_mask(mask, num_heads=4)
        pooled = mean_pool_spatial(x)
        scores = attention_scores(q, k)
    except NotImplementedError as exc:
        print(exc)
    else:
        print("flat shape:", flat.shape)
        print("mask_4d shape:", mask_4d.shape)
        print("pooled shape:", pooled.shape)
        print("scores shape:", scores.shape)
