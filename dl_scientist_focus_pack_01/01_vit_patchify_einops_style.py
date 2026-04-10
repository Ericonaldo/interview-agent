"""
Round: Focus Pack 01 / Q1
Title: ViT Patchify and Unpatchify with `einops.rearrange`
Suggested time: 30 min
Difficulty: Medium

Problem:
Implement the tensor layout transforms behind a basic Vision Transformer patch embedding.

Implement two functions:

1. `patchify_images`
- Input images: `[B, C, H, W]`
- Return patch tokens: `[B, N, C * P * P]`
- Return the patch grid size `(H_p, W_p)`, where `H_p = H // P` and `W_p = W // P`

2. `unpatchify_tokens`
- Inverse of `patchify_images`
- Reconstruct images with shape `[B, C, H, W]`

Requirements:
- `H` and `W` must be divisible by `patch_size`
- Preserve row-major patch order
- No Python loops over patches
- Preserve dtype and device
- The round trip must be exact
- Use `einops.rearrange` in both directions instead of manual multi-step `view/permute`

Follow-up discussion:
- How would you prepend a CLS token and add 2D position embeddings?
- How would you interpolate pretrained position embeddings when image resolution changes?
"""

from __future__ import annotations

import torch
from einops import rearrange


def patchify_images(
    images: torch.Tensor,
    patch_size: int,
) -> tuple[torch.Tensor, tuple[int, int]]:
    """
    Args:
        images: [B, C, H, W]
        patch_size: patch height and width

    Returns:
        tokens: [B, N, C * patch_size * patch_size]
        grid_hw: `(H_p, W_p)`
    """
    # TODO:
    # 1. Validate the input rank and divisibility.
    # 2. Use `rearrange` to map `[B, C, H, W] -> [B, N, C * P * P]`.
    # 3. Return the patch-grid height and width.
    B, C, H, W = images.shape
    assert H % patch_size == 0 and W % patch_size == 0
    H_p, W_p = H // patch_size, W // patch_size
    tokens = rearrange(images, "b c (hp p1) (wp p2) -> b (hp wp) (c p1 p2)", p1=patch_size, p2=patch_size)

    return tokens, (H_p, W_p)



def unpatchify_tokens(
    tokens: torch.Tensor,
    grid_hw: tuple[int, int],
    patch_size: int,
    channels: int,
) -> torch.Tensor:
    """
    Args:
        tokens: [B, N, C * patch_size * patch_size]
        grid_hw: `(H_p, W_p)`
        patch_size: patch height and width
        channels: image channels `C`

    Returns:
        images: [B, C, H, W]
    """
    # TODO:
    # 1. Validate that N matches H_p * W_p.
    # 2. Use `rearrange` to invert patchify exactly.
    # 3. Restore `[B, C, H, W]`.
    N = tokens.shape[1]
    assert N == grid_hw[0] * grid_hw[1]

    h, w = grid_hw[0] * patch_size, grid_hw[1] * patch_size
    return rearrange(tokens, "b (hp wp) (c p1 p2) -> b c (hp p1) (wp p2)", hp=grid_hw[0], c=channels, p1=patch_size, p2=patch_size)


if __name__ == "__main__":
    torch.manual_seed(0)
    images = torch.randn(2, 3, 16, 24)

    try:
        tokens, grid_hw = patchify_images(images, patch_size=8)
        recon = unpatchify_tokens(tokens, grid_hw=grid_hw, patch_size=8, channels=3)
    except NotImplementedError as exc:
        print(exc)
    else:
        print("tokens shape:", tokens.shape)
        print("grid_hw:", grid_hw)
        print("round-trip max error:", (recon - images).abs().max().item())
