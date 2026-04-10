"""
Round: Focus Pack 01 / Q2
Title: Apply 2D RoPE to Vision Tokens
Suggested time: 40 min
Difficulty: Medium-Hard

Problem:
The sequence already represents flattened image patches in row-major order.
Implement 2D rotary position embeddings for query and key tensors.

Inputs:
- `q`: `[B, H, T, D]`
- `k`: `[B, H, T, D]`
- `height`: patch-grid height
- `width`: patch-grid width

Assumptions:
- `T == height * width`
- `D % 4 == 0`
- The first half of the channels uses row positions
- The second half of the channels uses column positions

Requirements:
- Apply standard RoPE pair rotation inside each half
- No Python loops over positions
- Preserve dtype and device
- The token at `(row=0, col=0)` should be unchanged

Follow-up discussion:
- Why is 2D RoPE often more natural for vision than flattening to 1D positions only?
- What changes for window attention or RoPE interpolation at inference time?
"""

from __future__ import annotations

import torch


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    """
    Example:
    `[x0, x1, x2, x3] -> [-x1, x0, -x3, x2]`
    """
    x_even = x[..., 0::2]
    x_odd = x[..., 1::2]
    return torch.stack([-x_odd, x_even], axis=-1).flatten(-2)

def _rope_cos_sin(
    positions: torch.Tensor,
    dim: int,
    base: float,
    dtype: torch.dtype,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    inv_freq = base ** (-torch.arange(0, dim, 2, device=device, dtype=dtype) / dim)
    angles = positions.to(dtype)[..., None] * inv_freq
    cos = torch.repeat_interleave(torch.cos(angles), 2, dim=-1)
    sin = torch.repeat_interleave(torch.sin(angles), 2, dim=-1)

    return cos, sin

def apply_2d_rope(
    q: torch.Tensor,
    k: torch.Tensor,
    height: int,
    width: int,
    base: float = 10000.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Returns:
        q_rot, k_rot with shape `[B, H, T, D]`
    """
    # TODO:
    # 1. Validate `T == height * width` and `D % 4 == 0`.
    # 2. Build row and column position ids for row-major flattened vision tokens.
    # 3. Apply 1D RoPE to the row half and the column half separately.
    # 4. Recombine the halves and return rotated q/k.
    B, H, T, D = q.shape
    assert T == height * width and D % 4 == 0
    assert q.ndim == 4 and q.shape == k.shape
    qv = q.reshape(B, H, height, width, D)
    kv = k.reshape(B, H, height, width, D)
    half = D // 2

    q_row, q_col = qv[..., :half], qv[..., half:]
    k_row, k_col = kv[..., :half], kv[..., half:]
    
    inv_freq = base ** (-torch.arange(0,half,2, device=q.device, dtype=q.dtype) / half) # D/4

    row_positions = torch.arange(0, height, device=q.device, dtype=q.dtype).view(1, 1, height, 1) # 1,1,height,1
    cos_row, sin_row = _rope_cos_sin(row_positions, half, base, q.dtype, q.device) # 1, 1, height, 1, D/2
    q_row = q_row * cos_row + rotate_half(q_row) * sin_row
    k_row = k_row * cos_row + rotate_half(k_row) * sin_row

    col_positions = torch.arange(0, width, device=q.device, dtype=q.dtype).view(1, 1, 1, width) # 1,1,1,width
    cos_col, sin_col= _rope_cos_sin(col_positions, half, base, q.dtype, q.device) # 1, 1, 1, width, D/2
    q_col = q_col * cos_col + rotate_half(q_col) * sin_col
    k_col = k_col * cos_col + rotate_half(k_col) * sin_col

    q_rot = torch.cat([q_row, q_col], dim=-1).reshape(B, H, T, D)
    k_rot = torch.cat([k_row, k_col], dim=-1).reshape(B, H, T, D)

    return q_rot, k_rot



if __name__ == "__main__":
    torch.manual_seed(0)
    q = torch.randn(2, 4, 6, 16)
    k = torch.randn(2, 4, 6, 16)

    try:
        q_rot, k_rot = apply_2d_rope(q, k, height=2, width=3)
    except NotImplementedError as exc:
        print(exc)
    else:
        print("q_rot shape:", q_rot.shape)
        print("k_rot shape:", k_rot.shape)
        print("first token unchanged error:", (q_rot[:, :, 0] - q[:, :, 0]).abs().max().item())
