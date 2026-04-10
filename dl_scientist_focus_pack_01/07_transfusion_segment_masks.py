"""
Round: Focus Pack 01 / Q7
Title: Build Transfusion-Style Segment Attention Masks
Suggested time: 40 min
Difficulty: Medium-Hard

Problem:
In a Transfusion-style multimodal sequence, the model alternates between text
segments and latent segments.

You are given token-level segment metadata:
- `segment_ids`: `[T]`, non-decreasing integer ids
- `segment_types`: `[T]`, where `0=text`, `1=latent`

Rules:
- A token may always attend to tokens from strictly earlier segments
- Inside the same text segment, attention is causal
- Inside the same latent segment, attention is bidirectional
- No token may attend to future segments
- `loss_mask[i] = True` only for text tokens

Return:
- `attn_mask`: `[T, T]`, boolean, where `True` means visible
- `loss_mask`: `[T]`, boolean

Requirements:
- Vectorized implementation
- No Python loop over token positions
- Validate that each segment has a single consistent segment type

Follow-up discussion:
- Why is this mask different from a plain causal LM mask?
- How would you extend this if latent segments should also see a fixed local future window?
"""

from __future__ import annotations

import torch

TEXT = 0
LATENT = 1


def build_transfusion_masks(
    segment_ids: torch.Tensor,
    segment_types: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Args:
        segment_ids: `[T]`
        segment_types: `[T]`

    Returns:
        attn_mask: `[T, T]`
        loss_mask: `[T]`
    """
    # TODO:
    # 1. Validate rank, dtype, and segment monotonicity assumptions.
    # 2. Validate that each segment id maps to exactly one segment type.
    # 3. Build the segment-level visibility rule.
    # 4. Override same-segment visibility: causal for text, bidirectional for latent.
    raise NotImplementedError("Implement build_transfusion_masks")


if __name__ == "__main__":
    segment_ids = torch.tensor([0, 0, 0, 1, 1, 2, 2, 2], dtype=torch.long)
    segment_types = torch.tensor([0, 0, 0, 1, 1, 0, 0, 0], dtype=torch.long)

    try:
        attn_mask, loss_mask = build_transfusion_masks(segment_ids, segment_types)
    except NotImplementedError as exc:
        print(exc)
    else:
        print("attn_mask:\n", attn_mask.int())
        print("loss_mask:", loss_mask.int())
