"""
Round: Focus Pack 01 / Q3
Title: Packed Multimodal Collate with `einops.pack/unpack`
Suggested time: 40 min
Difficulty: Medium

Problem:
Implement a collate function for variable-length multimodal examples that will
feed a packed-sequence attention kernel.

Each example is a dict with:
- `tokens`: `list[int]`
- `labels`: `list[int]`
- `modality_ids`: `list[int]`, where `0=text`, `1=vision`

Return a packed representation without padding.

Requirements:
- Sort examples by descending sequence length
- Validate that `tokens`, `labels`, and `modality_ids` have the same length per example
- Use `einops.pack` to build the packed 1D outputs
- Also implement `unpack_packed_tensor` with `einops.unpack`
- Return:
  - `packed_tokens`: `[total_tokens]`
  - `packed_labels`: `[total_tokens]`
  - `packed_modality_ids`: `[total_tokens]`
  - `position_ids`: `[total_tokens]`, reset to `0` for each example
  - `cu_seqlens`: `[B + 1]`, starting with `0`
  - `lengths`: `[B]`
  - `original_indices`: `[B]`
  - `max_seqlen`: python `int`
  - `pack_info`: the structure returned by `einops.pack`, so later code can `unpack`
- Preserve `torch.long`
- No padding in the packed outputs

Follow-up discussion:
- Why are `cu_seqlens` useful for FlashAttention varlen kernels?
- When would packed batches beat padded batches in practice?
- Why is it useful to keep enough metadata to unpack model outputs per example later?
"""

from __future__ import annotations

from typing import Any

import torch
from einops import pack, unpack

def collate_packed_multimodal_batch(
    examples: list[dict[str, list[int]]],
) -> dict[str, Any]:
    """
    a dict with:
    - `tokens`: `list[int]`
    - `labels`: `list[int]`
    - `modality_ids`: `list[int]`, where `0=text`, `1=vision`
    Returns:
        dict of packed tensors and metadata
    - `packed_tokens`: `[total_tokens]`
    - `packed_labels`: `[total_tokens]`
    - `packed_modality_ids`: `[total_tokens]`
    - `position_ids`: `[total_tokens]`, reset to `0` for each example
    - `cu_seqlens`: `[B + 1]`, starting with `0`
    - `lengths`: `[B]`
    - `original_indices`: `[B]`
    - `max_seqlen`: python `int`
    - `pack_info`: the structure returned by `einops.pack`, so later code can `unpack`
    """
    # TODO:
    # 1. Record original indices and sort by descending length.
    # 2. Convert per-example lists into 1D tensors.
    # 3. Use `pack(..., "*")` to build flat packed tensors.
    # 4. Build per-token `position_ids` that reset within each example.
    # 5. Build `cu_seqlens` with shape `[B + 1]`.
    for e in examples:
        assert len(e["tokens"]) == len(e["labels"]) == len(e["modality_ids"])
    if len(examples) == 0:
        return {
            "packed_tokens": torch.empty(0, dtype=torch.long),
            "packed_labels": torch.empty(0, dtype=torch.long),
            "packed_modality_ids": torch.empty(0, dtype=torch.long),
            "position_ids": torch.empty(0, dtype=torch.long),
            "cu_seqlens": torch.tensor([0], dtype=torch.long),
            "lengths": torch.empty(0, dtype=torch.long),
            "original_indices": torch.empty(0, dtype=torch.long),
            "max_seqlen": 0,
            "pack_info": [],
        }

    token_lens = [len(_['tokens']) for _ in examples]
    ordered_indices = sorted(range(len(token_lens)), key=lambda i: token_lens[i], reverse=True)
    packed_tokens, pack_info = pack([torch.tensor(examples[ind]['tokens']) for ind in ordered_indices], '*')
    packed_labels, _ = pack([torch.tensor(examples[ind]['labels']) for ind in ordered_indices], '*')
    packed_modality_ids, _ = pack([torch.tensor(examples[ind]['modality_ids']) for ind in ordered_indices], '*')

    lengths = [token_lens[ind] for ind in ordered_indices]
    position_ids = [torch.arange(l) for l in lengths]
    position_ids, _ = pack(position_ids, "*")
    cu_seqlens = torch.tensor([0] + lengths, device=packed_tokens.device).cumsum(0)
    max_seqlen = lengths[0]

    return {
        "packed_tokens": packed_tokens,
        "packed_labels": packed_labels,
        "packed_modality_ids": packed_modality_ids,
        "position_ids": position_ids,
        "cu_seqlens": cu_seqlens,
        "lengths": torch.tensor(lengths, device=packed_tokens.device, dtype=torch.long),
        "original_indices": torch.tensor(ordered_indices, device=packed_tokens.device),
        "max_seqlen": max_seqlen,
        "pack_info": pack_info,
    }


def unpack_packed_tensor(
    packed_tensor: torch.Tensor,
    pack_info: Any,
) -> list[torch.Tensor]:
    """
    Args:
        packed_tensor: `[total_tokens]` or `[total_tokens, ...]`
        pack_info: metadata previously returned by `einops.pack`

    Returns:
        list of per-example tensors in the packed order
    """
    # TODO:
    # 1. Use `unpack` with the saved `pack_info`.
    # 2. Return the recovered list of tensors.
    unpacked_tensor = unpack(packed_tensor, pack_info, "*")

    return unpacked_tensor


if __name__ == "__main__":
    examples = [
        {
            "tokens": [101, 11, 12, 13, 102],
            "labels": [11, 12, 13, 102, -100],
            "modality_ids": [0, 0, 0, 0, 1],
        },
        {
            "tokens": [201, 202],
            "labels": [202, -100],
            "modality_ids": [1, 1],
        },
        {
            "tokens": [31, 32, 33],
            "labels": [32, 33, -100],
            "modality_ids": [0, 0, 0],
        },
    ]

    try:
        batch = collate_packed_multimodal_batch(examples)
    except NotImplementedError as exc:
        print(exc)
    else:
        for key, value in batch.items():
            print(key, value)
        unpacked_tokens = unpack_packed_tensor(batch["packed_tokens"], batch["pack_info"])
        print("unpacked token lengths:", [int(x.numel()) for x in unpacked_tokens])
