"""
Round: Focus Pack 01 / Q6
Title: FSDP-Style Flat Parameter Sharding
Suggested time: 45 min
Difficulty: Medium-Hard

Problem:
Simulate the core flat-parameter packing and sharding idea behind FSDP.

Implement two functions:

1. `flatten_and_shard_params`
- Flatten a list of parameter tensors into one contiguous 1D buffer
- Pad the flat buffer so it can be evenly split across `world_size`
- Return equal-size local shards plus metadata needed for reconstruction

2. `reconstruct_params_from_shards`
- Concatenate the local shards back into the full padded flat buffer
- Remove the padded tail
- Reconstruct the original parameter tensors with their original shapes

Requirements:
- Preserve parameter order
- Preserve dtype and device
- Metadata must be sufficient to reconstruct exact shapes
- No Python loops over individual elements

Follow-up discussion:
- Why does FSDP flatten parameters before sharding?
- Why can flat-parameter padding matter for correctness and optimizer state layout?
"""

from __future__ import annotations

from typing import Any

import torch
from einops import pack, unpack

def flatten_and_shard_params(
    params: list[torch.Tensor],
    world_size: int,
) -> tuple[list[torch.Tensor], list[dict[str, Any]], int]:
    """
    Returns:
        local_shards:
            list of length `world_size`, each with shape `[shard_numel]`
        metadata:
            one record per original parameter
        unpadded_numel:
            total number of parameter elements before padding
    """
    # TODO:
    # 1. Flatten each parameter and concatenate them.
    # 2. Record enough metadata to recover shapes and flat slices.
    # 3. Zero-pad the concatenated flat tensor to a multiple of `world_size`.
    # 4. Split into equal-size local shards.
    packed_params, pack_info = pack(params, "*")
    unpadded_numel = 
    if packed_params.size(0) % world_size > 0:
        packed_params = torch.cat([packed_params, torch.zeros((world_size-packed_params.size(0) % world_size), device=packed_params.device, dtype=packed_params.dtype)])
    local_shards = torch.split(packed_params, world_size)
    return local


def reconstruct_params_from_shards(
    local_shards: list[torch.Tensor],
    metadata: list[dict[str, Any]],
    unpadded_numel: int,
) -> list[torch.Tensor]:
    """
    Returns:
        reconstructed parameters in the original order
    """
    # TODO:
    # 1. Concatenate local shards into the padded full flat buffer.
    # 2. Trim the padded tail with `unpadded_numel`.
    # 3. Slice and reshape each parameter according to `metadata`.
    raise NotImplementedError("Implement reconstruct_params_from_shards")


if __name__ == "__main__":
    torch.manual_seed(0)
    params = [
        torch.randn(3, 4),
        torch.randn(5),
        torch.randn(2, 3, 2),
    ]

    try:
        local_shards, metadata, unpadded_numel = flatten_and_shard_params(params, world_size=3)
        reconstructed = reconstruct_params_from_shards(local_shards, metadata, unpadded_numel)
    except NotImplementedError as exc:
        print(exc)
    else:
        print("shard shapes:", [tuple(shard.shape) for shard in local_shards])
        print("reconstruction max error:", max((x - y).abs().max().item() for x, y in zip(params, reconstructed)))
