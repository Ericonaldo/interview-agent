"""
Round: Focus Pack 01 / Q4
Title: FlashAttention-lite for Packed Variable-Length Sequences
Suggested time: 55 min
Difficulty: Hard

Problem:
Implement exact causal attention over packed variable-length sequences.

Inputs:
- `q`: `[total_tokens, H, D]`
- `k`: `[total_tokens, H, D]`
- `v`: `[total_tokens, H, D]`
- `cu_seqlens`: `[B + 1]`, where sequence `i` occupies
  `[cu_seqlens[i], cu_seqlens[i + 1])`

Requirements:
- Causal masking inside each sequence
- No cross-sequence attention
- No materialized global `[total_tokens, total_tokens]` tensor
- Exact output, not an approximation
- Use an online-softmax recurrence across key blocks
- You may loop over sequences and blocks, but not over individual tokens

Return:
- `out`: `[total_tokens, H, D]`

Follow-up discussion:
- Why do packed varlen kernels often outperform padded kernels?
- What additional bookkeeping is needed for dropout and backward?
"""

from __future__ import annotations

import math

import torch


def naive_packed_causal_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    cu_seqlens: torch.Tensor,
) -> torch.Tensor:
    """
    Reference implementation for validation only.
    Materializes a `[L, L]` attention matrix per sequence slice.
    """
    out = torch.empty_like(v)
    num_sequences = cu_seqlens.numel() - 1

    for seq_idx in range(num_sequences):
        start = int(cu_seqlens[seq_idx].item())
        end = int(cu_seqlens[seq_idx + 1].item())
        q_seq = q[start:end].transpose(0, 1)
        k_seq = k[start:end].transpose(0, 1)
        v_seq = v[start:end].transpose(0, 1)

        length = end - start
        scores = torch.matmul(q_seq, k_seq.transpose(-2, -1)) / math.sqrt(q.shape[-1])
        causal = torch.tril(torch.ones(length, length, dtype=torch.bool, device=q.device))
        scores = scores.masked_fill(~causal.unsqueeze(0), float("-inf"))
        probs = torch.softmax(scores, dim=-1)
        seq_out = torch.matmul(probs, v_seq).transpose(0, 1)
        out[start:end] = seq_out

    return out


def packed_flash_attention_lite(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    cu_seqlens: torch.Tensor,
    block_size: int,
) -> torch.Tensor:
    """
    Args:
        q, k, v: `[total_tokens, H, D]`
        cu_seqlens: `[B + 1]`
        block_size: block size for key/value iteration

        - `cu_seqlens`: `[B + 1]`, where sequence `i` occupies
        `[cu_seqlens[i], cu_seqlens[i + 1])`

        Requirements:
        - Causal masking inside each sequence
        - No cross-sequence attention
        - No materialized global `[total_tokens, total_tokens]` tensor
        - Exact output, not an approximation
        - Use an online-softmax recurrence across key blocks
        - You may loop over sequences and blocks, but not over individual tokens

    Returns:
        out: `[total_tokens, H, D]`
    """
    # TODO:
    # 1. Iterate over packed sequences using `cu_seqlens`.
    # 2. For each sequence, iterate over query/key blocks only within the local slice.
    # 3. Maintain row-wise running max, exp-sum, and value accumulator.
    # 4. Respect causal masking without materializing the full sequence attention matrix.
    assert q.ndim == 3 and q.shape == k.shape == v.shape

    out = torch.empty_like(v)
    num_sequences = cu_seqlens.numel() - 1
    D = q.size(-1)
    H = q.size(1)

    for seq_idx in range(num_sequences):
        start = int(cu_seqlens[seq_idx].item())
        end = int(cu_seqlens[seq_idx + 1].item())
        length = end - start
        for qs in range(start, end, block_size):
            qe = min(end, qs+block_size)
            Bq = qe - qs
            q_chunk = q[qs:qe].transpose(0, 1) # block_size, H, D
            m = torch.full((H, Bq, 1), float("-inf"), device=q.device, dtype=q.dtype) # row-wise max
            l = torch.zeros((H, Bq, 1), device=q.device, dtype=q.dtype) # row-wise denom
            acc = torch.zeros((H, Bq, D), device=q.device, dtype=q.dtype) # unnormalized output accumulator

            for ks in range(start, end, block_size):
                ke = min(end, ks+block_size)
                k_chunk = k[ks:ke].transpose(0, 1) # H, block_size, D
                v_chunk = v[ks:ke].transpose(0, 1) # H, block_size, D
                Bk = ke - ks

                scores = torch.matmul(q_chunk, k_chunk.transpose(-2, -1)) / math.sqrt(D) # H, Bq, Bk
                i_vec = torch.arange(Bq, device=q.device)
                j_vec = torch.arange(Bk, device=q.device)
                causal = (ks + j_vec).unsqueeze(0) <= (qs + i_vec).unsqueeze(1)
                scores = scores.masked_fill(~causal.unsqueeze(0), float("-inf"))  # H, Bq, Bk

                curmax = torch.max(scores, dim=-1, keepdim=True).values  # H, Bq, 1
                newmax = torch.maximum(curmax, m) # H, Bq, 1
                alpha = torch.exp(m-newmax) # H, Bq, 1

                numerator = torch.exp(scores-newmax) # H, Bq, Bk
                lnew = alpha * l + torch.sum(numerator, dim=-1, keepdim=True) # H, Bq, 1
                acc = alpha * acc + torch.matmul(numerator, v_chunk) # H, Bq, D

                m = newmax
                l = lnew

            out[qs:qe] = (acc / l).transpose(0, 1)

    return out

if __name__ == "__main__":
    torch.manual_seed(0)

    lengths = [5, 3, 4]
    cu_seqlens = torch.tensor([0, 5, 8, 12], dtype=torch.long)
    total_tokens = sum(lengths)

    q = torch.randn(total_tokens, 2, 8)
    k = torch.randn(total_tokens, 2, 8)
    v = torch.randn(total_tokens, 2, 8)

    try:
        out = packed_flash_attention_lite(q, k, v, cu_seqlens=cu_seqlens, block_size=3)
    except NotImplementedError as exc:
        print(exc)
    else:
        ref = naive_packed_causal_attention(q, k, v, cu_seqlens)
        # print(out, ref)
        print("out shape:", out.shape)
        print("ref shape:", ref.shape)
        print("max error vs ref:", (out - ref).abs().max().item())
