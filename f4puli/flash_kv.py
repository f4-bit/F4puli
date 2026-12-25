"""Custom Triton FlashDecoding (Split-K) and tiled FlashAttention for FP8/INT8 GQA KV caches."""

from __future__ import annotations

import math
from typing import Optional

import torch
import triton
import triton.language as tl


@triton.jit
def _flash_kv_decode_splitk(
    Q,
    K,
    KS,
    V,
    VS,
    OutM,
    OutL,
    OutAcc,
    total_len,
    num_splits,
    scale,
    q_s_b,
    q_s_l,
    q_s_h,
    q_s_d,
    kv_s_b,
    kv_s_l,
    kv_s_h,
    kv_s_d,
    s_s_b,
    s_s_l,
    s_s_h,
    GROUP: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    BLOCK_N: tl.constexpr,
    SPLIT_N: tl.constexpr,
    IS_FP8: tl.constexpr,
):
    """Process all GROUP Q-heads sharing one KV-head together so K/V are read once per split."""
    kv_h = tl.program_id(0)
    split_id = tl.program_id(1)

    split_start = split_id * SPLIT_N
    split_end = tl.minimum(split_start + SPLIT_N, total_len)

    offs_g = tl.arange(0, GROUP)
    offs_d = tl.arange(0, HEAD_DIM)
    offs_n = tl.arange(0, BLOCK_N)

    # Load Q [GROUP, HEAD_DIM] in BF16 for Tensor Core tl.dot
    q_ptrs = Q + (kv_h * GROUP + offs_g[:, None]) * q_s_h + offs_d[None, :] * q_s_d
    q = tl.load(q_ptrs).to(tl.bfloat16)

    m = tl.full((GROUP,), -float("inf"), dtype=tl.float32)
    l = tl.zeros((GROUP,), dtype=tl.float32)
    acc = tl.zeros((GROUP, HEAD_DIM), dtype=tl.float32)

    for start_n in range(split_start, split_end, BLOCK_N):
        n_idx = start_n + offs_n
        n_mask = n_idx < split_end

        k_ptrs = K + n_idx[:, None] * kv_s_l + kv_h * kv_s_h + offs_d[None, :] * kv_s_d
        ks_ptrs = KS + n_idx[:, None] * s_s_l + kv_h * s_s_h
        kq = tl.load(k_ptrs, mask=n_mask[:, None], other=0.0 if IS_FP8 else 0)
        ks = tl.load(ks_ptrs, mask=n_mask[:, None], other=0.0)
        k = (kq.to(tl.float32) * ks.to(tl.float32)).to(tl.bfloat16)

        scores = tl.dot(q, tl.trans(k)).to(tl.float32) * scale
        scores = tl.where(n_mask[None, :], scores, -float("inf"))

        m_chunk = tl.max(scores, axis=1)
        m_new = tl.maximum(m, m_chunk)
        alpha = tl.where(m > -float("inf"), tl.exp(m - m_new), 0.0)
        p = tl.where(n_mask[None, :], tl.exp(scores - m_new[:, None]), 0.0)

        v_ptrs = V + n_idx[:, None] * kv_s_l + kv_h * kv_s_h + offs_d[None, :] * kv_s_d
        vs_ptrs = VS + n_idx[:, None] * s_s_l + kv_h * s_s_h
        vq = tl.load(v_ptrs, mask=n_mask[:, None], other=0.0 if IS_FP8 else 0)
        vs = tl.load(vs_ptrs, mask=n_mask[:, None], other=0.0)
        v = (vq.to(tl.float32) * vs.to(tl.float32)).to(tl.bfloat16)

        l = l * alpha + tl.sum(p, axis=1)
        acc = acc * alpha[:, None] + tl.dot(p.to(tl.bfloat16), v).to(tl.float32)
        m = m_new

    base_ml = (kv_h * num_splits + split_id) * GROUP + offs_g
    tl.store(OutM + base_ml, m)
    tl.store(OutL + base_ml, l)
    base_acc = ((kv_h * num_splits + split_id) * GROUP + offs_g[:, None]) * HEAD_DIM + offs_d[None, :]
    tl.store(OutAcc + base_acc, acc)


@triton.jit
def _flash_kv_prefill(
    Q,
    K,
    KS,
    V,
    VS,
    Out,
    q_len,
    total_len,
    q_start_pos,
    scale,
    q_s_b,
    q_s_l,
    q_s_h,
    q_s_d,
    kv_s_b,
    kv_s_l,
    kv_s_h,
    kv_s_d,
    s_s_b,
    s_s_l,
    s_s_h,
    o_s_l,
    o_s_h,
    o_s_d,
    GROUP: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    IS_FP8: tl.constexpr,
):
    q_h = tl.program_id(0)
    tile_m = tl.program_id(1)
    kv_h = q_h // GROUP

    offs_m = tile_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = tl.arange(0, BLOCK_N)
    offs_d = tl.arange(0, HEAD_DIM)
    m_mask = offs_m < q_len
    q_pos = q_start_pos + offs_m

    q_ptrs = Q + offs_m[:, None] * q_s_l + q_h * q_s_h + offs_d[None, :] * q_s_d
    q = tl.load(q_ptrs, mask=m_mask[:, None], other=0.0).to(tl.bfloat16)

    max_k = tl.minimum(total_len, q_start_pos + tile_m * BLOCK_M + BLOCK_M)

    m = tl.full((BLOCK_M,), -float("inf"), dtype=tl.float32)
    l = tl.zeros((BLOCK_M,), dtype=tl.float32)
    acc = tl.zeros((BLOCK_M, HEAD_DIM), dtype=tl.float32)

    for start_n in range(0, max_k, BLOCK_N):
        n_idx = start_n + offs_n
        n_mask = n_idx < total_len

        k_ptrs = K + n_idx[:, None] * kv_s_l + kv_h * kv_s_h + offs_d[None, :] * kv_s_d
        ks_ptrs = KS + n_idx[:, None] * s_s_l + kv_h * s_s_h
        kq = tl.load(k_ptrs, mask=n_mask[:, None], other=0.0 if IS_FP8 else 0)
        ks = tl.load(ks_ptrs, mask=n_mask[:, None], other=0.0)
        k = (kq.to(tl.float32) * ks.to(tl.float32)).to(tl.bfloat16)

        scores = tl.dot(q, tl.trans(k)).to(tl.float32) * scale
        causal_mask = (n_idx[None, :] <= q_pos[:, None]) & n_mask[None, :]
        scores = tl.where(causal_mask, scores, -float("inf"))

        m_chunk = tl.max(scores, axis=1)
        m_new = tl.maximum(m, m_chunk)
        alpha = tl.where(m > -float("inf"), tl.exp(m - m_new), 0.0)
        p = tl.where(causal_mask, tl.exp(scores - m_new[:, None]), 0.0)

        v_ptrs = V + n_idx[:, None] * kv_s_l + kv_h * kv_s_h + offs_d[None, :] * kv_s_d
        vs_ptrs = VS + n_idx[:, None] * s_s_l + kv_h * s_s_h
        vq = tl.load(v_ptrs, mask=n_mask[:, None], other=0.0 if IS_FP8 else 0)
        vs = tl.load(vs_ptrs, mask=n_mask[:, None], other=0.0)
        v = (vq.to(tl.float32) * vs.to(tl.float32)).to(tl.bfloat16)

        l = l * alpha + tl.sum(p, axis=1)
        acc = acc * alpha[:, None] + tl.dot(p.to(tl.bfloat16), v).to(tl.float32)
        m = m_new

    out = (acc / tl.maximum(l[:, None], 1e-20)).to(tl.bfloat16)
    o_ptrs = Out + offs_m[:, None] * o_s_l + q_h * o_s_h + offs_d[None, :] * o_s_d
    tl.store(o_ptrs, out, mask=m_mask[:, None])


def flash_kv_attend(
    q: torch.Tensor,
    k_q: torch.Tensor,
    k_s: torch.Tensor,
    v_q: torch.Tensor,
    v_s: torch.Tensor,
    total_len: int,
    q_start_pos: int,
    scale: Optional[float] = None,
) -> torch.Tensor:
    """Compute causal GQA attention directly over quantized FP8/INT8 KV cache via Triton.

    Args:
        q: [1, q_len, num_q_heads, head_dim]
        k_q, v_q: [1, limit, num_kv_heads, head_dim] (int8 or float8_e4m3fn)
        k_s, v_s: [1, limit, num_kv_heads, 1] (bfloat16)
    """
    q_len = int(q.shape[1])
    num_q_heads = int(q.shape[2])
    num_kv_heads = int(k_q.shape[2])
    head_dim = int(q.shape[3])
    group = num_q_heads // num_kv_heads
    if scale is None:
        scale = 1.0 / math.sqrt(head_dim)

    if q_len == 1:
        block_n = 64
        # Choose splits to saturate Ada SMs (24 SMs on RTX 4060 Laptop) while avoiding tiny splits
        if total_len <= 128:
            num_splits = 1
        elif total_len <= 1024:
            num_splits = 4
        elif total_len <= 8192:
            num_splits = 16
        elif total_len <= 65536:
            num_splits = 32
        else:
            num_splits = 64
        split_n = triton.cdiv(triton.cdiv(total_len, num_splits), block_n) * block_n
        num_splits = triton.cdiv(total_len, split_n)

        out_m = torch.empty((num_kv_heads, num_splits, group), dtype=torch.float32, device=q.device)
        out_l = torch.empty((num_kv_heads, num_splits, group), dtype=torch.float32, device=q.device)
        out_acc = torch.empty((num_kv_heads, num_splits, group, head_dim), dtype=torch.float32, device=q.device)

        _flash_kv_decode_splitk[(num_kv_heads, num_splits)](
            q,
            k_q,
            k_s,
            v_q,
            v_s,
            out_m,
            out_l,
            out_acc,
            total_len,
            num_splits,
            scale,
            *q.stride(),
            *k_q.stride(),
            k_s.stride(0),
            k_s.stride(1),
            k_s.stride(2),
            GROUP=group,
            HEAD_DIM=head_dim,
            BLOCK_N=block_n,
            SPLIT_N=split_n,
            IS_FP8=(k_q.dtype == torch.float8_e4m3fn),
            num_warps=4,
            num_stages=2,
        )

        # Reduce partials in FP32 (tiny tensor: ~num_kv * num_splits * 16 * 128 floats)
        m_max = out_m.amax(dim=1, keepdim=True)
        alpha = torch.exp(out_m - m_max)
        alpha = torch.where(torch.isfinite(out_m), alpha, torch.zeros_like(alpha))
        l_sum = (out_l * alpha).sum(dim=1).clamp_min(1e-20).unsqueeze(-1)
        acc_sum = (out_acc * alpha.unsqueeze(-1)).sum(dim=1)
        out = (acc_sum / l_sum).to(q.dtype)
        return out.reshape(1, num_q_heads, 1, head_dim).transpose(1, 2).contiguous()

    # Prefill path (q_len > 1)
    block_m = 32
    block_n = 64
    out = torch.empty_like(q)
    grid = (num_q_heads, triton.cdiv(q_len, block_m))
    _flash_kv_prefill[grid](
        q,
        k_q,
        k_s,
        v_q,
        v_s,
        out,
        q_len,
        total_len,
        q_start_pos,
        scale,
        *q.stride(),
        *k_q.stride(),
        k_s.stride(0),
        k_s.stride(1),
        k_s.stride(2),
        out.stride(1),
        out.stride(2),
        out.stride(3),
        GROUP=group,
        HEAD_DIM=head_dim,
        BLOCK_M=block_m,
        BLOCK_N=block_n,
        IS_FP8=(k_q.dtype == torch.float8_e4m3fn),
        num_warps=4,
        num_stages=2,
    )
    return out
