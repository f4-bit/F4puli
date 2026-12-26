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
    kv_h = tl.program_id(0)
    split_id = tl.program_id(1)

    split_start = split_id * SPLIT_N
    split_end = tl.minimum(split_start + SPLIT_N, total_len)

    offs_g = tl.arange(0, GROUP)
    offs_d = tl.arange(0, HEAD_DIM)
    offs_n = tl.arange(0, BLOCK_N)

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
    q_len = int(q.shape[1])
    num_q_heads = int(q.shape[2])
    num_kv_heads = int(k_q.shape[2])
    head_dim = int(q.shape[3])
    group = num_q_heads // num_kv_heads
    if scale is None:
        scale = 1.0 / math.sqrt(head_dim)

    if q_len == 1:
        block_n = 64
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

        m_max = out_m.amax(dim=1, keepdim=True)
        alpha = torch.exp(out_m - m_max)
        alpha = torch.where(torch.isfinite(out_m), alpha, torch.zeros_like(alpha))
        l_sum = (out_l * alpha).sum(dim=1).clamp_min(1e-20).unsqueeze(-1)
        acc_sum = (out_acc * alpha.unsqueeze(-1)).sum(dim=1)
        out = (acc_sum / l_sum).to(q.dtype)
        return out.reshape(1, num_q_heads, 1, head_dim).transpose(1, 2).contiguous()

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


@triton.jit
def _global_kv_write_q_dyn(
    K_in,
    V_in,
    K_q,
    K_s,
    V_q,
    V_s,
    PosPtr,
    kv_s_l,
    kv_s_h,
    s_s_l,
    s_s_h,
    HEAD_DIM: tl.constexpr,
    QMAX: tl.constexpr,
    IS_FP8: tl.constexpr,
):
    pos = tl.load(PosPtr)
    kv_h = tl.program_id(0)
    offs_d = tl.arange(0, HEAD_DIM)
    in_off = kv_h * HEAD_DIM + offs_d

    k = tl.load(K_in + in_off).to(tl.float32)
    k_absmax = tl.maximum(tl.max(tl.abs(k), axis=0), 1e-6)
    k_scale = k_absmax / QMAX
    k_scaled = tl.minimum(tl.maximum(k / k_scale, -QMAX), QMAX)
    k_out = k_scaled.to(tl.float8e4nv) if IS_FP8 else tl.extra.cuda.libdevice.rint(k_scaled).to(tl.int8)
    tl.store(K_q + pos * kv_s_l + kv_h * kv_s_h + offs_d, k_out)
    tl.store(K_s + pos * s_s_l + kv_h * s_s_h, k_scale.to(tl.bfloat16))

    v = tl.load(V_in + in_off).to(tl.float32)
    v_absmax = tl.maximum(tl.max(tl.abs(v), axis=0), 1e-6)
    v_scale = v_absmax / QMAX
    v_scaled = tl.minimum(tl.maximum(v / v_scale, -QMAX), QMAX)
    v_out = v_scaled.to(tl.float8e4nv) if IS_FP8 else tl.extra.cuda.libdevice.rint(v_scaled).to(tl.int8)
    tl.store(V_q + pos * kv_s_l + kv_h * kv_s_h + offs_d, v_out)
    tl.store(V_s + pos * s_s_l + kv_h * s_s_h, v_scale.to(tl.bfloat16))


@triton.jit
def _flash_kv_decode_splitk_dyn(
    Q,
    K,
    KS,
    V,
    VS,
    OutM,
    OutL,
    OutAcc,
    PosPtr,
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
    IS_FP8: tl.constexpr,
):
    """CUDA-Graph-safe Split-K FlashDecoding reading total_len = PosPtr[0] + 1 on GPU."""
    kv_h = tl.program_id(0)
    split_id = tl.program_id(1)
    total_len = tl.load(PosPtr) + 1
    blocks_total = (total_len + BLOCK_N - 1) // BLOCK_N
    blocks_per_split = (blocks_total + num_splits - 1) // num_splits
    split_start = split_id * blocks_per_split * BLOCK_N
    split_end = tl.minimum(split_start + blocks_per_split * BLOCK_N, total_len)

    offs_g = tl.arange(0, GROUP)
    offs_d = tl.arange(0, HEAD_DIM)
    offs_n = tl.arange(0, BLOCK_N)

    m = tl.full((GROUP,), -float("inf"), dtype=tl.float32)
    l = tl.zeros((GROUP,), dtype=tl.float32)
    acc = tl.zeros((GROUP, HEAD_DIM), dtype=tl.float32)

    if split_start < split_end:
        q_ptrs = Q + (kv_h * GROUP + offs_g[:, None]) * q_s_h + offs_d[None, :] * q_s_d
        q = tl.load(q_ptrs).to(tl.bfloat16)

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


def flash_kv_write_decode_dyn(
    pos_buf: torch.Tensor,
    k_in: torch.Tensor,
    v_in: torch.Tensor,
    k_q: torch.Tensor,
    k_s: torch.Tensor,
    v_q: torch.Tensor,
    v_s: torch.Tensor,
) -> None:
    is_fp8 = k_q.dtype == torch.float8_e4m3fn
    _global_kv_write_q_dyn[(k_q.shape[2],)](
        k_in,
        v_in,
        k_q,
        k_s,
        v_q,
        v_s,
        pos_buf,
        k_q.stride(1),
        k_q.stride(2),
        k_s.stride(1),
        k_s.stride(2),
        HEAD_DIM=k_q.shape[3],
        QMAX=448.0 if is_fp8 else 127.0,
        IS_FP8=is_fp8,
        num_warps=4,
    )


@triton.jit
def _flash_kv_reduce_splitk(
    OutM,
    OutL,
    OutAcc,
    Out,
    num_splits,
    GROUP: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    NUM_SPLITS_PAD: tl.constexpr,
):
    """Fused Split-K online-softmax reduction replacing ~12 PyTorch micro-ops per global layer."""
    kv_h = tl.program_id(0)
    offs_s = tl.arange(0, NUM_SPLITS_PAD)
    s_mask = offs_s < num_splits
    offs_g = tl.arange(0, GROUP)
    offs_d = tl.arange(0, HEAD_DIM)

    ml_ptrs = (kv_h * num_splits + offs_s[:, None]) * GROUP + offs_g[None, :]
    m = tl.load(OutM + ml_ptrs, mask=s_mask[:, None], other=-float("inf"))
    l = tl.load(OutL + ml_ptrs, mask=s_mask[:, None], other=0.0)

    m_max = tl.max(m, axis=0)
    alpha = tl.where((m > -float("inf")) & s_mask[:, None], tl.exp(m - m_max[None, :]), 0.0)
    l_sum = tl.maximum(tl.sum(l * alpha, axis=0), 1e-20)

    acc = tl.zeros((GROUP, HEAD_DIM), dtype=tl.float32)
    for sp in range(num_splits):
        a_sp = tl.load(OutM + (kv_h * num_splits + sp) * GROUP + offs_g)
        w_sp = tl.where(a_sp > -float("inf"), tl.exp(a_sp - m_max), 0.0)
        acc_ptrs = ((kv_h * num_splits + sp) * GROUP + offs_g[:, None]) * HEAD_DIM + offs_d[None, :]
        acc += tl.load(OutAcc + acc_ptrs) * w_sp[:, None]

    res = (acc / l_sum[:, None]).to(tl.bfloat16)
    o_ptrs = (kv_h * GROUP + offs_g[:, None]) * HEAD_DIM + offs_d[None, :]
    tl.store(Out + o_ptrs, res)


def flash_kv_attend_decode_dyn(
    q: torch.Tensor,
    k_q: torch.Tensor,
    k_s: torch.Tensor,
    v_q: torch.Tensor,
    v_s: torch.Tensor,
    pos_buf: torch.Tensor,
    scale: float,
    num_splits: int = 16,
    out_m: Optional[torch.Tensor] = None,
    out_l: Optional[torch.Tensor] = None,
    out_acc: Optional[torch.Tensor] = None,
    out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    num_q_heads = int(q.shape[2])
    num_kv_heads = int(k_q.shape[2])
    head_dim = int(q.shape[3])
    group = num_q_heads // num_kv_heads
    if out_m is None:
        out_m = torch.empty((num_kv_heads, num_splits, group), dtype=torch.float32, device=q.device)
    if out_l is None:
        out_l = torch.empty((num_kv_heads, num_splits, group), dtype=torch.float32, device=q.device)
    if out_acc is None:
        out_acc = torch.empty((num_kv_heads, num_splits, group, head_dim), dtype=torch.float32, device=q.device)

    _flash_kv_decode_splitk_dyn[(num_kv_heads, num_splits)](
        q,
        k_q,
        k_s,
        v_q,
        v_s,
        out_m,
        out_l,
        out_acc,
        pos_buf,
        num_splits,
        scale,
        *q.stride(),
        *k_q.stride(),
        k_s.stride(0),
        k_s.stride(1),
        k_s.stride(2),
        GROUP=group,
        HEAD_DIM=head_dim,
        BLOCK_N=64,
        IS_FP8=(k_q.dtype == torch.float8_e4m3fn),
        num_warps=4,
        num_stages=2,
    )

    dst = out if out is not None else torch.empty_like(q)
    _flash_kv_reduce_splitk[(num_kv_heads,)](
        out_m,
        out_l,
        out_acc,
        dst,
        num_splits,
        GROUP=group,
        HEAD_DIM=head_dim,
        NUM_SPLITS_PAD=triton.next_power_of_2(num_splits),
        num_warps=4,
    )
    return dst


# --- Asymmetric min-max group-32 INT4 packed global KV cache kernels (80 B/head/tensor) ---

@triton.jit
def _global_kv_write_int4_dyn(
    K_in,
    V_in,
    K_q,
    K_s,
    K_m,
    V_q,
    V_s,
    V_m,
    PosPtr,
    kv_s_l,
    kv_s_h,
    s_s_l,
    s_s_h,
    s_s_g,
):
    """Quantize one token of K/V [1, 1, num_kv_heads, 128] into asymmetric min-max group-32 INT4."""
    pos = tl.load(PosPtr)
    kv_h = tl.program_id(0)
    g32 = tl.program_id(1)
    offs_p = tl.arange(0, 16)  # 16 (even, odd) pairs = 32 elements per group
    base_in = kv_h * 128 + g32 * 32
    even_idx = base_in + 2 * offs_p
    odd_idx = even_idx + 1

    # K
    ke = tl.load(K_in + even_idx).to(tl.float32)
    ko = tl.load(K_in + odd_idx).to(tl.float32)
    k_min = tl.minimum(tl.min(ke, axis=0), tl.min(ko, axis=0))
    k_max = tl.maximum(tl.max(ke, axis=0), tl.max(ko, axis=0))
    k_scale = tl.maximum((k_max - k_min) / 15.0, 1e-6)
    ke_q = tl.minimum(tl.maximum(tl.extra.cuda.libdevice.rint((ke - k_min) / k_scale), 0.0), 15.0).to(tl.uint8)
    ko_q = tl.minimum(tl.maximum(tl.extra.cuda.libdevice.rint((ko - k_min) / k_scale), 0.0), 15.0).to(tl.uint8)
    k_byte = ke_q | (ko_q << 4)
    tl.store(K_q + pos * kv_s_l + kv_h * kv_s_h + g32 * 16 + offs_p, k_byte)
    tl.store(K_s + pos * s_s_l + kv_h * s_s_h + g32 * s_s_g, k_scale.to(tl.bfloat16))
    tl.store(K_m + pos * s_s_l + kv_h * s_s_h + g32 * s_s_g, k_min.to(tl.bfloat16))

    # V
    ve = tl.load(V_in + even_idx).to(tl.float32)
    vo = tl.load(V_in + odd_idx).to(tl.float32)
    v_min = tl.minimum(tl.min(ve, axis=0), tl.min(vo, axis=0))
    v_max = tl.maximum(tl.max(ve, axis=0), tl.max(vo, axis=0))
    v_scale = tl.maximum((v_max - v_min) / 15.0, 1e-6)
    ve_q = tl.minimum(tl.maximum(tl.extra.cuda.libdevice.rint((ve - v_min) / v_scale), 0.0), 15.0).to(tl.uint8)
    vo_q = tl.minimum(tl.maximum(tl.extra.cuda.libdevice.rint((vo - v_min) / v_scale), 0.0), 15.0).to(tl.uint8)
    v_byte = ve_q | (vo_q << 4)
    tl.store(V_q + pos * kv_s_l + kv_h * kv_s_h + g32 * 16 + offs_p, v_byte)
    tl.store(V_s + pos * s_s_l + kv_h * s_s_h + g32 * s_s_g, v_scale.to(tl.bfloat16))
    tl.store(V_m + pos * s_s_l + kv_h * s_s_h + g32 * s_s_g, v_min.to(tl.bfloat16))


@triton.jit
def _flash_kv_decode_splitk_int4_dyn(
    Q,
    K,
    KS,
    KM,
    V,
    VS,
    VM,
    OutM,
    OutL,
    OutAcc,
    PosPtr,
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
    s_s_g,
    GROUP: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    HALF_DIM: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    """CUDA-Graph-safe Split-K FlashDecoding for asymmetric min-max group-32 packed INT4 KV cache."""
    kv_h = tl.program_id(0)
    split_id = tl.program_id(1)
    total_len = tl.load(PosPtr) + 1
    blocks_total = (total_len + BLOCK_N - 1) // BLOCK_N
    blocks_per_split = (blocks_total + num_splits - 1) // num_splits
    split_start = split_id * blocks_per_split * BLOCK_N
    split_end = tl.minimum(split_start + blocks_per_split * BLOCK_N, total_len)

    offs_g = tl.arange(0, GROUP)
    offs_hd = tl.arange(0, HALF_DIM)
    offs_n = tl.arange(0, BLOCK_N)
    grp_idx = offs_hd // 16

    m = tl.full((GROUP,), -float("inf"), dtype=tl.float32)
    l = tl.zeros((GROUP,), dtype=tl.float32)
    acc_e = tl.zeros((GROUP, HALF_DIM), dtype=tl.float32)
    acc_o = tl.zeros((GROUP, HALF_DIM), dtype=tl.float32)

    if split_start < split_end:
        q_base = Q + (kv_h * GROUP + offs_g[:, None]) * q_s_h
        q_even = tl.load(q_base + (2 * offs_hd[None, :]) * q_s_d).to(tl.bfloat16)
        q_odd = tl.load(q_base + (2 * offs_hd[None, :] + 1) * q_s_d).to(tl.bfloat16)

        for start_n in range(split_start, split_end, BLOCK_N):
            n_idx = start_n + offs_n
            n_mask = n_idx < split_end

            k_ptrs = K + n_idx[:, None] * kv_s_l + kv_h * kv_s_h + offs_hd[None, :] * kv_s_d
            s_off = n_idx[:, None] * s_s_l + kv_h * s_s_h + grp_idx[None, :] * s_s_g
            kb = tl.load(k_ptrs, mask=n_mask[:, None], other=0)
            ks = tl.load(KS + s_off, mask=n_mask[:, None], other=0.0).to(tl.float32)
            km = tl.load(KM + s_off, mask=n_mask[:, None], other=0.0).to(tl.float32)
            k_lo = ((kb & 0x0F).to(tl.float32) * ks + km).to(tl.bfloat16)
            k_hi = (((kb >> 4) & 0x0F).to(tl.float32) * ks + km).to(tl.bfloat16)

            scores = (tl.dot(q_even, tl.trans(k_lo)).to(tl.float32) + tl.dot(q_odd, tl.trans(k_hi)).to(tl.float32)) * scale
            scores = tl.where(n_mask[None, :], scores, -float("inf"))

            m_chunk = tl.max(scores, axis=1)
            m_new = tl.maximum(m, m_chunk)
            alpha = tl.where(m > -float("inf"), tl.exp(m - m_new), 0.0)
            p = tl.where(n_mask[None, :], tl.exp(scores - m_new[:, None]), 0.0).to(tl.bfloat16)

            v_ptrs = V + n_idx[:, None] * kv_s_l + kv_h * kv_s_h + offs_hd[None, :] * kv_s_d
            vb = tl.load(v_ptrs, mask=n_mask[:, None], other=0)
            vs = tl.load(VS + s_off, mask=n_mask[:, None], other=0.0).to(tl.float32)
            vm = tl.load(VM + s_off, mask=n_mask[:, None], other=0.0).to(tl.float32)
            v_lo = ((vb & 0x0F).to(tl.float32) * vs + vm).to(tl.bfloat16)
            v_hi = (((vb >> 4) & 0x0F).to(tl.float32) * vs + vm).to(tl.bfloat16)

            l = l * alpha + tl.sum(p.to(tl.float32), axis=1)
            acc_e = acc_e * alpha[:, None] + tl.dot(p, v_lo).to(tl.float32)
            acc_o = acc_o * alpha[:, None] + tl.dot(p, v_hi).to(tl.float32)
            m = m_new

    base_ml = (kv_h * num_splits + split_id) * GROUP + offs_g
    tl.store(OutM + base_ml, m)
    tl.store(OutL + base_ml, l)
    base_acc_e = ((kv_h * num_splits + split_id) * GROUP + offs_g[:, None]) * HEAD_DIM + (2 * offs_hd[None, :])
    tl.store(OutAcc + base_acc_e, acc_e)
    tl.store(OutAcc + base_acc_e + 1, acc_o)


@triton.jit
def _flash_kv_prefill_int4(
    Q,
    K,
    KS,
    KM,
    V,
    VS,
    VM,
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
    s_s_g,
    o_s_l,
    o_s_h,
    o_s_d,
    GROUP: tl.constexpr,
    HALF_DIM: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    q_h = tl.program_id(0)
    tile_m = tl.program_id(1)
    kv_h = q_h // GROUP

    offs_m = tile_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = tl.arange(0, BLOCK_N)
    offs_hd = tl.arange(0, HALF_DIM)
    grp_idx = offs_hd // 16
    m_mask = offs_m < q_len
    q_pos = q_start_pos + offs_m

    q_base = Q + offs_m[:, None] * q_s_l + q_h * q_s_h
    q_even = tl.load(q_base + (2 * offs_hd[None, :]) * q_s_d, mask=m_mask[:, None], other=0.0).to(tl.bfloat16)
    q_odd = tl.load(q_base + (2 * offs_hd[None, :] + 1) * q_s_d, mask=m_mask[:, None], other=0.0).to(tl.bfloat16)

    max_k = tl.minimum(total_len, q_start_pos + tile_m * BLOCK_M + BLOCK_M)

    m = tl.full((BLOCK_M,), -float("inf"), dtype=tl.float32)
    l = tl.zeros((BLOCK_M,), dtype=tl.float32)
    acc_e = tl.zeros((BLOCK_M, HALF_DIM), dtype=tl.float32)
    acc_o = tl.zeros((BLOCK_M, HALF_DIM), dtype=tl.float32)

    for start_n in range(0, max_k, BLOCK_N):
        n_idx = start_n + offs_n
        n_mask = n_idx < total_len

        k_ptrs = K + n_idx[:, None] * kv_s_l + kv_h * kv_s_h + offs_hd[None, :] * kv_s_d
        s_off = n_idx[:, None] * s_s_l + kv_h * s_s_h + grp_idx[None, :] * s_s_g
        kb = tl.load(k_ptrs, mask=n_mask[:, None], other=0)
        ks = tl.load(KS + s_off, mask=n_mask[:, None], other=0.0).to(tl.float32)
        km = tl.load(KM + s_off, mask=n_mask[:, None], other=0.0).to(tl.float32)
        k_lo = ((kb & 0x0F).to(tl.float32) * ks + km).to(tl.bfloat16)
        k_hi = (((kb >> 4) & 0x0F).to(tl.float32) * ks + km).to(tl.bfloat16)

        scores = (tl.dot(q_even, tl.trans(k_lo)).to(tl.float32) + tl.dot(q_odd, tl.trans(k_hi)).to(tl.float32)) * scale
        causal_mask = (n_idx[None, :] <= q_pos[:, None]) & n_mask[None, :]
        scores = tl.where(causal_mask, scores, -float("inf"))

        m_chunk = tl.max(scores, axis=1)
        m_new = tl.maximum(m, m_chunk)
        alpha = tl.where(m > -float("inf"), tl.exp(m - m_new), 0.0)
        p = tl.where(causal_mask, tl.exp(scores - m_new[:, None]), 0.0).to(tl.bfloat16)

        v_ptrs = V + n_idx[:, None] * kv_s_l + kv_h * kv_s_h + offs_hd[None, :] * kv_s_d
        vb = tl.load(v_ptrs, mask=n_mask[:, None], other=0)
        vs = tl.load(VS + s_off, mask=n_mask[:, None], other=0.0).to(tl.float32)
        vm = tl.load(VM + s_off, mask=n_mask[:, None], other=0.0).to(tl.float32)
        v_lo = ((vb & 0x0F).to(tl.float32) * vs + vm).to(tl.bfloat16)
        v_hi = (((vb >> 4) & 0x0F).to(tl.float32) * vs + vm).to(tl.bfloat16)

        l = l * alpha + tl.sum(p.to(tl.float32), axis=1)
        acc_e = acc_e * alpha[:, None] + tl.dot(p, v_lo).to(tl.float32)
        acc_o = acc_o * alpha[:, None] + tl.dot(p, v_hi).to(tl.float32)
        m = m_new

    denom = tl.maximum(l[:, None], 1e-20)
    out_e = (acc_e / denom).to(tl.bfloat16)
    out_o = (acc_o / denom).to(tl.bfloat16)
    o_base = Out + offs_m[:, None] * o_s_l + q_h * o_s_h
    tl.store(o_base + (2 * offs_hd[None, :]) * o_s_d, out_e, mask=m_mask[:, None])
    tl.store(o_base + (2 * offs_hd[None, :] + 1) * o_s_d, out_o, mask=m_mask[:, None])


def flash_kv_write_decode_int4_dyn(
    pos_buf: torch.Tensor,
    k_in: torch.Tensor,
    v_in: torch.Tensor,
    k_q: torch.Tensor,
    k_s: torch.Tensor,
    k_m: torch.Tensor,
    v_q: torch.Tensor,
    v_s: torch.Tensor,
    v_m: torch.Tensor,
) -> None:
    _global_kv_write_int4_dyn[(int(k_q.shape[2]), 4)](
        k_in,
        v_in,
        k_q,
        k_s,
        k_m,
        v_q,
        v_s,
        v_m,
        pos_buf,
        k_q.stride(1),
        k_q.stride(2),
        k_s.stride(1),
        k_s.stride(2),
        k_s.stride(3),
        num_warps=1,
    )


def flash_kv_attend_decode_int4_dyn(
    q: torch.Tensor,
    k_q: torch.Tensor,
    k_s: torch.Tensor,
    k_m: torch.Tensor,
    v_q: torch.Tensor,
    v_s: torch.Tensor,
    v_m: torch.Tensor,
    pos_buf: torch.Tensor,
    scale: float,
    num_splits: int = 16,
    out_m: Optional[torch.Tensor] = None,
    out_l: Optional[torch.Tensor] = None,
    out_acc: Optional[torch.Tensor] = None,
    out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    num_q_heads = int(q.shape[2])
    num_kv_heads = int(k_q.shape[2])
    head_dim = int(q.shape[3])
    group = num_q_heads // num_kv_heads
    if out_m is None:
        out_m = torch.empty((num_kv_heads, num_splits, group), dtype=torch.float32, device=q.device)
    if out_l is None:
        out_l = torch.empty((num_kv_heads, num_splits, group), dtype=torch.float32, device=q.device)
    if out_acc is None:
        out_acc = torch.empty((num_kv_heads, num_splits, group, head_dim), dtype=torch.float32, device=q.device)

    _flash_kv_decode_splitk_int4_dyn[(num_kv_heads, num_splits)](
        q,
        k_q,
        k_s,
        k_m,
        v_q,
        v_s,
        v_m,
        out_m,
        out_l,
        out_acc,
        pos_buf,
        num_splits,
        scale,
        *q.stride(),
        *k_q.stride(),
        *k_s.stride(),
        GROUP=group,
        HEAD_DIM=head_dim,
        HALF_DIM=head_dim // 2,
        BLOCK_N=64,
        num_warps=4,
        num_stages=2,
    )

    dst = out if out is not None else torch.empty_like(q)
    _flash_kv_reduce_splitk[(num_kv_heads,)](
        out_m,
        out_l,
        out_acc,
        dst,
        num_splits,
        GROUP=group,
        HEAD_DIM=head_dim,
        NUM_SPLITS_PAD=triton.next_power_of_2(num_splits),
        num_warps=4,
    )
    return dst


def flash_kv_attend_int4(
    q: torch.Tensor,
    k_q: torch.Tensor,
    k_s: torch.Tensor,
    k_m: torch.Tensor,
    v_q: torch.Tensor,
    v_s: torch.Tensor,
    v_m: torch.Tensor,
    total_len: int,
    q_start_pos: int,
    scale: Optional[float] = None,
) -> torch.Tensor:
    q_len = int(q.shape[1])
    num_q_heads = int(q.shape[2])
    num_kv_heads = int(k_q.shape[2])
    head_dim = int(q.shape[3])
    group = num_q_heads // num_kv_heads
    if scale is None:
        scale = 1.0 / math.sqrt(head_dim)

    if q_len == 1:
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
        pos_buf = torch.tensor([total_len - 1], dtype=torch.int32, device=q.device)
        return flash_kv_attend_decode_int4_dyn(
            q, k_q, k_s, k_m, v_q, v_s, v_m, pos_buf=pos_buf, scale=scale, num_splits=num_splits
        )

    block_m = 32
    block_n = 64
    out = torch.empty_like(q)
    grid = (num_q_heads, triton.cdiv(q_len, block_m))
    _flash_kv_prefill_int4[grid](
        q,
        k_q,
        k_s,
        k_m,
        v_q,
        v_s,
        v_m,
        out,
        q_len,
        total_len,
        q_start_pos,
        scale,
        *q.stride(),
        *k_q.stride(),
        *k_s.stride(),
        out.stride(1),
        out.stride(2),
        out.stride(3),
        GROUP=group,
        HALF_DIM=head_dim // 2,
        BLOCK_M=block_m,
        BLOCK_N=block_n,
        num_warps=4,
        num_stages=2,
    )
    return out


# --- Batch (B tokens) CUDA-Graph-safe FP8/INT8 global KV write + Split-K decode ---

@triton.jit
def _global_kv_write_batch_q_dyn(
    K_in,
    V_in,
    K_q,
    K_s,
    V_q,
    V_s,
    PosPtr,
    in_s_l,
    in_s_h,
    kv_s_l,
    kv_s_h,
    s_s_l,
    s_s_h,
    HEAD_DIM: tl.constexpr,
    QMAX: tl.constexpr,
    IS_FP8: tl.constexpr,
):
    kv_h = tl.program_id(0)
    t = tl.program_id(1)
    pos = tl.load(PosPtr) + t
    offs_d = tl.arange(0, HEAD_DIM)
    in_off = t * in_s_l + kv_h * in_s_h + offs_d

    k = tl.load(K_in + in_off).to(tl.float32)
    k_absmax = tl.maximum(tl.max(tl.abs(k), axis=0), 1e-6)
    k_scale = k_absmax / QMAX
    k_scaled = tl.minimum(tl.maximum(k / k_scale, -QMAX), QMAX)
    k_out = k_scaled.to(tl.float8e4nv) if IS_FP8 else tl.extra.cuda.libdevice.rint(k_scaled).to(tl.int8)
    tl.store(K_q + pos * kv_s_l + kv_h * kv_s_h + offs_d, k_out)
    tl.store(K_s + pos * s_s_l + kv_h * s_s_h, k_scale.to(tl.bfloat16))

    v = tl.load(V_in + in_off).to(tl.float32)
    v_absmax = tl.maximum(tl.max(tl.abs(v), axis=0), 1e-6)
    v_scale = v_absmax / QMAX
    v_scaled = tl.minimum(tl.maximum(v / v_scale, -QMAX), QMAX)
    v_out = v_scaled.to(tl.float8e4nv) if IS_FP8 else tl.extra.cuda.libdevice.rint(v_scaled).to(tl.int8)
    tl.store(V_q + pos * kv_s_l + kv_h * kv_s_h + offs_d, v_out)
    tl.store(V_s + pos * s_s_l + kv_h * s_s_h, v_scale.to(tl.bfloat16))


@triton.jit
def _flash_kv_decode_batch_splitk_dyn(
    Q,
    K,
    KS,
    V,
    VS,
    OutM,
    OutL,
    OutAcc,
    PosPtr,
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
    IS_FP8: tl.constexpr,
):
    """CUDA-Graph-safe batched Split-K FlashDecoding for B query tokens."""
    kv_h = tl.program_id(0)
    split_id = tl.program_id(1)
    t = tl.program_id(2)
    total_len = tl.load(PosPtr) + t + 1
    blocks_total = (total_len + BLOCK_N - 1) // BLOCK_N
    blocks_per_split = (blocks_total + num_splits - 1) // num_splits
    split_start = split_id * blocks_per_split * BLOCK_N
    split_end = tl.minimum(split_start + blocks_per_split * BLOCK_N, total_len)

    offs_g = tl.arange(0, GROUP)
    offs_d = tl.arange(0, HEAD_DIM)
    offs_n = tl.arange(0, BLOCK_N)

    m = tl.full((GROUP,), -float("inf"), dtype=tl.float32)
    l = tl.zeros((GROUP,), dtype=tl.float32)
    acc = tl.zeros((GROUP, HEAD_DIM), dtype=tl.float32)

    if split_start < split_end:
        q_ptrs = Q + t * q_s_l + (kv_h * GROUP + offs_g[:, None]) * q_s_h + offs_d[None, :] * q_s_d
        q = tl.load(q_ptrs).to(tl.bfloat16)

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

    num_kv_heads = tl.num_programs(0)
    base_ml = ((t * num_kv_heads + kv_h) * num_splits + split_id) * GROUP + offs_g
    tl.store(OutM + base_ml, m)
    tl.store(OutL + base_ml, l)
    base_acc = (((t * num_kv_heads + kv_h) * num_splits + split_id) * GROUP + offs_g[:, None]) * HEAD_DIM + offs_d[None, :]
    tl.store(OutAcc + base_acc, acc)


def flash_kv_write_batch_dyn(
    pos_buf: torch.Tensor,
    k_in: torch.Tensor,
    v_in: torch.Tensor,
    k_q: torch.Tensor,
    k_s: torch.Tensor,
    v_q: torch.Tensor,
    v_s: torch.Tensor,
) -> None:
    b_sz = int(k_in.shape[1])
    is_fp8 = k_q.dtype == torch.float8_e4m3fn
    _global_kv_write_batch_q_dyn[(int(k_q.shape[2]), b_sz)](
        k_in,
        v_in,
        k_q,
        k_s,
        v_q,
        v_s,
        pos_buf,
        k_in.stride(1),
        k_in.stride(2),
        k_q.stride(1),
        k_q.stride(2),
        k_s.stride(1),
        k_s.stride(2),
        HEAD_DIM=k_q.shape[3],
        QMAX=448.0 if is_fp8 else 127.0,
        IS_FP8=is_fp8,
        num_warps=4,
    )


def flash_kv_attend_batch_dyn(
    q: torch.Tensor,
    k_q: torch.Tensor,
    k_s: torch.Tensor,
    v_q: torch.Tensor,
    v_s: torch.Tensor,
    pos_buf: torch.Tensor,
    scale: float,
    num_splits: int = 16,
    out_m: Optional[torch.Tensor] = None,
    out_l: Optional[torch.Tensor] = None,
    out_acc: Optional[torch.Tensor] = None,
    out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    b_sz = int(q.shape[1])
    num_q_heads = int(q.shape[2])
    num_kv_heads = int(k_q.shape[2])
    head_dim = int(q.shape[3])
    group = num_q_heads // num_kv_heads
    if out_m is None:
        out_m = torch.empty((b_sz, num_kv_heads, num_splits, group), dtype=torch.float32, device=q.device)
    if out_l is None:
        out_l = torch.empty((b_sz, num_kv_heads, num_splits, group), dtype=torch.float32, device=q.device)
    if out_acc is None:
        out_acc = torch.empty((b_sz, num_kv_heads, num_splits, group, head_dim), dtype=torch.float32, device=q.device)

    _flash_kv_decode_batch_splitk_dyn[(num_kv_heads, num_splits, b_sz)](
        q,
        k_q,
        k_s,
        v_q,
        v_s,
        out_m,
        out_l,
        out_acc,
        pos_buf,
        num_splits,
        scale,
        *q.stride(),
        *k_q.stride(),
        k_s.stride(0),
        k_s.stride(1),
        k_s.stride(2),
        GROUP=group,
        HEAD_DIM=head_dim,
        BLOCK_N=64,
        IS_FP8=(k_q.dtype == torch.float8_e4m3fn),
        num_warps=4,
        num_stages=2,
    )

    m_max = out_m.amax(dim=2, keepdim=True)
    alpha = torch.exp(out_m - m_max)
    alpha = torch.where(torch.isfinite(out_m), alpha, torch.zeros_like(alpha))
    l_sum = (out_l * alpha).sum(dim=2).clamp_min(1e-20).unsqueeze(-1)
    acc_sum = (out_acc * alpha.unsqueeze(-1)).sum(dim=2)
    res = (acc_sum / l_sum).to(q.dtype).reshape(1, b_sz, num_q_heads, head_dim).contiguous()
    if out is not None:
        out.copy_(res)
        return out
    return res


# --- TurboQuant-inspired Hadamard-128 + asymmetric group-64 3-bit KV cache (56 B/head/tensor) ---

_HAD128_CACHE: dict = {}


def get_had128(device: torch.device | str, dtype: torch.dtype = torch.bfloat16) -> torch.Tensor:
    """Return cached normalized orthogonal 128x128 Sylvester Walsh-Hadamard matrix."""
    dev = torch.device(device)
    key = (dev.type, dev.index, dtype)
    h = _HAD128_CACHE.get(key)
    if h is None:
        mat = torch.ones((1, 1), dtype=torch.float32, device=dev)
        for _ in range(7):
            top = torch.cat((mat, mat), dim=1)
            bot = torch.cat((mat, -mat), dim=1)
            mat = torch.cat((top, bot), dim=0)
        h = (mat / math.sqrt(128.0)).to(dtype).contiguous()
        _HAD128_CACHE[key] = h
    return h


def had128(x: torch.Tensor, out: Optional[torch.Tensor] = None) -> torch.Tensor:
    """Orthogonal normalized Hadamard-128 rotation along last dimension (H == H^T == H^-1)."""
    h = get_had128(x.device, x.dtype)
    if out is not None:
        return torch.matmul(x, h, out=out)
    return torch.matmul(x, h)


@triton.jit
def _global_kv_write_tq3_dyn(
    K_rot,
    V_rot,
    K_q,
    K_s,
    K_m,
    V_q,
    V_s,
    V_m,
    PosPtr,
    in_s_h,
    kv_s_l,
    kv_s_h,
    s_s_l,
    s_s_h,
    s_s_g,
):
    """Pack one rotated token [1, 1, kv_heads, 128] into 3 bit-planes x 16 bytes + 2 groups of (scale, min)."""
    pos = tl.load(PosPtr)
    kv_h = tl.program_id(0)
    offs_j = tl.arange(0, 16)
    base_in = kv_h * in_s_h

    # --- K ---
    k0 = tl.load(K_rot + base_in + 0 * 16 + offs_j).to(tl.float32)
    k1 = tl.load(K_rot + base_in + 1 * 16 + offs_j).to(tl.float32)
    k2 = tl.load(K_rot + base_in + 2 * 16 + offs_j).to(tl.float32)
    k3 = tl.load(K_rot + base_in + 3 * 16 + offs_j).to(tl.float32)
    k4 = tl.load(K_rot + base_in + 4 * 16 + offs_j).to(tl.float32)
    k5 = tl.load(K_rot + base_in + 5 * 16 + offs_j).to(tl.float32)
    k6 = tl.load(K_rot + base_in + 6 * 16 + offs_j).to(tl.float32)
    k7 = tl.load(K_rot + base_in + 7 * 16 + offs_j).to(tl.float32)

    km0 = tl.minimum(tl.minimum(tl.min(k0, 0), tl.min(k1, 0)), tl.minimum(tl.min(k2, 0), tl.min(k3, 0)))
    kM0 = tl.maximum(tl.maximum(tl.max(k0, 0), tl.max(k1, 0)), tl.maximum(tl.max(k2, 0), tl.max(k3, 0)))
    ks0 = tl.maximum((kM0 - km0) / 7.0, 1e-6)
    km1 = tl.minimum(tl.minimum(tl.min(k4, 0), tl.min(k5, 0)), tl.minimum(tl.min(k6, 0), tl.min(k7, 0)))
    kM1 = tl.maximum(tl.maximum(tl.max(k4, 0), tl.max(k5, 0)), tl.maximum(tl.max(k6, 0), tl.max(k7, 0)))
    ks1 = tl.maximum((kM1 - km1) / 7.0, 1e-6)

    ku0 = tl.minimum(tl.maximum(tl.extra.cuda.libdevice.rint((k0 - km0) / ks0), 0.0), 7.0).to(tl.uint8)
    ku1 = tl.minimum(tl.maximum(tl.extra.cuda.libdevice.rint((k1 - km0) / ks0), 0.0), 7.0).to(tl.uint8)
    ku2 = tl.minimum(tl.maximum(tl.extra.cuda.libdevice.rint((k2 - km0) / ks0), 0.0), 7.0).to(tl.uint8)
    ku3 = tl.minimum(tl.maximum(tl.extra.cuda.libdevice.rint((k3 - km0) / ks0), 0.0), 7.0).to(tl.uint8)
    ku4 = tl.minimum(tl.maximum(tl.extra.cuda.libdevice.rint((k4 - km1) / ks1), 0.0), 7.0).to(tl.uint8)
    ku5 = tl.minimum(tl.maximum(tl.extra.cuda.libdevice.rint((k5 - km1) / ks1), 0.0), 7.0).to(tl.uint8)
    ku6 = tl.minimum(tl.maximum(tl.extra.cuda.libdevice.rint((k6 - km1) / ks1), 0.0), 7.0).to(tl.uint8)
    ku7 = tl.minimum(tl.maximum(tl.extra.cuda.libdevice.rint((k7 - km1) / ks1), 0.0), 7.0).to(tl.uint8)

    kb0 = ((ku0 & 1) | ((ku1 & 1) << 1) | ((ku2 & 1) << 2) | ((ku3 & 1) << 3)
           | ((ku4 & 1) << 4) | ((ku5 & 1) << 5) | ((ku6 & 1) << 6) | ((ku7 & 1) << 7))
    kb1 = (((ku0 >> 1) & 1) | (((ku1 >> 1) & 1) << 1) | (((ku2 >> 1) & 1) << 2) | (((ku3 >> 1) & 1) << 3)
           | (((ku4 >> 1) & 1) << 4) | (((ku5 >> 1) & 1) << 5) | (((ku6 >> 1) & 1) << 6) | (((ku7 >> 1) & 1) << 7))
    kb2 = (((ku0 >> 2) & 1) | (((ku1 >> 2) & 1) << 1) | (((ku2 >> 2) & 1) << 2) | (((ku3 >> 2) & 1) << 3)
           | (((ku4 >> 2) & 1) << 4) | (((ku5 >> 2) & 1) << 5) | (((ku6 >> 2) & 1) << 6) | (((ku7 >> 2) & 1) << 7))

    ko = pos * kv_s_l + kv_h * kv_s_h + offs_j
    tl.store(K_q + ko, kb0)
    tl.store(K_q + ko + 16, kb1)
    tl.store(K_q + ko + 32, kb2)
    so = pos * s_s_l + kv_h * s_s_h
    tl.store(K_s + so, ks0.to(tl.bfloat16))
    tl.store(K_s + so + s_s_g, ks1.to(tl.bfloat16))
    tl.store(K_m + so, km0.to(tl.bfloat16))
    tl.store(K_m + so + s_s_g, km1.to(tl.bfloat16))

    # --- V ---
    v0 = tl.load(V_rot + base_in + 0 * 16 + offs_j).to(tl.float32)
    v1 = tl.load(V_rot + base_in + 1 * 16 + offs_j).to(tl.float32)
    v2 = tl.load(V_rot + base_in + 2 * 16 + offs_j).to(tl.float32)
    v3 = tl.load(V_rot + base_in + 3 * 16 + offs_j).to(tl.float32)
    v4 = tl.load(V_rot + base_in + 4 * 16 + offs_j).to(tl.float32)
    v5 = tl.load(V_rot + base_in + 5 * 16 + offs_j).to(tl.float32)
    v6 = tl.load(V_rot + base_in + 6 * 16 + offs_j).to(tl.float32)
    v7 = tl.load(V_rot + base_in + 7 * 16 + offs_j).to(tl.float32)

    vm0 = tl.minimum(tl.minimum(tl.min(v0, 0), tl.min(v1, 0)), tl.minimum(tl.min(v2, 0), tl.min(v3, 0)))
    vM0 = tl.maximum(tl.maximum(tl.max(v0, 0), tl.max(v1, 0)), tl.maximum(tl.max(v2, 0), tl.max(v3, 0)))
    vs0 = tl.maximum((vM0 - vm0) / 7.0, 1e-6)
    vm1 = tl.minimum(tl.minimum(tl.min(v4, 0), tl.min(v5, 0)), tl.minimum(tl.min(v6, 0), tl.min(v7, 0)))
    vM1 = tl.maximum(tl.maximum(tl.max(v4, 0), tl.max(v5, 0)), tl.maximum(tl.max(v6, 0), tl.max(v7, 0)))
    vs1 = tl.maximum((vM1 - vm1) / 7.0, 1e-6)

    vu0 = tl.minimum(tl.maximum(tl.extra.cuda.libdevice.rint((v0 - vm0) / vs0), 0.0), 7.0).to(tl.uint8)
    vu1 = tl.minimum(tl.maximum(tl.extra.cuda.libdevice.rint((v1 - vm0) / vs0), 0.0), 7.0).to(tl.uint8)
    vu2 = tl.minimum(tl.maximum(tl.extra.cuda.libdevice.rint((v2 - vm0) / vs0), 0.0), 7.0).to(tl.uint8)
    vu3 = tl.minimum(tl.maximum(tl.extra.cuda.libdevice.rint((v3 - vm0) / vs0), 0.0), 7.0).to(tl.uint8)
    vu4 = tl.minimum(tl.maximum(tl.extra.cuda.libdevice.rint((v4 - vm1) / vs1), 0.0), 7.0).to(tl.uint8)
    vu5 = tl.minimum(tl.maximum(tl.extra.cuda.libdevice.rint((v5 - vm1) / vs1), 0.0), 7.0).to(tl.uint8)
    vu6 = tl.minimum(tl.maximum(tl.extra.cuda.libdevice.rint((v6 - vm1) / vs1), 0.0), 7.0).to(tl.uint8)
    vu7 = tl.minimum(tl.maximum(tl.extra.cuda.libdevice.rint((v7 - vm1) / vs1), 0.0), 7.0).to(tl.uint8)

    vb0 = ((vu0 & 1) | ((vu1 & 1) << 1) | ((vu2 & 1) << 2) | ((vu3 & 1) << 3)
           | ((vu4 & 1) << 4) | ((vu5 & 1) << 5) | ((vu6 & 1) << 6) | ((vu7 & 1) << 7))
    vb1 = (((vu0 >> 1) & 1) | (((vu1 >> 1) & 1) << 1) | (((vu2 >> 1) & 1) << 2) | (((vu3 >> 1) & 1) << 3)
           | (((vu4 >> 1) & 1) << 4) | (((vu5 >> 1) & 1) << 5) | (((vu6 >> 1) & 1) << 6) | (((vu7 >> 1) & 1) << 7))
    vb2 = (((vu0 >> 2) & 1) | (((vu1 >> 2) & 1) << 1) | (((vu2 >> 2) & 1) << 2) | (((vu3 >> 2) & 1) << 3)
           | (((vu4 >> 2) & 1) << 4) | (((vu5 >> 2) & 1) << 5) | (((vu6 >> 2) & 1) << 6) | (((vu7 >> 2) & 1) << 7))

    tl.store(V_q + ko, vb0)
    tl.store(V_q + ko + 16, vb1)
    tl.store(V_q + ko + 32, vb2)
    tl.store(V_s + so, vs0.to(tl.bfloat16))
    tl.store(V_s + so + s_s_g, vs1.to(tl.bfloat16))
    tl.store(V_m + so, vm0.to(tl.bfloat16))
    tl.store(V_m + so + s_s_g, vm1.to(tl.bfloat16))


@triton.jit
def _flash_kv_decode_splitk_tq3_dyn(
    Q_rot,
    K,
    KS,
    KM,
    V,
    VS,
    VM,
    OutM,
    OutL,
    OutAcc,
    PosPtr,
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
    s_s_g,
    GROUP: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    """Split-K FlashDecoding for Hadamard-128 + group-64 3-bit KV with factored scale/min math."""
    kv_h = tl.program_id(0)
    split_id = tl.program_id(1)
    total_len = tl.load(PosPtr) + 1
    blocks_total = (total_len + BLOCK_N - 1) // BLOCK_N
    blocks_per_split = (blocks_total + num_splits - 1) // num_splits
    split_start = split_id * blocks_per_split * BLOCK_N
    split_end = tl.minimum(split_start + blocks_per_split * BLOCK_N, total_len)

    offs_g = tl.arange(0, GROUP)
    offs_j = tl.arange(0, 16)
    offs_n = tl.arange(0, BLOCK_N)

    m = tl.full((GROUP,), -float("inf"), dtype=tl.float32)
    l = tl.zeros((GROUP,), dtype=tl.float32)
    acc0 = tl.zeros((GROUP, 16), dtype=tl.float32)
    acc1 = tl.zeros((GROUP, 16), dtype=tl.float32)
    acc2 = tl.zeros((GROUP, 16), dtype=tl.float32)
    acc3 = tl.zeros((GROUP, 16), dtype=tl.float32)
    acc4 = tl.zeros((GROUP, 16), dtype=tl.float32)
    acc5 = tl.zeros((GROUP, 16), dtype=tl.float32)
    acc6 = tl.zeros((GROUP, 16), dtype=tl.float32)
    acc7 = tl.zeros((GROUP, 16), dtype=tl.float32)
    off0 = tl.zeros((GROUP,), dtype=tl.float32)
    off1 = tl.zeros((GROUP,), dtype=tl.float32)

    if split_start < split_end:
        qb = Q_rot + (kv_h * GROUP + offs_g[:, None]) * q_s_h
        q0 = tl.load(qb + (0 * 16 + offs_j[None, :]) * q_s_d).to(tl.bfloat16)
        q1 = tl.load(qb + (1 * 16 + offs_j[None, :]) * q_s_d).to(tl.bfloat16)
        q2 = tl.load(qb + (2 * 16 + offs_j[None, :]) * q_s_d).to(tl.bfloat16)
        q3 = tl.load(qb + (3 * 16 + offs_j[None, :]) * q_s_d).to(tl.bfloat16)
        q4 = tl.load(qb + (4 * 16 + offs_j[None, :]) * q_s_d).to(tl.bfloat16)
        q5 = tl.load(qb + (5 * 16 + offs_j[None, :]) * q_s_d).to(tl.bfloat16)
        q6 = tl.load(qb + (6 * 16 + offs_j[None, :]) * q_s_d).to(tl.bfloat16)
        q7 = tl.load(qb + (7 * 16 + offs_j[None, :]) * q_s_d).to(tl.bfloat16)
        q_sum0 = (
            tl.sum(q0.to(tl.float32), axis=1)
            + tl.sum(q1.to(tl.float32), axis=1)
            + tl.sum(q2.to(tl.float32), axis=1)
            + tl.sum(q3.to(tl.float32), axis=1)
        )
        q_sum1 = (
            tl.sum(q4.to(tl.float32), axis=1)
            + tl.sum(q5.to(tl.float32), axis=1)
            + tl.sum(q6.to(tl.float32), axis=1)
            + tl.sum(q7.to(tl.float32), axis=1)
        )

        for start_n in range(split_start, split_end, BLOCK_N):
            n_idx = start_n + offs_n
            n_mask = n_idx < split_end
            k_base = K + n_idx[:, None] * kv_s_l + kv_h * kv_s_h + offs_j[None, :] * kv_s_d
            s_base = n_idx * s_s_l + kv_h * s_s_h

            kb0 = tl.load(k_base, mask=n_mask[:, None], other=0)
            kb1 = tl.load(k_base + 16 * kv_s_d, mask=n_mask[:, None], other=0)
            kb2 = tl.load(k_base + 32 * kv_s_d, mask=n_mask[:, None], other=0)
            ks0 = tl.load(KS + s_base, mask=n_mask, other=0.0).to(tl.float32)
            ks1 = tl.load(KS + s_base + s_s_g, mask=n_mask, other=0.0).to(tl.float32)
            km0 = tl.load(KM + s_base, mask=n_mask, other=0.0).to(tl.float32)
            km1 = tl.load(KM + s_base + s_s_g, mask=n_mask, other=0.0).to(tl.float32)

            ku0 = (((kb0 >> 0) & 1) | (((kb1 >> 0) & 1) << 1) | (((kb2 >> 0) & 1) << 2)).to(tl.bfloat16)
            ku1 = (((kb0 >> 1) & 1) | (((kb1 >> 1) & 1) << 1) | (((kb2 >> 1) & 1) << 2)).to(tl.bfloat16)
            ku2 = (((kb0 >> 2) & 1) | (((kb1 >> 2) & 1) << 1) | (((kb2 >> 2) & 1) << 2)).to(tl.bfloat16)
            ku3 = (((kb0 >> 3) & 1) | (((kb1 >> 3) & 1) << 1) | (((kb2 >> 3) & 1) << 2)).to(tl.bfloat16)
            ku4 = (((kb0 >> 4) & 1) | (((kb1 >> 4) & 1) << 1) | (((kb2 >> 4) & 1) << 2)).to(tl.bfloat16)
            ku5 = (((kb0 >> 5) & 1) | (((kb1 >> 5) & 1) << 1) | (((kb2 >> 5) & 1) << 2)).to(tl.bfloat16)
            ku6 = (((kb0 >> 6) & 1) | (((kb1 >> 6) & 1) << 1) | (((kb2 >> 6) & 1) << 2)).to(tl.bfloat16)
            ku7 = (((kb0 >> 7) & 1) | (((kb1 >> 7) & 1) << 1) | (((kb2 >> 7) & 1) << 2)).to(tl.bfloat16)

            raw0 = (
                tl.dot(q0, tl.trans(ku0)).to(tl.float32)
                + tl.dot(q1, tl.trans(ku1)).to(tl.float32)
                + tl.dot(q2, tl.trans(ku2)).to(tl.float32)
                + tl.dot(q3, tl.trans(ku3)).to(tl.float32)
            )
            raw1 = (
                tl.dot(q4, tl.trans(ku4)).to(tl.float32)
                + tl.dot(q5, tl.trans(ku5)).to(tl.float32)
                + tl.dot(q6, tl.trans(ku6)).to(tl.float32)
                + tl.dot(q7, tl.trans(ku7)).to(tl.float32)
            )
            scores = (
                raw0 * ks0[None, :]
                + q_sum0[:, None] * km0[None, :]
                + raw1 * ks1[None, :]
                + q_sum1[:, None] * km1[None, :]
            ) * scale
            scores = tl.where(n_mask[None, :], scores, -float("inf"))

            m_chunk = tl.max(scores, axis=1)
            m_new = tl.maximum(m, m_chunk)
            alpha = tl.where(m > -float("inf"), tl.exp(m - m_new), 0.0)
            p_f = tl.where(n_mask[None, :], tl.exp(scores - m_new[:, None]), 0.0)

            v_base = V + n_idx[:, None] * kv_s_l + kv_h * kv_s_h + offs_j[None, :] * kv_s_d
            vb0 = tl.load(v_base, mask=n_mask[:, None], other=0)
            vb1 = tl.load(v_base + 16 * kv_s_d, mask=n_mask[:, None], other=0)
            vb2 = tl.load(v_base + 32 * kv_s_d, mask=n_mask[:, None], other=0)
            vs0 = tl.load(VS + s_base, mask=n_mask, other=0.0).to(tl.float32)
            vs1 = tl.load(VS + s_base + s_s_g, mask=n_mask, other=0.0).to(tl.float32)
            vm0 = tl.load(VM + s_base, mask=n_mask, other=0.0).to(tl.float32)
            vm1 = tl.load(VM + s_base + s_s_g, mask=n_mask, other=0.0).to(tl.float32)

            p_s0 = (p_f * vs0[None, :]).to(tl.bfloat16)
            p_s1 = (p_f * vs1[None, :]).to(tl.bfloat16)

            vu0 = (((vb0 >> 0) & 1) | (((vb1 >> 0) & 1) << 1) | (((vb2 >> 0) & 1) << 2)).to(tl.bfloat16)
            vu1 = (((vb0 >> 1) & 1) | (((vb1 >> 1) & 1) << 1) | (((vb2 >> 1) & 1) << 2)).to(tl.bfloat16)
            vu2 = (((vb0 >> 2) & 1) | (((vb1 >> 2) & 1) << 1) | (((vb2 >> 2) & 1) << 2)).to(tl.bfloat16)
            vu3 = (((vb0 >> 3) & 1) | (((vb1 >> 3) & 1) << 1) | (((vb2 >> 3) & 1) << 2)).to(tl.bfloat16)
            vu4 = (((vb0 >> 4) & 1) | (((vb1 >> 4) & 1) << 1) | (((vb2 >> 4) & 1) << 2)).to(tl.bfloat16)
            vu5 = (((vb0 >> 5) & 1) | (((vb1 >> 5) & 1) << 1) | (((vb2 >> 5) & 1) << 2)).to(tl.bfloat16)
            vu6 = (((vb0 >> 6) & 1) | (((vb1 >> 6) & 1) << 1) | (((vb2 >> 6) & 1) << 2)).to(tl.bfloat16)
            vu7 = (((vb0 >> 7) & 1) | (((vb1 >> 7) & 1) << 1) | (((vb2 >> 7) & 1) << 2)).to(tl.bfloat16)

            l = l * alpha + tl.sum(p_f, axis=1)
            off0 = off0 * alpha + tl.sum(p_f * vm0[None, :], axis=1)
            off1 = off1 * alpha + tl.sum(p_f * vm1[None, :], axis=1)
            acc0 = acc0 * alpha[:, None] + tl.dot(p_s0, vu0).to(tl.float32)
            acc1 = acc1 * alpha[:, None] + tl.dot(p_s0, vu1).to(tl.float32)
            acc2 = acc2 * alpha[:, None] + tl.dot(p_s0, vu2).to(tl.float32)
            acc3 = acc3 * alpha[:, None] + tl.dot(p_s0, vu3).to(tl.float32)
            acc4 = acc4 * alpha[:, None] + tl.dot(p_s1, vu4).to(tl.float32)
            acc5 = acc5 * alpha[:, None] + tl.dot(p_s1, vu5).to(tl.float32)
            acc6 = acc6 * alpha[:, None] + tl.dot(p_s1, vu6).to(tl.float32)
            acc7 = acc7 * alpha[:, None] + tl.dot(p_s1, vu7).to(tl.float32)
            m = m_new

    base_ml = (kv_h * num_splits + split_id) * GROUP + offs_g
    tl.store(OutM + base_ml, m)
    tl.store(OutL + base_ml, l)
    base_acc = ((kv_h * num_splits + split_id) * GROUP + offs_g[:, None]) * HEAD_DIM
    tl.store(OutAcc + base_acc + 0 * 16 + offs_j[None, :], acc0 + off0[:, None])
    tl.store(OutAcc + base_acc + 1 * 16 + offs_j[None, :], acc1 + off0[:, None])
    tl.store(OutAcc + base_acc + 2 * 16 + offs_j[None, :], acc2 + off0[:, None])
    tl.store(OutAcc + base_acc + 3 * 16 + offs_j[None, :], acc3 + off0[:, None])
    tl.store(OutAcc + base_acc + 4 * 16 + offs_j[None, :], acc4 + off1[:, None])
    tl.store(OutAcc + base_acc + 5 * 16 + offs_j[None, :], acc5 + off1[:, None])
    tl.store(OutAcc + base_acc + 6 * 16 + offs_j[None, :], acc6 + off1[:, None])
    tl.store(OutAcc + base_acc + 7 * 16 + offs_j[None, :], acc7 + off1[:, None])


@triton.jit
def _flash_kv_prefill_tq3(
    Q_rot,
    K,
    KS,
    KM,
    V,
    VS,
    VM,
    Out_rot,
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
    s_s_g,
    o_s_l,
    o_s_h,
    o_s_d,
    GROUP: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    q_h = tl.program_id(0)
    tile_m = tl.program_id(1)
    kv_h = q_h // GROUP

    offs_m = tile_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = tl.arange(0, BLOCK_N)
    offs_j = tl.arange(0, 16)
    m_mask = offs_m < q_len
    q_pos = q_start_pos + offs_m

    qb = Q_rot + offs_m[:, None] * q_s_l + q_h * q_s_h
    q0 = tl.load(qb + (0 * 16 + offs_j[None, :]) * q_s_d, mask=m_mask[:, None], other=0.0).to(tl.bfloat16)
    q1 = tl.load(qb + (1 * 16 + offs_j[None, :]) * q_s_d, mask=m_mask[:, None], other=0.0).to(tl.bfloat16)
    q2 = tl.load(qb + (2 * 16 + offs_j[None, :]) * q_s_d, mask=m_mask[:, None], other=0.0).to(tl.bfloat16)
    q3 = tl.load(qb + (3 * 16 + offs_j[None, :]) * q_s_d, mask=m_mask[:, None], other=0.0).to(tl.bfloat16)
    q4 = tl.load(qb + (4 * 16 + offs_j[None, :]) * q_s_d, mask=m_mask[:, None], other=0.0).to(tl.bfloat16)
    q5 = tl.load(qb + (5 * 16 + offs_j[None, :]) * q_s_d, mask=m_mask[:, None], other=0.0).to(tl.bfloat16)
    q6 = tl.load(qb + (6 * 16 + offs_j[None, :]) * q_s_d, mask=m_mask[:, None], other=0.0).to(tl.bfloat16)
    q7 = tl.load(qb + (7 * 16 + offs_j[None, :]) * q_s_d, mask=m_mask[:, None], other=0.0).to(tl.bfloat16)
    q_sum0 = (
        tl.sum(q0.to(tl.float32), axis=1)
        + tl.sum(q1.to(tl.float32), axis=1)
        + tl.sum(q2.to(tl.float32), axis=1)
        + tl.sum(q3.to(tl.float32), axis=1)
    )
    q_sum1 = (
        tl.sum(q4.to(tl.float32), axis=1)
        + tl.sum(q5.to(tl.float32), axis=1)
        + tl.sum(q6.to(tl.float32), axis=1)
        + tl.sum(q7.to(tl.float32), axis=1)
    )

    max_k = tl.minimum(total_len, q_start_pos + tile_m * BLOCK_M + BLOCK_M)
    m = tl.full((BLOCK_M,), -float("inf"), dtype=tl.float32)
    l = tl.zeros((BLOCK_M,), dtype=tl.float32)
    acc0 = tl.zeros((BLOCK_M, 16), dtype=tl.float32)
    acc1 = tl.zeros((BLOCK_M, 16), dtype=tl.float32)
    acc2 = tl.zeros((BLOCK_M, 16), dtype=tl.float32)
    acc3 = tl.zeros((BLOCK_M, 16), dtype=tl.float32)
    acc4 = tl.zeros((BLOCK_M, 16), dtype=tl.float32)
    acc5 = tl.zeros((BLOCK_M, 16), dtype=tl.float32)
    acc6 = tl.zeros((BLOCK_M, 16), dtype=tl.float32)
    acc7 = tl.zeros((BLOCK_M, 16), dtype=tl.float32)
    off0 = tl.zeros((BLOCK_M,), dtype=tl.float32)
    off1 = tl.zeros((BLOCK_M,), dtype=tl.float32)

    for start_n in range(0, max_k, BLOCK_N):
        n_idx = start_n + offs_n
        n_mask = n_idx < total_len
        k_base = K + n_idx[:, None] * kv_s_l + kv_h * kv_s_h + offs_j[None, :] * kv_s_d
        s_base = n_idx * s_s_l + kv_h * s_s_h

        kb0 = tl.load(k_base, mask=n_mask[:, None], other=0)
        kb1 = tl.load(k_base + 16 * kv_s_d, mask=n_mask[:, None], other=0)
        kb2 = tl.load(k_base + 32 * kv_s_d, mask=n_mask[:, None], other=0)
        ks0 = tl.load(KS + s_base, mask=n_mask, other=0.0).to(tl.float32)
        ks1 = tl.load(KS + s_base + s_s_g, mask=n_mask, other=0.0).to(tl.float32)
        km0 = tl.load(KM + s_base, mask=n_mask, other=0.0).to(tl.float32)
        km1 = tl.load(KM + s_base + s_s_g, mask=n_mask, other=0.0).to(tl.float32)

        ku0 = (((kb0 >> 0) & 1) | (((kb1 >> 0) & 1) << 1) | (((kb2 >> 0) & 1) << 2)).to(tl.bfloat16)
        ku1 = (((kb0 >> 1) & 1) | (((kb1 >> 1) & 1) << 1) | (((kb2 >> 1) & 1) << 2)).to(tl.bfloat16)
        ku2 = (((kb0 >> 2) & 1) | (((kb1 >> 2) & 1) << 1) | (((kb2 >> 2) & 1) << 2)).to(tl.bfloat16)
        ku3 = (((kb0 >> 3) & 1) | (((kb1 >> 3) & 1) << 1) | (((kb2 >> 3) & 1) << 2)).to(tl.bfloat16)
        ku4 = (((kb0 >> 4) & 1) | (((kb1 >> 4) & 1) << 1) | (((kb2 >> 4) & 1) << 2)).to(tl.bfloat16)
        ku5 = (((kb0 >> 5) & 1) | (((kb1 >> 5) & 1) << 1) | (((kb2 >> 5) & 1) << 2)).to(tl.bfloat16)
        ku6 = (((kb0 >> 6) & 1) | (((kb1 >> 6) & 1) << 1) | (((kb2 >> 6) & 1) << 2)).to(tl.bfloat16)
        ku7 = (((kb0 >> 7) & 1) | (((kb1 >> 7) & 1) << 1) | (((kb2 >> 7) & 1) << 2)).to(tl.bfloat16)

        raw0 = (
            tl.dot(q0, tl.trans(ku0)).to(tl.float32)
            + tl.dot(q1, tl.trans(ku1)).to(tl.float32)
            + tl.dot(q2, tl.trans(ku2)).to(tl.float32)
            + tl.dot(q3, tl.trans(ku3)).to(tl.float32)
        )
        raw1 = (
            tl.dot(q4, tl.trans(ku4)).to(tl.float32)
            + tl.dot(q5, tl.trans(ku5)).to(tl.float32)
            + tl.dot(q6, tl.trans(ku6)).to(tl.float32)
            + tl.dot(q7, tl.trans(ku7)).to(tl.float32)
        )
        scores = (
            raw0 * ks0[None, :]
            + q_sum0[:, None] * km0[None, :]
            + raw1 * ks1[None, :]
            + q_sum1[:, None] * km1[None, :]
        ) * scale
        causal_mask = (n_idx[None, :] <= q_pos[:, None]) & n_mask[None, :]
        scores = tl.where(causal_mask, scores, -float("inf"))

        m_chunk = tl.max(scores, axis=1)
        m_new = tl.maximum(m, m_chunk)
        alpha = tl.where(m > -float("inf"), tl.exp(m - m_new), 0.0)
        p_f = tl.where(causal_mask, tl.exp(scores - m_new[:, None]), 0.0)

        v_base = V + n_idx[:, None] * kv_s_l + kv_h * kv_s_h + offs_j[None, :] * kv_s_d
        vb0 = tl.load(v_base, mask=n_mask[:, None], other=0)
        vb1 = tl.load(v_base + 16 * kv_s_d, mask=n_mask[:, None], other=0)
        vb2 = tl.load(v_base + 32 * kv_s_d, mask=n_mask[:, None], other=0)
        vs0 = tl.load(VS + s_base, mask=n_mask, other=0.0).to(tl.float32)
        vs1 = tl.load(VS + s_base + s_s_g, mask=n_mask, other=0.0).to(tl.float32)
        vm0 = tl.load(VM + s_base, mask=n_mask, other=0.0).to(tl.float32)
        vm1 = tl.load(VM + s_base + s_s_g, mask=n_mask, other=0.0).to(tl.float32)

        p_s0 = (p_f * vs0[None, :]).to(tl.bfloat16)
        p_s1 = (p_f * vs1[None, :]).to(tl.bfloat16)

        vu0 = (((vb0 >> 0) & 1) | (((vb1 >> 0) & 1) << 1) | (((vb2 >> 0) & 1) << 2)).to(tl.bfloat16)
        vu1 = (((vb0 >> 1) & 1) | (((vb1 >> 1) & 1) << 1) | (((vb2 >> 1) & 1) << 2)).to(tl.bfloat16)
        vu2 = (((vb0 >> 2) & 1) | (((vb1 >> 2) & 1) << 1) | (((vb2 >> 2) & 1) << 2)).to(tl.bfloat16)
        vu3 = (((vb0 >> 3) & 1) | (((vb1 >> 3) & 1) << 1) | (((vb2 >> 3) & 1) << 2)).to(tl.bfloat16)
        vu4 = (((vb0 >> 4) & 1) | (((vb1 >> 4) & 1) << 1) | (((vb2 >> 4) & 1) << 2)).to(tl.bfloat16)
        vu5 = (((vb0 >> 5) & 1) | (((vb1 >> 5) & 1) << 1) | (((vb2 >> 5) & 1) << 2)).to(tl.bfloat16)
        vu6 = (((vb0 >> 6) & 1) | (((vb1 >> 6) & 1) << 1) | (((vb2 >> 6) & 1) << 2)).to(tl.bfloat16)
        vu7 = (((vb0 >> 7) & 1) | (((vb1 >> 7) & 1) << 1) | (((vb2 >> 7) & 1) << 2)).to(tl.bfloat16)

        l = l * alpha + tl.sum(p_f, axis=1)
        off0 = off0 * alpha + tl.sum(p_f * vm0[None, :], axis=1)
        off1 = off1 * alpha + tl.sum(p_f * vm1[None, :], axis=1)
        acc0 = acc0 * alpha[:, None] + tl.dot(p_s0, vu0).to(tl.float32)
        acc1 = acc1 * alpha[:, None] + tl.dot(p_s0, vu1).to(tl.float32)
        acc2 = acc2 * alpha[:, None] + tl.dot(p_s0, vu2).to(tl.float32)
        acc3 = acc3 * alpha[:, None] + tl.dot(p_s0, vu3).to(tl.float32)
        acc4 = acc4 * alpha[:, None] + tl.dot(p_s1, vu4).to(tl.float32)
        acc5 = acc5 * alpha[:, None] + tl.dot(p_s1, vu5).to(tl.float32)
        acc6 = acc6 * alpha[:, None] + tl.dot(p_s1, vu6).to(tl.float32)
        acc7 = acc7 * alpha[:, None] + tl.dot(p_s1, vu7).to(tl.float32)
        m = m_new

    denom = tl.maximum(l[:, None], 1e-20)
    ob = Out_rot + offs_m[:, None] * o_s_l + q_h * o_s_h
    tl.store(ob + (0 * 16 + offs_j[None, :]) * o_s_d, ((acc0 + off0[:, None]) / denom).to(tl.bfloat16), mask=m_mask[:, None])
    tl.store(ob + (1 * 16 + offs_j[None, :]) * o_s_d, ((acc1 + off0[:, None]) / denom).to(tl.bfloat16), mask=m_mask[:, None])
    tl.store(ob + (2 * 16 + offs_j[None, :]) * o_s_d, ((acc2 + off0[:, None]) / denom).to(tl.bfloat16), mask=m_mask[:, None])
    tl.store(ob + (3 * 16 + offs_j[None, :]) * o_s_d, ((acc3 + off0[:, None]) / denom).to(tl.bfloat16), mask=m_mask[:, None])
    tl.store(ob + (4 * 16 + offs_j[None, :]) * o_s_d, ((acc4 + off1[:, None]) / denom).to(tl.bfloat16), mask=m_mask[:, None])
    tl.store(ob + (5 * 16 + offs_j[None, :]) * o_s_d, ((acc5 + off1[:, None]) / denom).to(tl.bfloat16), mask=m_mask[:, None])
    tl.store(ob + (6 * 16 + offs_j[None, :]) * o_s_d, ((acc6 + off1[:, None]) / denom).to(tl.bfloat16), mask=m_mask[:, None])
    tl.store(ob + (7 * 16 + offs_j[None, :]) * o_s_d, ((acc7 + off1[:, None]) / denom).to(tl.bfloat16), mask=m_mask[:, None])


def flash_kv_write_decode_tq3_dyn(
    pos_buf: torch.Tensor,
    k_in: torch.Tensor,
    v_in: torch.Tensor,
    k_q: torch.Tensor,
    k_s: torch.Tensor,
    k_m: torch.Tensor,
    v_q: torch.Tensor,
    v_s: torch.Tensor,
    v_m: torch.Tensor,
) -> None:
    k_rot = had128(k_in).contiguous()
    v_rot = had128(v_in).contiguous()
    _global_kv_write_tq3_dyn[(int(k_q.shape[2]),)](
        k_rot,
        v_rot,
        k_q,
        k_s,
        k_m,
        v_q,
        v_s,
        v_m,
        pos_buf,
        k_rot.stride(2),
        k_q.stride(1),
        k_q.stride(2),
        k_s.stride(1),
        k_s.stride(2),
        k_s.stride(3),
        num_warps=1,
    )


def flash_kv_attend_decode_tq3_dyn(
    q: torch.Tensor,
    k_q: torch.Tensor,
    k_s: torch.Tensor,
    k_m: torch.Tensor,
    v_q: torch.Tensor,
    v_s: torch.Tensor,
    v_m: torch.Tensor,
    pos_buf: torch.Tensor,
    scale: float,
    num_splits: int = 16,
    out_m: Optional[torch.Tensor] = None,
    out_l: Optional[torch.Tensor] = None,
    out_acc: Optional[torch.Tensor] = None,
    out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    num_q_heads = int(q.shape[2])
    num_kv_heads = int(k_q.shape[2])
    head_dim = int(q.shape[3])
    group = num_q_heads // num_kv_heads
    if out_m is None:
        out_m = torch.empty((num_kv_heads, num_splits, group), dtype=torch.float32, device=q.device)
    if out_l is None:
        out_l = torch.empty((num_kv_heads, num_splits, group), dtype=torch.float32, device=q.device)
    if out_acc is None:
        out_acc = torch.empty((num_kv_heads, num_splits, group, head_dim), dtype=torch.float32, device=q.device)

    q_rot = had128(q).contiguous()
    _flash_kv_decode_splitk_tq3_dyn[(num_kv_heads, num_splits)](
        q_rot,
        k_q,
        k_s,
        k_m,
        v_q,
        v_s,
        v_m,
        out_m,
        out_l,
        out_acc,
        pos_buf,
        num_splits,
        scale,
        *q_rot.stride(),
        *k_q.stride(),
        *k_s.stride(),
        GROUP=group,
        HEAD_DIM=head_dim,
        BLOCK_N=64,
        num_warps=4,
        num_stages=2,
    )

    tmp = torch.empty_like(q_rot)
    _flash_kv_reduce_splitk[(num_kv_heads,)](
        out_m,
        out_l,
        out_acc,
        tmp,
        num_splits,
        GROUP=group,
        HEAD_DIM=head_dim,
        NUM_SPLITS_PAD=triton.next_power_of_2(num_splits),
        num_warps=4,
    )
    return had128(tmp, out=out)


def flash_kv_attend_tq3(
    q: torch.Tensor,
    k_q: torch.Tensor,
    k_s: torch.Tensor,
    k_m: torch.Tensor,
    v_q: torch.Tensor,
    v_s: torch.Tensor,
    v_m: torch.Tensor,
    total_len: int,
    q_start_pos: int,
    scale: Optional[float] = None,
) -> torch.Tensor:
    q_len = int(q.shape[1])
    num_q_heads = int(q.shape[2])
    num_kv_heads = int(k_q.shape[2])
    head_dim = int(q.shape[3])
    group = num_q_heads // num_kv_heads
    if scale is None:
        scale = 1.0 / math.sqrt(head_dim)

    if q_len == 1:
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
        pos_buf = torch.tensor([total_len - 1], dtype=torch.int32, device=q.device)
        return flash_kv_attend_decode_tq3_dyn(
            q, k_q, k_s, k_m, v_q, v_s, v_m, pos_buf=pos_buf, scale=scale, num_splits=num_splits
        )

    block_m = 32
    block_n = 64
    q_rot = had128(q).contiguous()
    out_rot = torch.empty_like(q_rot)
    grid = (num_q_heads, triton.cdiv(q_len, block_m))
    _flash_kv_prefill_tq3[grid](
        q_rot,
        k_q,
        k_s,
        k_m,
        v_q,
        v_s,
        v_m,
        out_rot,
        q_len,
        total_len,
        q_start_pos,
        scale,
        *q_rot.stride(),
        *k_q.stride(),
        *k_s.stride(),
        out_rot.stride(1),
        out_rot.stride(2),
        out_rot.stride(3),
        GROUP=group,
        BLOCK_M=block_m,
        BLOCK_N=block_n,
        num_warps=4,
        num_stages=2,
    )
    return had128(out_rot)
