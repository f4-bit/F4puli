"""Fast vectorized Triton kernels for Glimmer ternary and 4-bit packed matrices.

Replaces packed_ops._mv (decode) and full-matrix packed_ops._expand (prefill) with:
- Multi-row (BLOCK_M=8) ternary GEMV sharing X across rows, L1-cached EXP2_LUT,
  hoisted Ref/Scale, and pure register magic-multiplier base-3 unpacking.
- Row-chunked prefill linear (row_chunk=2048 -> ~27 MB temp peak instead of ~265 MB).
"""

from __future__ import annotations

from functools import lru_cache
from typing import Optional

import torch
import torch.nn.functional as F
import triton
import triton.language as tl


@lru_cache(None)
def _get_exp2_lut(device_str: str) -> torch.Tensor:
    dev = torch.device(device_str)
    return torch.exp2((torch.arange(256, dtype=torch.float32, device=dev) - 128.0) / 24.0).contiguous()


@triton.jit
def _fast_mv_ternary(
    X,
    Q,
    Scale,
    Gain,
    Ref,
    EXP2_LUT,
    Y,
    M,
    K: tl.constexpr,
    BLOCK_M: tl.constexpr,
):
    pid = tl.program_id(0)
    rows = pid * BLOCK_M + tl.arange(0, BLOCK_M)
    rmask = rows < M

    ref = tl.load(Ref + rows, mask=rmask, other=0.0).to(tl.float32)
    j = tl.arange(0, 128)
    g_half = j // 64
    g_shift = ((j // 16) % 4) * 2

    k_s_stride: tl.constexpr = K // 128
    k_g_stride: tl.constexpr = K // 64
    row_k = rows * K
    row_s_base = rows * k_s_stride
    row_g_base = rows * k_g_stride

    acc = tl.zeros((BLOCK_M,), dtype=tl.float32)
    for grp in tl.range(0, k_s_stride):
        col_base = grp * 128
        x_vec = tl.load(X + col_base + j).to(tl.float32)

        code = tl.load(Scale + row_s_base + grp, mask=rmask, other=128).to(tl.int32)
        sc = tl.load(EXP2_LUT + code) * ref

        g_idx = row_g_base[:, None] + grp * 2 + g_half[None, :]
        g_raw = tl.load(Gain + g_idx, mask=rmask[:, None], other=0).to(tl.int32)
        g_val = (g_raw >> g_shift[None, :]) & 3
        a = tl.where(
            g_val == 0,
            0.62,
            tl.where(g_val == 1, 0.86, tl.where(g_val == 2, 1.12, 1.48)),
        )

        base_i = row_k + col_base
        base_byte = base_i // 5
        base_rem = base_i - base_byte * 5
        pos = base_rem[:, None] + j[None, :]
        q_off = (pos * 205) >> 10
        p = pos - q_off * 5

        byte_idx = base_byte[:, None] + q_off
        byte = tl.load(Q + byte_idx, mask=rmask[:, None], other=0).to(tl.int32)

        # Pure register base-3 extraction using exact magic multipliers for byte in [0..242]
        d = tl.where(
            p == 0,
            byte,
            tl.where(
                p == 1,
                (byte * 171) >> 9,
                tl.where(
                    p == 2,
                    (byte * 57) >> 9,
                    tl.where(p == 3, (byte * 19) >> 9, (byte * 810) >> 16),
                ),
            ),
        )
        z = (d - 3 * ((d * 171) >> 9) - 1).to(tl.float32)

        dot = tl.sum(z * a * x_vec[None, :], axis=1)
        acc += dot * sc

    tl.store(Y + rows, acc, mask=rmask)


@triton.jit
def _fast_mv_quad(
    X,
    Q,
    Scale,
    Y,
    M,
    K: tl.constexpr,
    BLOCK_M: tl.constexpr,
):
    pid = tl.program_id(0)
    rows = pid * BLOCK_M + tl.arange(0, BLOCK_M)
    rmask = rows < M

    j = tl.arange(0, 64)
    shift = (j & 1) * 4
    j_byte = j >> 1

    k_q_stride: tl.constexpr = K // 2
    k_s_stride: tl.constexpr = K // 64
    row_q_base = rows * k_q_stride
    row_s_base = rows * k_s_stride

    acc = tl.zeros((BLOCK_M,), dtype=tl.float32)
    for grp in tl.range(0, k_s_stride):
        col_base = grp * 64
        x_vec = tl.load(X + col_base + j).to(tl.float32)
        sc = tl.load(Scale + row_s_base + grp, mask=rmask, other=0.0).to(tl.float32)
        raw = tl.load(
            Q + row_q_base[:, None] + grp * 32 + j_byte[None, :],
            mask=rmask[:, None],
            other=0,
        ).to(tl.int32)
        v = ((raw >> shift[None, :]) & 15).to(tl.float32) - 7.5
        dot = tl.sum(v * x_vec[None, :], axis=1)
        acc += dot * sc

    tl.store(Y + rows, acc, mask=rmask)


@triton.jit
def _fast_expand_ternary_chunk(
    Q,
    Scale,
    Gain,
    Ref,
    EXP2_LUT,
    Out,
    row_start,
    total_elements,
    K: tl.constexpr,
    BLOCK: tl.constexpr,
):
    i_local = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = i_local < total_elements
    i = i_local + row_start * K
    row = i // K

    byte = tl.load(Q + i // 5, mask=mask, other=0).to(tl.int32)
    p = i % 5
    d = tl.where(
        p == 0,
        byte,
        tl.where(
            p == 1,
            (byte * 171) >> 9,
            tl.where(
                p == 2,
                (byte * 57) >> 9,
                tl.where(p == 3, (byte * 19) >> 9, (byte * 810) >> 16),
            ),
        ),
    )
    z = (d - 3 * ((d * 171) >> 9) - 1).to(tl.float32)

    code = tl.load(Scale + i // 128, mask=mask, other=128).to(tl.int32)
    g_raw = tl.load(Gain + i // 64, mask=mask, other=0).to(tl.int32)
    g_val = (g_raw >> (((i // 16) % 4) * 2)) & 3
    a = tl.where(
        g_val == 0,
        0.62,
        tl.where(g_val == 1, 0.86, tl.where(g_val == 2, 1.12, 1.48)),
    )
    sc = tl.load(EXP2_LUT + code, mask=mask, other=0.0) * tl.load(Ref + row, mask=mask, other=0.0).to(tl.float32)
    tl.store(Out + i_local, z * a * sc, mask=mask)


@triton.jit
def _fast_expand_quad_chunk(
    Q,
    Scale,
    Out,
    row_start,
    total_elements,
    K: tl.constexpr,
    BLOCK: tl.constexpr,
):
    i_local = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = i_local < total_elements
    i = i_local + row_start * K
    v = tl.load(Q + i // 2, mask=mask, other=0).to(tl.int32)
    v = (v >> ((i & 1) * 4)) & 15
    w = (v.to(tl.float32) - 7.5) * tl.load(Scale + i // 64, mask=mask, other=0.0).to(tl.float32)
    tl.store(Out + i_local, w, mask=mask)


def fast_rot_d(x: torch.Tensor, d: torch.Tensor, rot_fn=None) -> torch.Tensor:
    """Fused (x.float() * d.float()) + FWHT-512 using NVRTC CUDA kernel when available."""
    if x.is_cuda and x.dtype == torch.bfloat16 and d.dtype in (torch.float16, torch.float32) and x.size(-1) % 512 == 0:
        from f4puli.cuda_kernels import cuda_fused_rot_d_512, cuda_kernels_available

        if cuda_kernels_available():
            return cuda_fused_rot_d_512(x, d)
    if rot_fn is None:
        from codec import rot as rot_fn
    return rot_fn(x.float() * d.float()).to(x.dtype)


def fast_linear(
    x: torch.Tensor,
    q: torch.Tensor,
    s: torch.Tensor,
    g: Optional[torch.Tensor],
    r: Optional[torch.Tensor],
    row_chunk: int = 2048,
    block_m_ternary: int = 8,
    num_warps_ternary: int = 4,
    use_cuda_nvrtc: bool = True,
) -> torch.Tensor:
    """Fast drop-in replacement for packed_ops.linear."""
    m = s.size(0)
    k = x.size(-1)
    is_quad = g is None

    if x.numel() == k:
        if use_cuda_nvrtc and x.is_cuda and x.dtype == torch.bfloat16 and k % 128 == 0:
            from f4puli.cuda_kernels import cuda_kernels_available, cuda_quad_gemv, cuda_ternary_gemv

            if cuda_kernels_available():
                if is_quad:
                    return cuda_quad_gemv(x, q, s)
                return cuda_ternary_gemv(x, q, s, g, r, warps_per_block=8)
        y = x.new_empty((*x.shape[:-1], m))
        xc = x.contiguous()
        if is_quad:
            bm = 4
            grid = (triton.cdiv(m, bm),)
            _fast_mv_quad[grid](xc, q, s, y, m, K=k, BLOCK_M=bm, num_warps=4)
        else:
            exp2_lut = _get_exp2_lut(str(x.device))
            grid = (triton.cdiv(m, block_m_ternary),)
            _fast_mv_ternary[grid](
                xc,
                q,
                s,
                g,
                r,
                exp2_lut,
                y,
                m,
                K=k,
                BLOCK_M=block_m_ternary,
                num_warps=num_warps_ternary,
            )
        return y

    # Prefill path (and B=2..8 speculative verify): chunk rows so temp BF16 weight stays ~27 MB max
    if m <= row_chunk:
        w = x.new_empty((m, k))
        total = m * k
        if is_quad:
            _fast_expand_quad_chunk[(triton.cdiv(total, 512),)](q, s, w, 0, total, K=k, BLOCK=512)
        else:
            exp2_lut = _get_exp2_lut(str(x.device))
            _fast_expand_ternary_chunk[(triton.cdiv(total, 512),)](
                q, s, g, r, exp2_lut, w, 0, total, K=k, BLOCK=512
            )
        return F.linear(x, w)

    out = x.new_empty((*x.shape[:-1], m))
    w_buf = x.new_empty((row_chunk, k))
    exp2_lut = _get_exp2_lut(str(x.device)) if not is_quad else None
    for start in range(0, m, row_chunk):
        end = min(start + row_chunk, m)
        rows = end - start
        total = rows * k
        w_view = w_buf[:rows]
        if is_quad:
            _fast_expand_quad_chunk[(triton.cdiv(total, 512),)](q, s, w_view, start, total, K=k, BLOCK=512)
        else:
            _fast_expand_ternary_chunk[(triton.cdiv(total, 512),)](
                q, s, g, r, exp2_lut, w_view, start, total, K=k, BLOCK=512
            )
        out[..., start:end] = F.linear(x, w_view)
    return out
