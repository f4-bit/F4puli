"""Static ring-buffer KV cache for local sliding-window layers (100% CUDA-Graph capturable).

Replaces per-token torch.cat + .clone() (~78 MiB copied per token) with:
- Preallocated (1, window, num_kv_heads, head_dim) BF16 buffers.
- In-place Triton ring write reading pos from a 1-element GPU tensor (PosPtr).
- Fused Triton GQA 16:1 attention reading valid_len = min(pos + 1, window) directly on GPU.
  Since RoPE is already applied to stored keys, attention is invariant to cyclic ring order.
"""

from __future__ import annotations

import math
from typing import Optional

import torch
import triton
import triton.language as tl


@triton.jit
def _local_ring_write_dyn(
    K_in,
    V_in,
    K_buf,
    V_buf,
    PosPtr,
    WINDOW: tl.constexpr,
    NUM_KV_HEADS: tl.constexpr,
    HEAD_DIM: tl.constexpr,
):
    pos = tl.load(PosPtr)
    slot = pos % WINDOW
    kv_h = tl.program_id(0)
    offs_d = tl.arange(0, HEAD_DIM)
    in_off = kv_h * HEAD_DIM + offs_d
    out_off = slot * (NUM_KV_HEADS * HEAD_DIM) + kv_h * HEAD_DIM + offs_d
    tl.store(K_buf + out_off, tl.load(K_in + in_off))
    tl.store(V_buf + out_off, tl.load(V_in + in_off))


@triton.jit
def _local_ring_attend_dyn(
    Q,
    K_buf,
    V_buf,
    Out,
    PosPtr,
    scale,
    WINDOW: tl.constexpr,
    GROUP: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    BLOCK_N: tl.constexpr,
    NUM_KV_HEADS: tl.constexpr,
):
    kv_h = tl.program_id(0)
    pos = tl.load(PosPtr)
    valid_len = tl.minimum(pos + 1, WINDOW)

    offs_g = tl.arange(0, GROUP)
    offs_d = tl.arange(0, HEAD_DIM)
    offs_n = tl.arange(0, BLOCK_N)

    q_ptrs = Q + (kv_h * GROUP + offs_g[:, None]) * HEAD_DIM + offs_d[None, :]
    q = tl.load(q_ptrs).to(tl.bfloat16)

    m = tl.full((GROUP,), -float("inf"), dtype=tl.float32)
    l = tl.zeros((GROUP,), dtype=tl.float32)
    acc = tl.zeros((GROUP, HEAD_DIM), dtype=tl.float32)

    kv_stride_l: tl.constexpr = NUM_KV_HEADS * HEAD_DIM

    for start_n in range(0, valid_len, BLOCK_N):
        n_idx = start_n + offs_n
        n_mask = n_idx < valid_len

        kv_ptrs = n_idx[:, None] * kv_stride_l + kv_h * HEAD_DIM + offs_d[None, :]
        k = tl.load(K_buf + kv_ptrs, mask=n_mask[:, None], other=0.0).to(tl.bfloat16)
        scores = tl.dot(q, tl.trans(k)).to(tl.float32) * scale
        scores = tl.where(n_mask[None, :], scores, -float("inf"))

        m_chunk = tl.max(scores, axis=1)
        m_new = tl.maximum(m, m_chunk)
        alpha = tl.where(m > -float("inf"), tl.exp(m - m_new), 0.0)
        p = tl.where(n_mask[None, :], tl.exp(scores - m_new[:, None]), 0.0)

        v = tl.load(V_buf + kv_ptrs, mask=n_mask[:, None], other=0.0).to(tl.bfloat16)
        l = l * alpha + tl.sum(p, axis=1)
        acc = acc * alpha[:, None] + tl.dot(p.to(tl.bfloat16), v).to(tl.float32)
        m = m_new

    out = (acc / tl.maximum(l[:, None], 1e-20)).to(tl.bfloat16)
    o_ptrs = Out + (kv_h * GROUP + offs_g[:, None]) * HEAD_DIM + offs_d[None, :]
    tl.store(o_ptrs, out)


class LocalRingKVCache:
    """Static BF16 ring buffer for a single sliding_attention layer (2048 window)."""

    def __init__(
        self,
        window: int = 2048,
        num_kv_heads: int = 2,
        head_dim: int = 128,
        device: str = "cuda",
        extra_slots: int = 0,
    ):
        self.window = int(window)
        self.ring_cap = self.window + int(extra_slots)
        self.num_kv_heads = int(num_kv_heads)
        self.head_dim = int(head_dim)
        self.device = device
        self.k_buf = torch.empty((1, self.ring_cap, self.num_kv_heads, self.head_dim), dtype=torch.bfloat16, device=device)
        self.v_buf = torch.empty((1, self.ring_cap, self.num_kv_heads, self.head_dim), dtype=torch.bfloat16, device=device)

    def sync_from_linear(self, k_past: torch.Tensor, v_past: torch.Tensor, next_pos: int) -> None:
        """Populate ring buffer from linear sliding_window cache tuple containing tokens ending at next_pos-1."""
        length = int(k_past.shape[1])
        if length == 0:
            return
        if length > self.window:
            k_past = k_past[:, -self.window :]
            v_past = v_past[:, -self.window :]
            length = self.window
        start_abs = next_pos - length
        slots = (torch.arange(start_abs, next_pos, device=self.device) % self.ring_cap).long()
        # Use direct item assignment (advanced indexing returns a copy, so .copy_() would be discarded!)
        self.k_buf[:, slots] = k_past.contiguous()
        self.v_buf[:, slots] = v_past.contiguous()

    def write_decode_dyn(self, pos_buf: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> None:
        """In-place ring write using 1-element GPU int32 tensor pos_buf (CUDA-Graph safe)."""
        _local_ring_write_dyn[(self.num_kv_heads,)](
            k,
            v,
            self.k_buf,
            self.v_buf,
            pos_buf,
            WINDOW=self.ring_cap,
            NUM_KV_HEADS=self.num_kv_heads,
            HEAD_DIM=self.head_dim,
            num_warps=4,
        )

    def attend_decode_dyn(
        self,
        q: torch.Tensor,
        pos_buf: torch.Tensor,
        scale: Optional[float] = None,
        out: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Causal GQA attention over ring buffer using GPU pos_buf (CUDA-Graph safe)."""
        num_q_heads = int(q.shape[2])
        group = num_q_heads // self.num_kv_heads
        if scale is None:
            scale = 1.0 / math.sqrt(self.head_dim)
        if out is None:
            out = torch.empty_like(q)
        if self.ring_cap == self.window:
            _local_ring_attend_dyn[(self.num_kv_heads,)](
                q,
                self.k_buf,
                self.v_buf,
                out,
                pos_buf,
                scale,
                WINDOW=self.window,
                GROUP=group,
                HEAD_DIM=self.head_dim,
                BLOCK_N=64,
                NUM_KV_HEADS=self.num_kv_heads,
                num_warps=4,
                num_stages=2,
            )
        else:
            _local_ring_attend_batch_dyn[(self.num_kv_heads, 1)](
                q,
                self.k_buf,
                self.v_buf,
                out,
                pos_buf,
                scale,
                B_SZ=1,
                WINDOW=self.window,
                RING_CAP=self.ring_cap,
                GROUP=group,
                HEAD_DIM=self.head_dim,
                BLOCK_N=64,
                NUM_KV_HEADS=self.num_kv_heads,
                num_warps=4,
                num_stages=2,
            )
        return out

    def write_batch_dyn(self, pos_buf: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> None:
        """In-place ring write for B tokens [1, B, num_kv_heads, head_dim] starting at GPU pos_buf[0]."""
        b_sz = int(k.shape[1])
        _local_ring_write_batch_dyn[(self.num_kv_heads, b_sz)](
            k,
            v,
            self.k_buf,
            self.v_buf,
            pos_buf,
            WINDOW=self.ring_cap,
            NUM_KV_HEADS=self.num_kv_heads,
            HEAD_DIM=self.head_dim,
            num_warps=4,
        )

    def attend_batch_dyn(
        self,
        q: torch.Tensor,
        pos_buf: torch.Tensor,
        scale: Optional[float] = None,
        out: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Causal GQA attention for B queries [1, B, num_q_heads, head_dim] over ring buffer (CUDA-Graph safe)."""
        b_sz = int(q.shape[1])
        num_q_heads = int(q.shape[2])
        group = num_q_heads // self.num_kv_heads
        if scale is None:
            scale = 1.0 / math.sqrt(self.head_dim)
        if out is None:
            out = torch.empty_like(q)
        _local_ring_attend_batch_dyn[(self.num_kv_heads, b_sz)](
            q,
            self.k_buf,
            self.v_buf,
            out,
            pos_buf,
            scale,
            B_SZ=b_sz,
            WINDOW=self.window,
            RING_CAP=self.ring_cap,
            GROUP=group,
            HEAD_DIM=self.head_dim,
            BLOCK_N=64,
            NUM_KV_HEADS=self.num_kv_heads,
            num_warps=4,
            num_stages=2,
        )
        return out


@triton.jit
def _local_ring_write_batch_dyn(
    K_in,
    V_in,
    K_buf,
    V_buf,
    PosPtr,
    WINDOW: tl.constexpr,
    NUM_KV_HEADS: tl.constexpr,
    HEAD_DIM: tl.constexpr,
):
    kv_h = tl.program_id(0)
    t = tl.program_id(1)
    pos = tl.load(PosPtr) + t
    slot = pos % WINDOW
    offs_d = tl.arange(0, HEAD_DIM)
    in_off = (t * NUM_KV_HEADS + kv_h) * HEAD_DIM + offs_d
    out_off = (slot * NUM_KV_HEADS + kv_h) * HEAD_DIM + offs_d
    tl.store(K_buf + out_off, tl.load(K_in + in_off))
    tl.store(V_buf + out_off, tl.load(V_in + in_off))


@triton.jit
def _local_ring_attend_batch_dyn(
    Q,
    K_buf,
    V_buf,
    Out,
    PosPtr,
    scale,
    B_SZ: tl.constexpr,
    WINDOW: tl.constexpr,
    RING_CAP: tl.constexpr,
    GROUP: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    BLOCK_N: tl.constexpr,
    NUM_KV_HEADS: tl.constexpr,
):
    kv_h = tl.program_id(0)
    t = tl.program_id(1)
    pos = tl.load(PosPtr)
    pos_cur = pos + t
    valid_len = tl.minimum(pos + B_SZ, RING_CAP)
    cur_slot = pos_cur % RING_CAP

    offs_g = tl.arange(0, GROUP)
    offs_d = tl.arange(0, HEAD_DIM)
    offs_n = tl.arange(0, BLOCK_N)

    q_stride_l: tl.constexpr = NUM_KV_HEADS * GROUP * HEAD_DIM
    q_ptrs = Q + t * q_stride_l + (kv_h * GROUP + offs_g[:, None]) * HEAD_DIM + offs_d[None, :]
    q = tl.load(q_ptrs).to(tl.bfloat16)

    m = tl.full((GROUP,), -float("inf"), dtype=tl.float32)
    l = tl.zeros((GROUP,), dtype=tl.float32)
    acc = tl.zeros((GROUP, HEAD_DIM), dtype=tl.float32)

    kv_stride_l: tl.constexpr = NUM_KV_HEADS * HEAD_DIM

    for start_n in range(0, valid_len, BLOCK_N):
        n_idx = start_n + offs_n
        # Distance backward from cur_slot in ring buffer of capacity RING_CAP (>= WINDOW + B_SZ)
        dist = (cur_slot - n_idx + RING_CAP) % RING_CAP
        n_mask = (n_idx < valid_len) & (dist < WINDOW)

        kv_ptrs = n_idx[:, None] * kv_stride_l + kv_h * HEAD_DIM + offs_d[None, :]
        k = tl.load(K_buf + kv_ptrs, mask=n_mask[:, None], other=0.0).to(tl.bfloat16)
        scores = tl.dot(q, tl.trans(k)).to(tl.float32) * scale
        scores = tl.where(n_mask[None, :], scores, -float("inf"))

        m_chunk = tl.max(scores, axis=1)
        m_new = tl.maximum(m, m_chunk)
        alpha = tl.where(m > -float("inf"), tl.exp(m - m_new), 0.0)
        p = tl.where(n_mask[None, :], tl.exp(scores - m_new[:, None]), 0.0)

        v = tl.load(V_buf + kv_ptrs, mask=n_mask[:, None], other=0.0).to(tl.bfloat16)
        l = l * alpha + tl.sum(p, axis=1)
        acc = acc * alpha[:, None] + tl.dot(p.to(tl.bfloat16), v).to(tl.float32)
        m = m_new

    out = (acc / tl.maximum(l[:, None], 1e-20)).to(tl.bfloat16)
    o_ptrs = Out + t * q_stride_l + (kv_h * GROUP + offs_g[:, None]) * HEAD_DIM + offs_d[None, :]
    tl.store(o_ptrs, out)
