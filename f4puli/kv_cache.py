"""Global KV cache with BF16, INT8, and FP8 (e4m3fn) storage and chunked online-softmax attention."""

from __future__ import annotations

import math
from typing import Optional, Tuple

import torch
import torch.nn.functional as F

FP8_E4M3_MAX = 448.0
INT8_MAX = 127.0
INT4_MAX = 7.0
INT4_GROUP_SIZE = 32
TQ3_GROUP_SIZE = 64


def _quantize_kv_tq3(x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Rotate [1, seq, kv_heads, 128] with Hadamard-128 into natural head-major + plane-major layout.

    Returns:
      packed: (1, kv_heads, 3, seq, 16) uint8 where bit b of byte i encodes element (8*i + b)
      scale : (1, kv_heads, seq, 2) bfloat16
      zp    : (1, kv_heads, seq, 2) bfloat16
    """
    from f4puli.flash_kv import had128

    b, seq, h, d = x.shape
    if d != 128:
        raise ValueError(f"tq3 requires head_dim=128, got {d}")
    xr = had128(x.float()).view(b, seq, h, 2, TQ3_GROUP_SIZE)
    xmin = xr.amin(dim=-1, keepdim=True)
    xmax = xr.amax(dim=-1, keepdim=True)
    scale = ((xmax - xmin) / 7.0).clamp_(min=1e-6).to(torch.bfloat16)
    zp = xmin.to(torch.bfloat16)
    q_int = ((xr - zp.float()) / scale.float()).round().clamp(0.0, 7.0).to(torch.uint8)
    u = q_int.view(b, seq, h, 16, 8)
    b0 = torch.zeros((b, seq, h, 16), dtype=torch.uint8, device=x.device)
    b1 = torch.zeros_like(b0)
    b2 = torch.zeros_like(b0)
    for bit in range(8):
        ub = u[..., bit]
        b0 |= (ub & 1) << bit
        b1 |= ((ub >> 1) & 1) << bit
        b2 |= ((ub >> 2) & 1) << bit
    # (b, seq, h, 3, 16) -> (b, h, 3, seq, 16)
    packed = torch.stack((b0, b1, b2), dim=3).permute(0, 2, 3, 1, 4).contiguous()
    return (
        packed,
        scale.squeeze(-1).permute(0, 2, 1, 3).contiguous(),
        zp.squeeze(-1).permute(0, 2, 1, 3).contiguous(),
    )


def _dequantize_kv_tq3(
    q_packed: torch.Tensor,
    scale: torch.Tensor,
    zp: torch.Tensor,
    out_dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    from f4puli.flash_kv import had128

    b, h, _, seq, _ = q_packed.shape
    p = q_packed.permute(0, 3, 1, 2, 4)  # (b, seq, h, 3, 16)
    b0 = p[..., 0, :]
    b1 = p[..., 1, :]
    b2 = p[..., 2, :]
    u = torch.empty((b, seq, h, 16, 8), dtype=torch.float32, device=q_packed.device)
    for bit in range(8):
        u[..., bit] = (((b0 >> bit) & 1) | (((b1 >> bit) & 1) << 1) | (((b2 >> bit) & 1) << 2)).to(torch.float32)
    sc = scale.permute(0, 2, 1, 3).float().unsqueeze(-1)
    z = zp.permute(0, 2, 1, 3).float().unsqueeze(-1)
    xr = u.view(b, seq, h, 2, TQ3_GROUP_SIZE) * sc + z
    return had128(xr.view(b, seq, h, 128)).to(out_dtype)


def _quantize_kv_int4(x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Quantize [1, seq, kv_heads, head_dim] into asymmetric min-max group-32 INT4 (packed even/odd uint8)."""
    b, seq, h, d = x.shape
    num_groups = d // INT4_GROUP_SIZE
    xg = x.float().view(b, seq, h, num_groups, INT4_GROUP_SIZE)
    xmin = xg.amin(dim=-1, keepdim=True)
    xmax = xg.amax(dim=-1, keepdim=True)
    scale = ((xmax - xmin) / 15.0).clamp_(min=1e-6).to(torch.bfloat16)
    zp = xmin.to(torch.bfloat16)
    q_int = ((xg - zp.float()) / scale.float()).round().clamp(0.0, 15.0)
    q_u8 = q_int.to(torch.uint8).view(b, seq, h, d)
    even = q_u8[..., 0::2]
    odd = q_u8[..., 1::2]
    packed = even | (odd << 4)
    return packed.contiguous(), scale.squeeze(-1).contiguous(), zp.squeeze(-1).contiguous()


def _dequantize_kv_int4(
    q_packed: torch.Tensor,
    scale: torch.Tensor,
    zp: torch.Tensor,
    out_dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    b, seq, h, half_d = q_packed.shape
    d = half_d * 2
    num_groups = d // INT4_GROUP_SIZE
    lo = (q_packed & 0x0F).to(torch.float32)
    hi = ((q_packed >> 4) & 0x0F).to(torch.float32)
    unpacked = torch.empty((b, seq, h, d), dtype=torch.float32, device=q_packed.device)
    unpacked[..., 0::2] = lo
    unpacked[..., 1::2] = hi
    out = unpacked.view(b, seq, h, num_groups, INT4_GROUP_SIZE) * scale.float().unsqueeze(-1) + zp.float().unsqueeze(-1)
    return out.view(b, seq, h, d).to(out_dtype)


def _quantize_kv(x: torch.Tensor, dtype_mode: str) -> Tuple[torch.Tensor, torch.Tensor]:
    """Quantize [1, seq, kv_heads, head_dim] along head_dim with per-(token, head) scale."""
    xf = x.float()
    absmax = xf.abs().amax(dim=-1, keepdim=True).clamp_(min=1e-6)
    if dtype_mode == "int8":
        scale = (absmax / INT8_MAX).to(torch.bfloat16)
        q = (xf / scale.float()).round().clamp(-INT8_MAX, INT8_MAX).to(torch.int8)
        return q, scale
    if dtype_mode == "fp8":
        scale = (absmax / FP8_E4M3_MAX).to(torch.bfloat16)
        q = (xf / scale.float()).clamp(-FP8_E4M3_MAX, FP8_E4M3_MAX).to(torch.float8_e4m3fn)
        return q, scale
    raise ValueError(f"Unsupported quantized dtype_mode: {dtype_mode}")


def _dequantize_kv(q: torch.Tensor, scale: torch.Tensor, out_dtype: torch.dtype = torch.float32) -> torch.Tensor:
    return (q.float() * scale.float()).to(out_dtype)


class GlobalKVCache:
    """Preallocated KV storage for a single full_attention (NoPE) layer.

    Shapes:
      bf16: k, v -> (1, limit, num_kv_heads, head_dim) bfloat16
      int8: k_q, v_q -> (1, limit, num_kv_heads, head_dim) int8; k_s, v_s -> (1, limit, num_kv_heads, 1) bfloat16
      fp8 : k_q, v_q -> (1, limit, num_kv_heads, head_dim) float8_e4m3fn; k_s, v_s -> (1, limit, num_kv_heads, 1) bfloat16
      int4: k_q, v_q -> (1, limit, num_kv_heads, head_dim//2) uint8; k_s, v_s -> (1, limit, num_kv_heads, head_dim//32) bfloat16
    """

    def __init__(
        self,
        limit: int,
        num_kv_heads: int = 2,
        head_dim: int = 128,
        dtype_mode: str = "fp8",
        device: str = "cuda",
        chunk_size: int = 4096,
        use_triton: bool = True,
    ):
        if limit < 1:
            raise ValueError(f"limit must be >= 1, got {limit}")
        if dtype_mode not in ("bf16", "int8", "fp8", "int4", "tq3"):
            raise ValueError(f"Unsupported dtype_mode: {dtype_mode}")
        if chunk_size < 1:
            raise ValueError(f"chunk_size must be >= 1, got {chunk_size}")
        if dtype_mode == "int4" and head_dim % INT4_GROUP_SIZE != 0:
            raise ValueError(f"int4 KV cache requires head_dim divisible by {INT4_GROUP_SIZE}, got {head_dim}")
        if dtype_mode == "tq3" and head_dim != 128:
            raise ValueError(f"tq3 KV cache requires head_dim == 128, got {head_dim}")

        self.limit = int(limit)
        self.num_kv_heads = int(num_kv_heads)
        self.head_dim = int(head_dim)
        self.dtype_mode = dtype_mode
        self.device = device
        self.chunk_size = int(chunk_size)
        self.use_triton = bool(use_triton)

        shape = (1, self.limit, self.num_kv_heads, self.head_dim)
        scale_shape = (1, self.limit, self.num_kv_heads, 1)

        if dtype_mode == "bf16":
            self.k = torch.empty(shape, dtype=torch.bfloat16, device=device)
            self.v = torch.empty(shape, dtype=torch.bfloat16, device=device)
            self.k_scale: Optional[torch.Tensor] = None
            self.v_scale: Optional[torch.Tensor] = None
            self.k_min: Optional[torch.Tensor] = None
            self.v_min: Optional[torch.Tensor] = None
        elif dtype_mode == "tq3":
            self.k = torch.empty((1, self.num_kv_heads, 3, self.limit, 16), dtype=torch.uint8, device=device)
            self.v = torch.empty((1, self.num_kv_heads, 3, self.limit, 16), dtype=torch.uint8, device=device)
            g_shape = (1, self.num_kv_heads, self.limit, 2)
            self.k_scale = torch.empty(g_shape, dtype=torch.bfloat16, device=device)
            self.v_scale = torch.empty(g_shape, dtype=torch.bfloat16, device=device)
            self.k_min = torch.empty(g_shape, dtype=torch.bfloat16, device=device)
            self.v_min = torch.empty(g_shape, dtype=torch.bfloat16, device=device)
        elif dtype_mode == "int4":
            self.k = torch.empty((1, self.limit, self.num_kv_heads, self.head_dim // 2), dtype=torch.uint8, device=device)
            self.v = torch.empty((1, self.limit, self.num_kv_heads, self.head_dim // 2), dtype=torch.uint8, device=device)
            g_shape = (1, self.limit, self.num_kv_heads, self.head_dim // INT4_GROUP_SIZE)
            self.k_scale = torch.empty(g_shape, dtype=torch.bfloat16, device=device)
            self.v_scale = torch.empty(g_shape, dtype=torch.bfloat16, device=device)
            self.k_min = torch.empty(g_shape, dtype=torch.bfloat16, device=device)
            self.v_min = torch.empty(g_shape, dtype=torch.bfloat16, device=device)
        elif dtype_mode == "int8":
            self.k = torch.empty(shape, dtype=torch.int8, device=device)
            self.v = torch.empty(shape, dtype=torch.int8, device=device)
            self.k_scale = torch.empty(scale_shape, dtype=torch.bfloat16, device=device)
            self.v_scale = torch.empty(scale_shape, dtype=torch.bfloat16, device=device)
            self.k_min = None
            self.v_min = None
        else:
            self.k = torch.empty(shape, dtype=torch.float8_e4m3fn, device=device)
            self.v = torch.empty(shape, dtype=torch.float8_e4m3fn, device=device)
            self.k_scale = torch.empty(scale_shape, dtype=torch.bfloat16, device=device)
            self.v_scale = torch.empty(scale_shape, dtype=torch.bfloat16, device=device)
            self.k_min = None
            self.v_min = None

    def update(self, pos: int, k: torch.Tensor, v: torch.Tensor) -> None:
        size = k.shape[1]
        if pos < 0 or pos + size > self.limit:
            raise ValueError(f"KV write [{pos}:{pos+size}] exceeds limit {self.limit}")
        if self.dtype_mode == "bf16":
            self.k[:, pos : pos + size].copy_(k)
            self.v[:, pos : pos + size].copy_(v)
        elif self.dtype_mode == "tq3":
            kq, ks, km = _quantize_kv_tq3(k)
            vq, vs, vm = _quantize_kv_tq3(v)
            self.k[:, :, :, pos : pos + size, :].copy_(kq)
            self.k_scale[:, :, pos : pos + size, :].copy_(ks)
            self.k_min[:, :, pos : pos + size, :].copy_(km)
            self.v[:, :, :, pos : pos + size, :].copy_(vq)
            self.v_scale[:, :, pos : pos + size, :].copy_(vs)
            self.v_min[:, :, pos : pos + size, :].copy_(vm)
        elif self.dtype_mode == "int4":
            kq, ks, km = _quantize_kv_int4(k)
            vq, vs, vm = _quantize_kv_int4(v)
            self.k[:, pos : pos + size].copy_(kq)
            self.k_scale[:, pos : pos + size].copy_(ks)
            self.k_min[:, pos : pos + size].copy_(km)
            self.v[:, pos : pos + size].copy_(vq)
            self.v_scale[:, pos : pos + size].copy_(vs)
            self.v_min[:, pos : pos + size].copy_(vm)
        else:
            kq, ks = _quantize_kv(k, self.dtype_mode)
            vq, vs = _quantize_kv(v, self.dtype_mode)
            self.k[:, pos : pos + size].copy_(kq)
            self.k_scale[:, pos : pos + size].copy_(ks)
            self.v[:, pos : pos + size].copy_(vq)
            self.v_scale[:, pos : pos + size].copy_(vs)

    def fill_synthetic(self, length: int, seed: int = 0) -> None:
        """Populate [0:length] with bounded synthetic data for memory/latency stress benchmarks."""
        if length <= 0 or length > self.limit:
            raise ValueError(f"length must be in [1, {self.limit}], got {length}")
        gen = torch.Generator(device=self.device).manual_seed(seed)
        step = min(self.chunk_size, length)
        for start in range(0, length, step):
            end = min(start + step, length)
            n = end - start
            k_syn = torch.randn((1, n, self.num_kv_heads, self.head_dim), device=self.device, dtype=torch.bfloat16, generator=gen) * 0.1
            v_syn = torch.randn((1, n, self.num_kv_heads, self.head_dim), device=self.device, dtype=torch.bfloat16, generator=gen) * 0.1
            self.update(start, k_syn, v_syn)

    def attend(
        self,
        q: torch.Tensor,
        total_len: int,
        q_start_pos: int,
        scale: Optional[float] = None,
        flash_fn=None,
    ) -> torch.Tensor:
        """Compute causal GQA attention over cache[:total_len].

        Args:
            q: [1, q_len, num_q_heads, head_dim]
            total_len: active prefix length in cache (q_start_pos + q_len <= total_len)
            q_start_pos: absolute position of q[:, 0]
            scale: attention softmax scale (defaults to 1/sqrt(head_dim))
            flash_fn: optional Flash.apply callable for bf16 path
        """
        q_len = q.shape[1]
        num_q_heads = q.shape[2]
        if scale is None:
            scale = 1.0 / math.sqrt(self.head_dim)
        if total_len < q_start_pos + q_len or total_len > self.limit:
            raise ValueError(f"Invalid attention span: q_start={q_start_pos}, q_len={q_len}, total={total_len}, limit={self.limit}")

        if self.dtype_mode == "bf16":
            k_slice = self.k[:, :total_len]
            v_slice = self.v[:, :total_len]
            if q_start_pos == 0 and total_len == q_len:
                return F.scaled_dot_product_attention(
                    q.transpose(1, 2),
                    k_slice.transpose(1, 2),
                    v_slice.transpose(1, 2),
                    is_causal=q_len > 1,
                    enable_gqa=True,
                    scale=scale,
                ).transpose(1, 2)
            if flash_fn is not None:
                return flash_fn(q, k_slice, v_slice, -1)
            # Generic fallback when flash_fn is not provided (e.g. unit tests)
            return F.scaled_dot_product_attention(
                q.transpose(1, 2),
                k_slice.transpose(1, 2),
                v_slice.transpose(1, 2),
                is_causal=False,
                attn_mask=(
                    torch.arange(total_len, device=q.device)[None, :]
                    <= (q_start_pos + torch.arange(q_len, device=q.device)[:, None])
                ),
                enable_gqa=True,
                scale=scale,
            ).transpose(1, 2)

        # Quantized path (tq3 / int4 / int8 / fp8): prefer fused Triton FlashDecoding/FlashAttention
        if self.use_triton and q.is_cuda:
            if self.dtype_mode == "tq3":
                from f4puli.flash_kv import flash_kv_attend_tq3

                return flash_kv_attend_tq3(
                    q,
                    self.k,
                    self.k_scale,
                    self.k_min,
                    self.v,
                    self.v_scale,
                    self.v_min,
                    total_len=total_len,
                    q_start_pos=q_start_pos,
                    scale=scale,
                )
            if self.dtype_mode == "int4":
                from f4puli.flash_kv import flash_kv_attend_int4

                return flash_kv_attend_int4(
                    q,
                    self.k,
                    self.k_scale,
                    self.k_min,
                    self.v,
                    self.v_scale,
                    self.v_min,
                    total_len=total_len,
                    q_start_pos=q_start_pos,
                    scale=scale,
                )
            from f4puli.flash_kv import flash_kv_attend

            return flash_kv_attend(
                q,
                self.k,
                self.k_scale,
                self.v,
                self.v_scale,
                total_len=total_len,
                q_start_pos=q_start_pos,
                scale=scale,
            )

        # PyTorch fallback: chunked online softmax without materializing full BF16 KV
        group = num_q_heads // self.num_kv_heads
        # q_g: (1, num_kv_heads, group, q_len, head_dim) in FP32
        q_g = q.transpose(1, 2).reshape(1, self.num_kv_heads, group, q_len, self.head_dim).float()
        q_pos = q_start_pos + torch.arange(q_len, device=q.device)

        m = torch.full((1, self.num_kv_heads, group, q_len, 1), -float("inf"), dtype=torch.float32, device=q.device)
        l = torch.zeros((1, self.num_kv_heads, group, q_len, 1), dtype=torch.float32, device=q.device)
        acc = torch.zeros((1, self.num_kv_heads, group, q_len, self.head_dim), dtype=torch.float32, device=q.device)

        for c_start in range(0, total_len, self.chunk_size):
            c_end = min(c_start + self.chunk_size, total_len)
            # Skip chunks strictly in the future of the last query token
            if c_start > q_start_pos + q_len - 1:
                break

            if self.dtype_mode == "tq3":
                k_chunk = _dequantize_kv_tq3(
                    self.k[:, :, :, c_start:c_end, :], self.k_scale[:, :, c_start:c_end, :], self.k_min[:, :, c_start:c_end, :], torch.float32
                )
                v_chunk = _dequantize_kv_tq3(
                    self.v[:, :, :, c_start:c_end, :], self.v_scale[:, :, c_start:c_end, :], self.v_min[:, :, c_start:c_end, :], torch.float32
                )
            elif self.dtype_mode == "int4":
                k_chunk = _dequantize_kv_int4(
                    self.k[:, c_start:c_end], self.k_scale[:, c_start:c_end], self.k_min[:, c_start:c_end], torch.float32
                )
                v_chunk = _dequantize_kv_int4(
                    self.v[:, c_start:c_end], self.v_scale[:, c_start:c_end], self.v_min[:, c_start:c_end], torch.float32
                )
            else:
                k_chunk = _dequantize_kv(self.k[:, c_start:c_end], self.k_scale[:, c_start:c_end], torch.float32)
                v_chunk = _dequantize_kv(self.v[:, c_start:c_end], self.v_scale[:, c_start:c_end], torch.float32)
            # (1, num_kv_heads, 1, c_len, head_dim)
            k_g = k_chunk.transpose(1, 2).unsqueeze(2)
            v_g = v_chunk.transpose(1, 2).unsqueeze(2)

            scores = torch.matmul(q_g, k_g.transpose(-1, -2)) * scale

            # Apply causal mask only on the diagonal chunk(s) overlapping q_pos
            if c_end - 1 > q_start_pos:
                k_pos = torch.arange(c_start, c_end, device=q.device)
                mask = k_pos[None, :] <= q_pos[:, None]
                scores = scores.masked_fill(~mask.view(1, 1, 1, q_len, c_end - c_start), -float("inf"))

            chunk_max = scores.amax(dim=-1, keepdim=True)
            new_m = torch.maximum(m, chunk_max)
            alpha = torch.exp(m - new_m)
            # Avoid NaN when a row is completely masked in an earlier/current step
            alpha = torch.where(torch.isfinite(m), alpha, torch.zeros_like(alpha))
            p = torch.exp(scores - new_m)
            p = torch.where(torch.isfinite(scores), p, torch.zeros_like(p))

            l = l * alpha + p.sum(dim=-1, keepdim=True)
            acc = acc * alpha + torch.matmul(p, v_g)
            m = new_m

        out = (acc / l.clamp_min(1e-20)).to(q.dtype)
        return out.reshape(1, num_q_heads, q_len, self.head_dim).transpose(1, 2).contiguous()

    def update_decode_dyn(self, pos_buf: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> None:
        """CUDA-Graph-safe single-token quantized write using 1-element GPU int32 pos_buf."""
        if self.dtype_mode == "tq3":
            from f4puli.flash_kv import flash_kv_write_decode_tq3_dyn

            flash_kv_write_decode_tq3_dyn(
                pos_buf, k, v, self.k, self.k_scale, self.k_min, self.v, self.v_scale, self.v_min
            )
            return
        if self.dtype_mode == "int4":
            from f4puli.flash_kv import flash_kv_write_decode_int4_dyn

            flash_kv_write_decode_int4_dyn(
                pos_buf, k, v, self.k, self.k_scale, self.k_min, self.v, self.v_scale, self.v_min
            )
            return
        if self.dtype_mode not in ("fp8", "int8"):
            raise ValueError("update_decode_dyn requires fp8, int8, int4, or tq3 kv cache")
        from f4puli.flash_kv import flash_kv_write_decode_dyn

        flash_kv_write_decode_dyn(pos_buf, k, v, self.k, self.k_scale, self.v, self.v_scale)

    def attend_decode_dyn(
        self,
        q: torch.Tensor,
        pos_buf: torch.Tensor,
        scale: float,
        num_splits: int = 16,
        out_m: Optional[torch.Tensor] = None,
        out_l: Optional[torch.Tensor] = None,
        out_acc: Optional[torch.Tensor] = None,
        out: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """CUDA-Graph-safe single-token FlashDecoding using 1-element GPU int32 pos_buf."""
        if self.dtype_mode == "tq3":
            from f4puli.flash_kv import flash_kv_attend_decode_tq3_dyn

            return flash_kv_attend_decode_tq3_dyn(
                q,
                self.k,
                self.k_scale,
                self.k_min,
                self.v,
                self.v_scale,
                self.v_min,
                pos_buf=pos_buf,
                scale=scale,
                num_splits=num_splits,
                out_m=out_m,
                out_l=out_l,
                out_acc=out_acc,
                out=out,
            )
        if self.dtype_mode == "int4":
            from f4puli.flash_kv import flash_kv_attend_decode_int4_dyn

            return flash_kv_attend_decode_int4_dyn(
                q,
                self.k,
                self.k_scale,
                self.k_min,
                self.v,
                self.v_scale,
                self.v_min,
                pos_buf=pos_buf,
                scale=scale,
                num_splits=num_splits,
                out_m=out_m,
                out_l=out_l,
                out_acc=out_acc,
                out=out,
            )
        if self.dtype_mode not in ("fp8", "int8"):
            raise ValueError("attend_decode_dyn requires fp8, int8, int4, or tq3 kv cache")
        from f4puli.flash_kv import flash_kv_attend_decode_dyn

        return flash_kv_attend_decode_dyn(
            q,
            self.k,
            self.k_scale,
            self.v,
            self.v_scale,
            pos_buf=pos_buf,
            scale=scale,
            num_splits=num_splits,
            out_m=out_m,
            out_l=out_l,
            out_acc=out_acc,
            out=out,
        )

    def update_batch_dyn(self, pos_buf: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> None:
        """CUDA-Graph-safe B-token quantized write starting at GPU pos_buf[0]."""
        if self.dtype_mode == "tq3":
            from f4puli.flash_kv import flash_kv_write_batch_tq3_dyn

            flash_kv_write_batch_tq3_dyn(
                pos_buf, k, v, self.k, self.k_scale, self.k_min, self.v, self.v_scale, self.v_min
            )
            return
        if self.dtype_mode not in ("fp8", "int8"):
            raise ValueError("update_batch_dyn requires fp8, int8, or tq3 kv cache")
        from f4puli.flash_kv import flash_kv_write_batch_dyn

        flash_kv_write_batch_dyn(pos_buf, k, v, self.k, self.k_scale, self.v, self.v_scale)

    def attend_batch_dyn(
        self,
        q: torch.Tensor,
        pos_buf: torch.Tensor,
        scale: float,
        num_splits: int = 16,
        out_m: Optional[torch.Tensor] = None,
        out_l: Optional[torch.Tensor] = None,
        out_acc: Optional[torch.Tensor] = None,
        out: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """CUDA-Graph-safe B-token FlashDecoding starting at GPU pos_buf[0]."""
        if self.dtype_mode == "tq3":
            from f4puli.flash_kv import flash_kv_attend_batch_tq3_dyn

            return flash_kv_attend_batch_tq3_dyn(
                q,
                self.k,
                self.k_scale,
                self.k_min,
                self.v,
                self.v_scale,
                self.v_min,
                pos_buf=pos_buf,
                scale=scale,
                num_splits=num_splits,
                out_m=out_m,
                out_l=out_l,
                out_acc=out_acc,
                out=out,
            )
        if self.dtype_mode not in ("fp8", "int8"):
            raise ValueError("attend_batch_dyn requires fp8, int8, or tq3 kv cache")
        from f4puli.flash_kv import flash_kv_attend_batch_dyn

        return flash_kv_attend_batch_dyn(
            q,
            self.k,
            self.k_scale,
            self.v,
            self.v_scale,
            pos_buf=pos_buf,
            scale=scale,
            num_splits=num_splits,
            out_m=out_m,
            out_l=out_l,
            out_acc=out_acc,
            out=out,
        )
