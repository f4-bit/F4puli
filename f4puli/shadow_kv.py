"""ShadowKV + Quest paged global KV cache: full FP8 KV in host RAM, min-max landmarks in VRAM.

Keeps all 52 layers and lm_head resident in 8 GB VRAM while scaling global full_attention
context to 256K-512K+ tokens by fetching only Top-K query-critical pages over PCIe.
"""

from __future__ import annotations

import math
from typing import Optional

import torch

from f4puli.flash_kv import flash_kv_attend
from f4puli.kv_cache import _quantize_kv

PAGE_SIZE = 64


class ShadowStagingPool:
    """Shared CPU-pinned + GPU staging buffers reused sequentially across all 13 global layers."""

    def __init__(
        self,
        max_sel_pages: int,
        num_kv_heads: int = 2,
        head_dim: int = 128,
        device: str = "cuda",
        pin_memory: bool = True,
    ):
        self.max_sel_pages = int(max_sel_pages)
        self.num_kv_heads = int(num_kv_heads)
        self.head_dim = int(head_dim)
        self.device = device
        use_pin = bool(pin_memory and device.startswith("cuda") and torch.cuda.is_available())

        cpu_kv_shape = (self.max_sel_pages, PAGE_SIZE, self.num_kv_heads, self.head_dim)
        cpu_s_shape = (self.max_sel_pages, PAGE_SIZE, self.num_kv_heads, 1)
        self.k_cpu_stage = torch.empty(cpu_kv_shape, dtype=torch.uint8, pin_memory=use_pin)
        self.v_cpu_stage = torch.empty(cpu_kv_shape, dtype=torch.uint8, pin_memory=use_pin)
        self.ks_cpu_stage = torch.empty(cpu_s_shape, dtype=torch.bfloat16, pin_memory=use_pin)
        self.vs_cpu_stage = torch.empty(cpu_s_shape, dtype=torch.bfloat16, pin_memory=use_pin)

        # +1 extra page slot for the active partial page held in GPU memory
        gpu_pages = self.max_sel_pages + 1
        gpu_kv_shape = (gpu_pages, PAGE_SIZE, self.num_kv_heads, self.head_dim)
        gpu_s_shape = (gpu_pages, PAGE_SIZE, self.num_kv_heads, 1)
        self.k_gpu_stage = torch.empty(gpu_kv_shape, dtype=torch.uint8, device=device)
        self.v_gpu_stage = torch.empty(gpu_kv_shape, dtype=torch.uint8, device=device)
        self.ks_gpu_stage = torch.empty(gpu_s_shape, dtype=torch.bfloat16, device=device)
        self.vs_gpu_stage = torch.empty(gpu_s_shape, dtype=torch.bfloat16, device=device)

    @property
    def vram_bytes(self) -> int:
        return (
            self.k_gpu_stage.nbytes
            + self.v_gpu_stage.nbytes
            + self.ks_gpu_stage.nbytes
            + self.vs_gpu_stage.nbytes
        )

    @property
    def ram_bytes(self) -> int:
        return (
            self.k_cpu_stage.nbytes
            + self.v_cpu_stage.nbytes
            + self.ks_cpu_stage.nbytes
            + self.vs_cpu_stage.nbytes
        )


class ShadowKVCache:
    """Paged FP8 global KV cache stored in host RAM with Quest min-max page landmarks in VRAM."""

    def __init__(
        self,
        limit: int,
        num_kv_heads: int = 2,
        head_dim: int = 128,
        top_pages: int = 64,
        sink_pages: int = 2,
        recent_pages: int = 4,
        device: str = "cuda",
        pin_memory: bool = True,
        staging_pool: Optional[ShadowStagingPool] = None,
    ):
        if limit < 1:
            raise ValueError(f"limit must be >= 1, got {limit}")
        if top_pages < 1:
            raise ValueError(f"top_pages must be >= 1, got {top_pages}")

        self.limit = int(limit)
        self.num_kv_heads = int(num_kv_heads)
        self.head_dim = int(head_dim)
        self.num_pages = (self.limit + PAGE_SIZE - 1) // PAGE_SIZE
        self.top_pages = int(top_pages)
        self.sink_pages = int(sink_pages)
        self.recent_pages = int(recent_pages)
        self.device = device
        self.dtype_mode = "fp8"

        self.pool = staging_pool or ShadowStagingPool(
            max_sel_pages=self.top_pages,
            num_kv_heads=self.num_kv_heads,
            head_dim=self.head_dim,
            device=device,
            pin_memory=pin_memory,
        )

        # Full FP8 KV cache in normal pageable host RAM (raw uint8 view for fast CPU index_select)
        cpu_kv_shape = (self.num_pages, PAGE_SIZE, self.num_kv_heads, self.head_dim)
        cpu_s_shape = (self.num_pages, PAGE_SIZE, self.num_kv_heads, 1)
        self.k_cpu = torch.empty(cpu_kv_shape, dtype=torch.uint8, device="cpu")
        self.v_cpu = torch.empty(cpu_kv_shape, dtype=torch.uint8, device="cpu")
        self.ks_cpu = torch.empty(cpu_s_shape, dtype=torch.bfloat16, device="cpu")
        self.vs_cpu = torch.empty(cpu_s_shape, dtype=torch.bfloat16, device="cpu")

        # Quest min-max key landmarks in VRAM (tiny: ~2.1 MB/layer @256K)
        lm_shape = (self.num_pages, self.num_kv_heads, self.head_dim)
        self.k_min = torch.full(lm_shape, float("inf"), dtype=torch.bfloat16, device=device)
        self.k_max = torch.full(lm_shape, -float("inf"), dtype=torch.bfloat16, device=device)

        # Active partial page kept in VRAM to avoid per-token CPU flushes until page fills
        self.cur_page_id: int = -1
        self.cur_k = torch.empty((1, PAGE_SIZE, self.num_kv_heads, self.head_dim), dtype=torch.uint8, device=device)
        self.cur_v = torch.empty((1, PAGE_SIZE, self.num_kv_heads, self.head_dim), dtype=torch.uint8, device=device)
        self.cur_ks = torch.empty((1, PAGE_SIZE, self.num_kv_heads, 1), dtype=torch.bfloat16, device=device)
        self.cur_vs = torch.empty((1, PAGE_SIZE, self.num_kv_heads, 1), dtype=torch.bfloat16, device=device)

    def _update_landmarks(self, page_id: int, k_bf16: torch.Tensor) -> None:
        # k_bf16: (n, kv_heads, head_dim)
        pmin = k_bf16.amin(dim=0)
        pmax = k_bf16.amax(dim=0)
        self.k_min[page_id] = torch.minimum(self.k_min[page_id], pmin)
        self.k_max[page_id] = torch.maximum(self.k_max[page_id], pmax)

    def update(self, pos: int, k: torch.Tensor, v: torch.Tensor) -> None:
        size = int(k.shape[1])
        if pos < 0 or pos + size > self.limit:
            raise ValueError(f"ShadowKV write [{pos}:{pos+size}] exceeds limit {self.limit}")

        kq, ks = _quantize_kv(k, "fp8")
        vq, vs = _quantize_kv(v, "fp8")
        kq_u8 = kq.view(torch.uint8)
        vq_u8 = vq.view(torch.uint8)

        # Write per touched page
        idx = 0
        while idx < size:
            abs_pos = pos + idx
            page_id = abs_pos // PAGE_SIZE
            slot = abs_pos % PAGE_SIZE
            take = min(PAGE_SIZE - slot, size - idx)

            k_slice = kq_u8[0, idx : idx + take]
            v_slice = vq_u8[0, idx : idx + take]
            ks_slice = ks[0, idx : idx + take]
            vs_slice = vs[0, idx : idx + take]

            self.k_cpu[page_id, slot : slot + take].copy_(k_slice.cpu())
            self.v_cpu[page_id, slot : slot + take].copy_(v_slice.cpu())
            self.ks_cpu[page_id, slot : slot + take].copy_(ks_slice.cpu())
            self.vs_cpu[page_id, slot : slot + take].copy_(vs_slice.cpu())

            self._update_landmarks(page_id, k[0, idx : idx + take].to(torch.bfloat16))

            # Keep last touched page hot on GPU
            if idx + take == size:
                if self.cur_page_id != page_id:
                    if slot > 0:
                        self.cur_k[0, :slot].copy_(self.k_cpu[page_id, :slot].to(self.device))
                        self.cur_v[0, :slot].copy_(self.v_cpu[page_id, :slot].to(self.device))
                        self.cur_ks[0, :slot].copy_(self.ks_cpu[page_id, :slot].to(self.device))
                        self.cur_vs[0, :slot].copy_(self.vs_cpu[page_id, :slot].to(self.device))
                    self.cur_page_id = page_id
                self.cur_k[0, slot : slot + take].copy_(k_slice)
                self.cur_v[0, slot : slot + take].copy_(v_slice)
                self.cur_ks[0, slot : slot + take].copy_(ks_slice)
                self.cur_vs[0, slot : slot + take].copy_(vs_slice)

            idx += take

    def fill_synthetic(self, length: int, seed: int = 0) -> None:
        """Populate [0:length] directly in CPU RAM + GPU landmarks for stress benchmarks."""
        if length <= 0 or length > self.limit:
            raise ValueError(f"length must be in [1, {self.limit}], got {length}")
        gen = torch.Generator(device=self.device).manual_seed(seed)
        chunk = 4096
        for start in range(0, length, chunk):
            end = min(start + chunk, length)
            n = end - start
            k_syn = torch.randn(
                (1, n, self.num_kv_heads, self.head_dim), device=self.device, dtype=torch.bfloat16, generator=gen
            ) * 0.1
            v_syn = torch.randn(
                (1, n, self.num_kv_heads, self.head_dim), device=self.device, dtype=torch.bfloat16, generator=gen
            ) * 0.1
            self.update(start, k_syn, v_syn)

    def _select_pages(self, q: torch.Tensor, num_full_pages: int) -> torch.Tensor:
        """Select up to self.top_pages full pages using Quest min-max upper-bound scoring."""
        if num_full_pages <= 0:
            return torch.empty((0,), dtype=torch.long, device="cpu")
        if num_full_pages <= self.top_pages:
            return torch.arange(num_full_pages, dtype=torch.long, device="cpu")

        q_len = int(q.shape[1])
        group = int(q.shape[2]) // self.num_kv_heads
        q_h = q.reshape(q_len, self.num_kv_heads, group, self.head_dim).to(torch.bfloat16)
        if q_len > 1:
            q_pos = q_h.clamp_min(0).amax(dim=0)
            q_neg = q_h.clamp_max(0).amin(dim=0)
        else:
            q_pos = q_h[0].clamp_min(0)
            q_neg = q_h[0].clamp_max(0)

        # Upper bound on Q @ K^T per (kv_head, group, page)
        ub = (
            torch.einsum("hgd,phd->hgp", q_pos, self.k_max[:num_full_pages])
            + torch.einsum("hgd,phd->hgp", q_neg, self.k_min[:num_full_pages])
        )
        scores = ub.amax(dim=(0, 1)).float()

        if self.sink_pages > 0:
            scores[: min(self.sink_pages, num_full_pages)] = float("inf")
        if self.recent_pages > 0:
            scores[max(0, num_full_pages - self.recent_pages) :] = float("inf")

        top_idx = torch.topk(scores, self.top_pages, sorted=False).indices
        return top_idx.sort().values.cpu()

    def _gather_and_attend(
        self,
        q: torch.Tensor,
        sel_pages: torch.Tensor,
        tail_page_id: int,
        tail_len: int,
        scale: float,
        q_start_pos: int,
        out: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        p = self.pool
        n_sel = int(sel_pages.numel())

        if n_sel > 0:
            torch.index_select(self.k_cpu, 0, sel_pages, out=p.k_cpu_stage[:n_sel])
            torch.index_select(self.v_cpu, 0, sel_pages, out=p.v_cpu_stage[:n_sel])
            torch.index_select(self.ks_cpu, 0, sel_pages, out=p.ks_cpu_stage[:n_sel])
            torch.index_select(self.vs_cpu, 0, sel_pages, out=p.vs_cpu_stage[:n_sel])

            p.k_gpu_stage[:n_sel].copy_(p.k_cpu_stage[:n_sel], non_blocking=True)
            p.v_gpu_stage[:n_sel].copy_(p.v_cpu_stage[:n_sel], non_blocking=True)
            p.ks_gpu_stage[:n_sel].copy_(p.ks_cpu_stage[:n_sel], non_blocking=True)
            p.vs_gpu_stage[:n_sel].copy_(p.vs_cpu_stage[:n_sel], non_blocking=True)

        if tail_len > 0:
            if self.cur_page_id == tail_page_id:
                p.k_gpu_stage[n_sel, :tail_len].copy_(self.cur_k[0, :tail_len])
                p.v_gpu_stage[n_sel, :tail_len].copy_(self.cur_v[0, :tail_len])
                p.ks_gpu_stage[n_sel, :tail_len].copy_(self.cur_ks[0, :tail_len])
                p.vs_gpu_stage[n_sel, :tail_len].copy_(self.cur_vs[0, :tail_len])
            else:
                p.k_gpu_stage[n_sel, :tail_len].copy_(self.k_cpu[tail_page_id, :tail_len], non_blocking=True)
                p.v_gpu_stage[n_sel, :tail_len].copy_(self.v_cpu[tail_page_id, :tail_len], non_blocking=True)
                p.ks_gpu_stage[n_sel, :tail_len].copy_(self.ks_cpu[tail_page_id, :tail_len], non_blocking=True)
                p.vs_gpu_stage[n_sel, :tail_len].copy_(self.vs_cpu[tail_page_id, :tail_len], non_blocking=True)

        total_sel = n_sel * PAGE_SIZE + tail_len
        k_view = p.k_gpu_stage.view(torch.float8_e4m3fn).view(1, -1, self.num_kv_heads, self.head_dim)
        v_view = p.v_gpu_stage.view(torch.float8_e4m3fn).view(1, -1, self.num_kv_heads, self.head_dim)
        ks_view = p.ks_gpu_stage.view(1, -1, self.num_kv_heads, 1)
        vs_view = p.vs_gpu_stage.view(1, -1, self.num_kv_heads, 1)

        res = flash_kv_attend(
            q,
            k_view,
            ks_view,
            v_view,
            vs_view,
            total_len=total_sel,
            q_start_pos=q_start_pos,
            scale=scale,
        )
        if out is not None:
            out.copy_(res)
            return out
        return res

    def update_and_attend_decode(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        pos: int,
        scale: Optional[float] = None,
        out: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Append 1 token to current GPU page (flush to CPU when full) and run Quest sparse attention."""
        if scale is None:
            scale = 1.0 / math.sqrt(self.head_dim)
        if pos < 0 or pos >= self.limit:
            raise ValueError(f"ShadowKV decode pos {pos} out of bounds [0, {self.limit})")

        page_id = pos // PAGE_SIZE
        slot = pos % PAGE_SIZE
        if self.cur_page_id != page_id:
            if slot > 0:
                self.cur_k[0, :slot].copy_(self.k_cpu[page_id, :slot].to(self.device))
                self.cur_v[0, :slot].copy_(self.v_cpu[page_id, :slot].to(self.device))
                self.cur_ks[0, :slot].copy_(self.ks_cpu[page_id, :slot].to(self.device))
                self.cur_vs[0, :slot].copy_(self.vs_cpu[page_id, :slot].to(self.device))
            self.cur_page_id = page_id

        kq, ks = _quantize_kv(k, "fp8")
        vq, vs = _quantize_kv(v, "fp8")
        self.cur_k[0, slot : slot + 1].copy_(kq.view(torch.uint8)[0])
        self.cur_v[0, slot : slot + 1].copy_(vq.view(torch.uint8)[0])
        self.cur_ks[0, slot : slot + 1].copy_(ks[0])
        self.cur_vs[0, slot : slot + 1].copy_(vs[0])

        self._update_landmarks(page_id, k[0].to(torch.bfloat16))

        if slot == PAGE_SIZE - 1:
            self.k_cpu[page_id].copy_(self.cur_k[0].cpu())
            self.v_cpu[page_id].copy_(self.cur_v[0].cpu())
            self.ks_cpu[page_id].copy_(self.cur_ks[0].cpu())
            self.vs_cpu[page_id].copy_(self.cur_vs[0].cpu())

        sel_pages = self._select_pages(q, num_full_pages=page_id)
        tail_len = slot + 1
        total_sel = int(sel_pages.numel()) * PAGE_SIZE + tail_len
        return self._gather_and_attend(
            q,
            sel_pages=sel_pages,
            tail_page_id=page_id,
            tail_len=tail_len,
            scale=scale,
            q_start_pos=total_sel - 1,
            out=out,
        )

    def attend(
        self,
        q: torch.Tensor,
        total_len: int,
        q_start_pos: int,
        scale: Optional[float] = None,
        flash_fn=None,
    ) -> torch.Tensor:
        if scale is None:
            scale = 1.0 / math.sqrt(self.head_dim)
        q_len = int(q.shape[1])
        if total_len < q_start_pos + q_len or total_len > self.limit:
            raise ValueError(
                f"Invalid ShadowKV attention span: q_start={q_start_pos}, q_len={q_len}, total={total_len}, limit={self.limit}"
            )

        num_full_pages = total_len // PAGE_SIZE
        tail_len = total_len % PAGE_SIZE

        if q_len == 1:
            sel_pages = self._select_pages(q, num_full_pages=num_full_pages)
            total_sel = int(sel_pages.numel()) * PAGE_SIZE + tail_len
            return self._gather_and_attend(
                q,
                sel_pages=sel_pages,
                tail_page_id=num_full_pages,
                tail_len=tail_len,
                scale=scale,
                q_start_pos=total_sel - 1,
            )

        # Prefill: guarantee all pages overlapping [q_start_pos, total_len) are included
        q_first_page = q_start_pos // PAGE_SIZE
        if num_full_pages <= self.top_pages:
            sel_pages = torch.arange(num_full_pages, dtype=torch.long, device="cpu")
            local_q_start = q_start_pos
        else:
            q_pages = torch.arange(q_first_page, num_full_pages, dtype=torch.long, device="cpu")
            if q_pages.numel() >= self.top_pages:
                sel_pages = q_pages[-self.top_pages :]
                local_q_start = 0
            else:
                hist_sel = self._select_pages(q, num_full_pages=q_first_page)
                budget = self.top_pages - int(q_pages.numel())
                if hist_sel.numel() > budget:
                    hist_sel = hist_sel[-budget:]
                sel_pages = torch.cat([hist_sel, q_pages], dim=0).sort().values
                local_q_start = int(hist_sel.numel()) * PAGE_SIZE + (q_start_pos % PAGE_SIZE)

        return self._gather_and_attend(
            q,
            sel_pages=sel_pages,
            tail_page_id=num_full_pages,
            tail_len=tail_len,
            scale=scale,
            q_start_pos=local_q_start,
        )
