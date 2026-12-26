"""ShadowKV + Quest paged global KV cache: full FP8/INT4 KV in host RAM, min-max landmarks in VRAM.

Keeps all 52 layers and lm_head resident in 8 GB VRAM while scaling global full_attention
context up to 1M tokens (max_position_embeddings) using C/OpenMP multi-threaded page gather
and Top-K query-critical sparse fetching over PCIe.
"""

from __future__ import annotations

import math
from typing import Optional

import torch

from f4puli.flash_kv import flash_kv_attend, flash_kv_attend_int4
from f4puli.kv_cache import INT4_GROUP_SIZE, _quantize_kv, _quantize_kv_int4
from f4puli.shadow_gather import fast_gather_pages

PAGE_SIZE = 32


class ShadowStagingPool:
    """Shared CPU-pinned + GPU staging buffers reused sequentially across all 13 global layers."""

    def __init__(
        self,
        max_sel_pages: int,
        num_kv_heads: int = 2,
        head_dim: int = 128,
        dtype_mode: str = "fp8",
        device: str = "cuda",
        pin_memory: bool = True,
    ):
        if dtype_mode not in ("fp8", "int4"):
            raise ValueError(f"ShadowStagingPool supports fp8 or int4, got {dtype_mode}")
        self.max_sel_pages = int(max_sel_pages)
        self.num_kv_heads = int(num_kv_heads)
        self.head_dim = int(head_dim)
        self.dtype_mode = dtype_mode
        self.device = device
        use_pin = bool(pin_memory and device.startswith("cuda") and torch.cuda.is_available())

        kv_dim = self.head_dim // 2 if dtype_mode == "int4" else self.head_dim
        s_dim = self.head_dim // INT4_GROUP_SIZE if dtype_mode == "int4" else 1

        cpu_kv_shape = (self.max_sel_pages, PAGE_SIZE, self.num_kv_heads, kv_dim)
        cpu_s_shape = (self.max_sel_pages, PAGE_SIZE, self.num_kv_heads, s_dim)
        self.k_cpu_stage = torch.empty(cpu_kv_shape, dtype=torch.uint8, pin_memory=use_pin)
        self.v_cpu_stage = torch.empty(cpu_kv_shape, dtype=torch.uint8, pin_memory=use_pin)
        self.ks_cpu_stage = torch.empty(cpu_s_shape, dtype=torch.bfloat16, pin_memory=use_pin)
        self.vs_cpu_stage = torch.empty(cpu_s_shape, dtype=torch.bfloat16, pin_memory=use_pin)
        self.km_cpu_stage = torch.empty(cpu_s_shape, dtype=torch.bfloat16, pin_memory=use_pin) if dtype_mode == "int4" else None
        self.vm_cpu_stage = torch.empty(cpu_s_shape, dtype=torch.bfloat16, pin_memory=use_pin) if dtype_mode == "int4" else None

        gpu_pages = self.max_sel_pages + 1
        gpu_kv_shape = (gpu_pages, PAGE_SIZE, self.num_kv_heads, kv_dim)
        gpu_s_shape = (gpu_pages, PAGE_SIZE, self.num_kv_heads, s_dim)
        self.k_gpu_stage = torch.empty(gpu_kv_shape, dtype=torch.uint8, device=device)
        self.v_gpu_stage = torch.empty(gpu_kv_shape, dtype=torch.uint8, device=device)
        self.ks_gpu_stage = torch.empty(gpu_s_shape, dtype=torch.bfloat16, device=device)
        self.vs_gpu_stage = torch.empty(gpu_s_shape, dtype=torch.bfloat16, device=device)
        self.km_gpu_stage = torch.empty(gpu_s_shape, dtype=torch.bfloat16, device=device) if dtype_mode == "int4" else None
        self.vm_gpu_stage = torch.empty(gpu_s_shape, dtype=torch.bfloat16, device=device) if dtype_mode == "int4" else None

    @property
    def vram_bytes(self) -> int:
        b = (
            self.k_gpu_stage.nbytes
            + self.v_gpu_stage.nbytes
            + self.ks_gpu_stage.nbytes
            + self.vs_gpu_stage.nbytes
        )
        if self.km_gpu_stage is not None and self.vm_gpu_stage is not None:
            b += self.km_gpu_stage.nbytes + self.vm_gpu_stage.nbytes
        return b

    @property
    def ram_bytes(self) -> int:
        b = (
            self.k_cpu_stage.nbytes
            + self.v_cpu_stage.nbytes
            + self.ks_cpu_stage.nbytes
            + self.vs_cpu_stage.nbytes
        )
        if self.km_cpu_stage is not None and self.vm_cpu_stage is not None:
            b += self.km_cpu_stage.nbytes + self.vm_cpu_stage.nbytes
        return b


class ShadowKVCache:
    """Paged FP8 or asymmetric-INT4 global KV cache in host RAM with Quest landmarks in VRAM."""

    def __init__(
        self,
        limit: int,
        num_kv_heads: int = 2,
        head_dim: int = 128,
        dtype_mode: str = "fp8",
        top_pages: int = 128,
        sink_pages: int = 4,
        recent_pages: int = 8,
        device: str = "cuda",
        pin_memory: bool = True,
        staging_pool: Optional[ShadowStagingPool] = None,
    ):
        if limit < 1:
            raise ValueError(f"limit must be >= 1, got {limit}")
        if top_pages < 1:
            raise ValueError(f"top_pages must be >= 1, got {top_pages}")
        if dtype_mode not in ("fp8", "int4"):
            raise ValueError(f"ShadowKVCache supports fp8 or int4, got {dtype_mode}")

        self.limit = int(limit)
        self.num_kv_heads = int(num_kv_heads)
        self.head_dim = int(head_dim)
        self.dtype_mode = dtype_mode
        self.num_pages = (self.limit + PAGE_SIZE - 1) // PAGE_SIZE
        self.top_pages = int(top_pages)
        self.sink_pages = int(sink_pages)
        self.recent_pages = int(recent_pages)
        self.device = device

        self.pool = staging_pool or ShadowStagingPool(
            max_sel_pages=self.top_pages,
            num_kv_heads=self.num_kv_heads,
            head_dim=self.head_dim,
            dtype_mode=dtype_mode,
            device=device,
            pin_memory=pin_memory,
        )

        kv_dim = self.head_dim // 2 if dtype_mode == "int4" else self.head_dim
        s_dim = self.head_dim // INT4_GROUP_SIZE if dtype_mode == "int4" else 1

        cpu_kv_shape = (self.num_pages, PAGE_SIZE, self.num_kv_heads, kv_dim)
        cpu_s_shape = (self.num_pages, PAGE_SIZE, self.num_kv_heads, s_dim)
        self.k_cpu = torch.empty(cpu_kv_shape, dtype=torch.uint8, device="cpu")
        self.v_cpu = torch.empty(cpu_kv_shape, dtype=torch.uint8, device="cpu")
        self.ks_cpu = torch.empty(cpu_s_shape, dtype=torch.bfloat16, device="cpu")
        self.vs_cpu = torch.empty(cpu_s_shape, dtype=torch.bfloat16, device="cpu")
        self.km_cpu = torch.empty(cpu_s_shape, dtype=torch.bfloat16, device="cpu") if dtype_mode == "int4" else None
        self.vm_cpu = torch.empty(cpu_s_shape, dtype=torch.bfloat16, device="cpu") if dtype_mode == "int4" else None

        # Quest min-max key landmarks in VRAM
        lm_shape = (self.num_pages, self.num_kv_heads, self.head_dim)
        self.k_min = torch.full(lm_shape, float("inf"), dtype=torch.bfloat16, device=device)
        self.k_max = torch.full(lm_shape, -float("inf"), dtype=torch.bfloat16, device=device)

        # Active partial page in VRAM
        self.cur_page_id: int = -1
        self.cur_k = torch.empty((1, PAGE_SIZE, self.num_kv_heads, kv_dim), dtype=torch.uint8, device=device)
        self.cur_v = torch.empty((1, PAGE_SIZE, self.num_kv_heads, kv_dim), dtype=torch.uint8, device=device)
        self.cur_ks = torch.empty((1, PAGE_SIZE, self.num_kv_heads, s_dim), dtype=torch.bfloat16, device=device)
        self.cur_vs = torch.empty((1, PAGE_SIZE, self.num_kv_heads, s_dim), dtype=torch.bfloat16, device=device)
        self.cur_km = torch.empty((1, PAGE_SIZE, self.num_kv_heads, s_dim), dtype=torch.bfloat16, device=device) if dtype_mode == "int4" else None
        self.cur_vm = torch.empty((1, PAGE_SIZE, self.num_kv_heads, s_dim), dtype=torch.bfloat16, device=device) if dtype_mode == "int4" else None

    def _update_landmarks(self, page_id: int, k_bf16: torch.Tensor) -> None:
        pmin = k_bf16.amin(dim=0)
        pmax = k_bf16.amax(dim=0)
        self.k_min[page_id] = torch.minimum(self.k_min[page_id], pmin)
        self.k_max[page_id] = torch.maximum(self.k_max[page_id], pmax)

    def _quant(self, k: torch.Tensor, v: torch.Tensor):
        if self.dtype_mode == "int4":
            kq, ks, km = _quantize_kv_int4(k)
            vq, vs, vm = _quantize_kv_int4(v)
            return kq, ks, km, vq, vs, vm
        kq, ks = _quantize_kv(k, "fp8")
        vq, vs = _quantize_kv(v, "fp8")
        return kq.view(torch.uint8), ks, None, vq.view(torch.uint8), vs, None

    def update(self, pos: int, k: torch.Tensor, v: torch.Tensor) -> None:
        size = int(k.shape[1])
        if pos < 0 or pos + size > self.limit:
            raise ValueError(f"ShadowKV write [{pos}:{pos+size}] exceeds limit {self.limit}")

        kq, ks, km, vq, vs, vm = self._quant(k, v)

        idx = 0
        while idx < size:
            abs_pos = pos + idx
            page_id = abs_pos // PAGE_SIZE
            slot = abs_pos % PAGE_SIZE
            take = min(PAGE_SIZE - slot, size - idx)

            k_sl = kq[0, idx : idx + take]
            v_sl = vq[0, idx : idx + take]
            ks_sl = ks[0, idx : idx + take]
            vs_sl = vs[0, idx : idx + take]

            self.k_cpu[page_id, slot : slot + take].copy_(k_sl.cpu())
            self.v_cpu[page_id, slot : slot + take].copy_(v_sl.cpu())
            self.ks_cpu[page_id, slot : slot + take].copy_(ks_sl.cpu())
            self.vs_cpu[page_id, slot : slot + take].copy_(vs_sl.cpu())
            if self.dtype_mode == "int4":
                km_sl = km[0, idx : idx + take]
                vm_sl = vm[0, idx : idx + take]
                self.km_cpu[page_id, slot : slot + take].copy_(km_sl.cpu())
                self.vm_cpu[page_id, slot : slot + take].copy_(vm_sl.cpu())

            self._update_landmarks(page_id, k[0, idx : idx + take].to(torch.bfloat16))

            if idx + take == size:
                if self.cur_page_id != page_id:
                    if slot > 0:
                        self.cur_k[0, :slot].copy_(self.k_cpu[page_id, :slot].to(self.device))
                        self.cur_v[0, :slot].copy_(self.v_cpu[page_id, :slot].to(self.device))
                        self.cur_ks[0, :slot].copy_(self.ks_cpu[page_id, :slot].to(self.device))
                        self.cur_vs[0, :slot].copy_(self.vs_cpu[page_id, :slot].to(self.device))
                        if self.dtype_mode == "int4":
                            self.cur_km[0, :slot].copy_(self.km_cpu[page_id, :slot].to(self.device))
                            self.cur_vm[0, :slot].copy_(self.vm_cpu[page_id, :slot].to(self.device))
                    self.cur_page_id = page_id
                self.cur_k[0, slot : slot + take].copy_(k_sl)
                self.cur_v[0, slot : slot + take].copy_(v_sl)
                self.cur_ks[0, slot : slot + take].copy_(ks_sl)
                self.cur_vs[0, slot : slot + take].copy_(vs_sl)
                if self.dtype_mode == "int4":
                    self.cur_km[0, slot : slot + take].copy_(km_sl)
                    self.cur_vm[0, slot : slot + take].copy_(vm_sl)

            idx += take

    def fill_synthetic(self, length: int, seed: int = 0) -> None:
        if length <= 0 or length > self.limit:
            raise ValueError(f"length must be in [1, {self.limit}], got {length}")
        gen = torch.Generator(device=self.device).manual_seed(seed)
        chunk = 8192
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

        ub = (
            torch.einsum("hgd,phd->hgp", q_pos, self.k_max[:num_full_pages])
            + torch.einsum("hgd,phd->hgp", q_neg, self.k_min[:num_full_pages])
        )
        # Average over the 16 GQA query heads per KV head, then max over KV heads,
        # to suppress single-head outlier false positives under Quest min-max bounds.
        scores = ub.mean(dim=1).amax(dim=0).float()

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
            fast_gather_pages(self.k_cpu, sel_pages, p.k_cpu_stage)
            fast_gather_pages(self.v_cpu, sel_pages, p.v_cpu_stage)
            fast_gather_pages(self.ks_cpu, sel_pages, p.ks_cpu_stage)
            fast_gather_pages(self.vs_cpu, sel_pages, p.vs_cpu_stage)
            p.k_gpu_stage[:n_sel].copy_(p.k_cpu_stage[:n_sel], non_blocking=True)
            p.v_gpu_stage[:n_sel].copy_(p.v_cpu_stage[:n_sel], non_blocking=True)
            p.ks_gpu_stage[:n_sel].copy_(p.ks_cpu_stage[:n_sel], non_blocking=True)
            p.vs_gpu_stage[:n_sel].copy_(p.vs_cpu_stage[:n_sel], non_blocking=True)
            if self.dtype_mode == "int4":
                fast_gather_pages(self.km_cpu, sel_pages, p.km_cpu_stage)
                fast_gather_pages(self.vm_cpu, sel_pages, p.vm_cpu_stage)
                p.km_gpu_stage[:n_sel].copy_(p.km_cpu_stage[:n_sel], non_blocking=True)
                p.vm_gpu_stage[:n_sel].copy_(p.vm_cpu_stage[:n_sel], non_blocking=True)

        if tail_len > 0:
            if self.cur_page_id == tail_page_id:
                p.k_gpu_stage[n_sel, :tail_len].copy_(self.cur_k[0, :tail_len])
                p.v_gpu_stage[n_sel, :tail_len].copy_(self.cur_v[0, :tail_len])
                p.ks_gpu_stage[n_sel, :tail_len].copy_(self.cur_ks[0, :tail_len])
                p.vs_gpu_stage[n_sel, :tail_len].copy_(self.cur_vs[0, :tail_len])
                if self.dtype_mode == "int4":
                    p.km_gpu_stage[n_sel, :tail_len].copy_(self.cur_km[0, :tail_len])
                    p.vm_gpu_stage[n_sel, :tail_len].copy_(self.cur_vm[0, :tail_len])
            else:
                p.k_gpu_stage[n_sel, :tail_len].copy_(self.k_cpu[tail_page_id, :tail_len], non_blocking=True)
                p.v_gpu_stage[n_sel, :tail_len].copy_(self.v_cpu[tail_page_id, :tail_len], non_blocking=True)
                p.ks_gpu_stage[n_sel, :tail_len].copy_(self.ks_cpu[tail_page_id, :tail_len], non_blocking=True)
                p.vs_gpu_stage[n_sel, :tail_len].copy_(self.vs_cpu[tail_page_id, :tail_len], non_blocking=True)
                if self.dtype_mode == "int4":
                    p.km_gpu_stage[n_sel, :tail_len].copy_(self.km_cpu[tail_page_id, :tail_len], non_blocking=True)
                    p.vm_gpu_stage[n_sel, :tail_len].copy_(self.vm_cpu[tail_page_id, :tail_len], non_blocking=True)

        total_sel = n_sel * PAGE_SIZE + tail_len
        if self.dtype_mode == "int4":
            s_dim = self.head_dim // INT4_GROUP_SIZE
            k_view = p.k_gpu_stage.view(1, -1, self.num_kv_heads, self.head_dim // 2)
            v_view = p.v_gpu_stage.view(1, -1, self.num_kv_heads, self.head_dim // 2)
            ks_view = p.ks_gpu_stage.view(1, -1, self.num_kv_heads, s_dim)
            vs_view = p.vs_gpu_stage.view(1, -1, self.num_kv_heads, s_dim)
            km_view = p.km_gpu_stage.view(1, -1, self.num_kv_heads, s_dim)
            vm_view = p.vm_gpu_stage.view(1, -1, self.num_kv_heads, s_dim)
            res = flash_kv_attend_int4(
                q, k_view, ks_view, km_view, v_view, vs_view, vm_view,
                total_len=total_sel, q_start_pos=q_start_pos, scale=scale,
            )
        else:
            k_view = p.k_gpu_stage.view(torch.float8_e4m3fn).view(1, -1, self.num_kv_heads, self.head_dim)
            v_view = p.v_gpu_stage.view(torch.float8_e4m3fn).view(1, -1, self.num_kv_heads, self.head_dim)
            ks_view = p.ks_gpu_stage.view(1, -1, self.num_kv_heads, 1)
            vs_view = p.vs_gpu_stage.view(1, -1, self.num_kv_heads, 1)
            res = flash_kv_attend(
                q, k_view, ks_view, v_view, vs_view,
                total_len=total_sel, q_start_pos=q_start_pos, scale=scale,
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
                if self.dtype_mode == "int4":
                    self.cur_km[0, :slot].copy_(self.km_cpu[page_id, :slot].to(self.device))
                    self.cur_vm[0, :slot].copy_(self.vm_cpu[page_id, :slot].to(self.device))
            self.cur_page_id = page_id

        kq, ks, km, vq, vs, vm = self._quant(k, v)
        self.cur_k[0, slot : slot + 1].copy_(kq[0])
        self.cur_v[0, slot : slot + 1].copy_(vq[0])
        self.cur_ks[0, slot : slot + 1].copy_(ks[0])
        self.cur_vs[0, slot : slot + 1].copy_(vs[0])
        if self.dtype_mode == "int4":
            self.cur_km[0, slot : slot + 1].copy_(km[0])
            self.cur_vm[0, slot : slot + 1].copy_(vm[0])

        self._update_landmarks(page_id, k[0].to(torch.bfloat16))

        if slot == PAGE_SIZE - 1:
            self.k_cpu[page_id].copy_(self.cur_k[0].cpu())
            self.v_cpu[page_id].copy_(self.cur_v[0].cpu())
            self.ks_cpu[page_id].copy_(self.cur_ks[0].cpu())
            self.vs_cpu[page_id].copy_(self.cur_vs[0].cpu())
            if self.dtype_mode == "int4":
                self.km_cpu[page_id].copy_(self.cur_km[0].cpu())
                self.vm_cpu[page_id].copy_(self.cur_vm[0].cpu())

        sel_pages = self._select_pages(q, num_full_pages=page_id)
        tail_len = slot + 1
        total_sel = int(sel_pages.numel()) * PAGE_SIZE + tail_len
        return self._gather_and_attend(
            q, sel_pages=sel_pages, tail_page_id=page_id, tail_len=tail_len,
            scale=scale, q_start_pos=total_sel - 1, out=out,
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
                q, sel_pages=sel_pages, tail_page_id=num_full_pages, tail_len=tail_len,
                scale=scale, q_start_pos=total_sel - 1,
            )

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
            q, sel_pages=sel_pages, tail_page_id=num_full_pages, tail_len=tail_len,
            scale=scale, q_start_pos=local_q_start,
        )
