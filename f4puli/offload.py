"""Selective CPU offloading with async double-buffered layer streaming and chunked LM head."""

from __future__ import annotations

from contextlib import contextmanager
from typing import Dict, Iterator, List, Optional, Tuple

import torch
from torch import nn


def _maybe_pin(tensor: torch.Tensor, pin_memory: bool) -> torch.Tensor:
    if pin_memory and tensor.device.type == "cpu" and torch.cuda.is_available():
        try:
            return tensor.contiguous().pin_memory()
        except RuntimeError:
            return tensor.contiguous()
    return tensor.contiguous()


class CpuEmbedding(nn.Module):
    """Keep 3-bit embedding.st in pageable CPU RAM and unpack only requested token rows."""

    def __init__(self, weights_cpu: Dict[str, torch.Tensor], eps: float, unpack_fn, target_device: str = "cuda"):
        super().__init__()
        self.d = {k: v.cpu() for k, v in weights_cpu.items()}
        self.eps = eps
        self.unpack_fn = unpack_fn
        self.target_device = target_device

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        k = "model.language_model.embed_tokens.weight"
        ids_cpu = ids.detach().cpu().flatten()
        sub = {s: (v[ids_cpu] if v.ndim > 1 else v) for s, v in self.d.items()}
        a = self.unpack_fn(sub, k).float()
        out = (a * torch.pow(a.square().mean(-1, True) + self.eps, -0.5)).bfloat16().view(*ids.shape, -1)
        return out.to(self.target_device, non_blocking=False)


class ChunkedHead(nn.Module):
    """Stream 4-bit lm_head rows from CPU RAM in vocab chunks without holding a 714 MB GPU buffer."""

    def __init__(
        self,
        weights_cpu: Dict[str, torch.Tensor],
        key: str = "lm_head.weight",
        chunk_size: int = 32768,
        device: str = "cuda",
        pin_memory: bool = True,
        rot_fn=None,
        linear_fn=None,
        rot_d_fn=None,
        use_dp4a: bool = False,
    ):
        super().__init__()
        self.chunk_size = int(chunk_size)
        self.device = device
        self.rot_fn = rot_fn
        self.linear_fn = linear_fn
        self.rot_d_fn = rot_d_fn

        self.q_cpu = _maybe_pin(weights_cpu[f"{key}.q"].cpu(), pin_memory)
        self.s_cpu = _maybe_pin(weights_cpu[f"{key}.s"].cpu(), pin_memory)
        self.d_gpu = weights_cpu[f"{key}.d"].to(device)
        self.vocab_size = int(self.s_cpu.shape[0])

        # Reusable GPU staging buffers with async double buffering
        num_chunks = (self.vocab_size + self.chunk_size - 1) // self.chunk_size
        self.num_slots = min(2, max(1, num_chunks))
        max_q_rows = min(self.chunk_size, self.vocab_size)
        self._q_bufs: List[torch.Tensor] = [
            torch.empty((max_q_rows, self.q_cpu.shape[1]), dtype=self.q_cpu.dtype, device=device)
            for _ in range(self.num_slots)
        ]
        self._s_bufs: List[torch.Tensor] = [
            torch.empty((max_q_rows, self.s_cpu.shape[1]), dtype=self.s_cpu.dtype, device=device)
            for _ in range(self.num_slots)
        ]
        self.copy_stream: Optional[torch.cuda.Stream] = None
        self.ready_events: List[torch.cuda.Event] = []
        self.done_events: List[torch.cuda.Event] = []
        if device.startswith("cuda") and torch.cuda.is_available():
            self.copy_stream = torch.cuda.Stream(device=device)
            self.ready_events = [torch.cuda.Event() for _ in range(self.num_slots)]
            self.done_events = [torch.cuda.Event() for _ in range(self.num_slots)]
        self._prefetched_first = False

    def _copy_chunk(self, slot: int, start: int, end: int) -> None:
        rows = end - start
        q_gpu = self._q_bufs[slot][:rows]
        s_gpu = self._s_bufs[slot][:rows]
        if self.copy_stream is not None:
            with torch.cuda.stream(self.copy_stream):
                self.copy_stream.wait_event(self.done_events[slot])
                q_gpu.copy_(self.q_cpu[start:end], non_blocking=True)
                s_gpu.copy_(self.s_cpu[start:end], non_blocking=True)
                self.ready_events[slot].record(self.copy_stream)
        else:
            q_gpu.copy_(self.q_cpu[start:end], non_blocking=False)
            s_gpu.copy_(self.s_cpu[start:end], non_blocking=False)

    def prefetch_first(self) -> None:
        """Start async PCIe copy of chunk 0 into slot 0 (overlaps with prior GPU work)."""
        if self._prefetched_first:
            return
        end0 = min(self.chunk_size, self.vocab_size)
        self._copy_chunk(0, 0, end0)
        self._prefetched_first = True

    @torch.inference_mode()
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.rot_d_fn is not None:
            z = self.rot_d_fn(x, self.d_gpu)
        else:
            if self.rot_fn is None:
                from codec import rot as rot_fn
            else:
                rot_fn = self.rot_fn
            z = rot_fn(x.float() * self.d_gpu.float()).to(x.dtype)
        if self.linear_fn is None:
            from packed_ops import linear as linear_fn
        else:
            linear_fn = self.linear_fn

        chunks = [
            (start, min(start + self.chunk_size, self.vocab_size))
            for start in range(0, self.vocab_size, self.chunk_size)
        ]
        parts: List[torch.Tensor] = []
        cur_stream = torch.cuda.current_stream(self.device) if self.copy_stream is not None else None

        for c, (start, end) in enumerate(chunks):
            slot = c % self.num_slots
            if c == 0:
                if not self._prefetched_first:
                    self._copy_chunk(0, start, end)
                self._prefetched_first = False

            if self.copy_stream is not None:
                assert cur_stream is not None
                cur_stream.wait_event(self.ready_events[slot])

            if c + 1 < len(chunks):
                nxt_start, nxt_end = chunks[c + 1]
                nxt_slot = (slot + 1) % self.num_slots
                self._copy_chunk(nxt_slot, nxt_start, nxt_end)

            rows = end - start
            q_gpu = self._q_bufs[slot][:rows]
            s_gpu = self._s_bufs[slot][:rows]
            parts.append(linear_fn(z, q_gpu, s_gpu, None, None))

            if self.copy_stream is not None:
                assert cur_stream is not None
                self.done_events[slot].record(cur_stream)

        return torch.cat(parts, dim=-1)


class _PackedMatrixPlaceholder(nn.Module):
    """Lightweight matrix module whose packed tensor references are swapped by LayerStreamer."""

    def __init__(self, key_prefix: str, rot_fn=None, linear_fn=None, rot_d_fn=None, use_dp4a: bool = False):
        super().__init__()
        self.key_prefix = key_prefix
        self.rot_fn = rot_fn
        self.linear_fn = linear_fn
        self.rot_d_fn = rot_d_fn
        self.use_dp4a = bool(use_dp4a)
        self.q: Optional[torch.Tensor] = None
        self.s: Optional[torch.Tensor] = None
        self.d: Optional[torch.Tensor] = None
        self.g: Optional[torch.Tensor] = None
        self.r: Optional[torch.Tensor] = None

    @property
    def m(self) -> int:
        assert self.s is not None, "_PackedMatrixPlaceholder is not bound"
        return int(self.s.size(0))

    @property
    def k_dim(self) -> int:
        assert self.d is not None, "_PackedMatrixPlaceholder is not bound"
        return int(self.d.size(0))

    def bind(self, gpu_tensors: Dict[str, torch.Tensor]) -> None:
        k = self.key_prefix
        self.q = gpu_tensors[f"{k}.q"]
        self.s = gpu_tensors[f"{k}.s"]
        self.d = gpu_tensors[f"{k}.d"]
        self.g = gpu_tensors.get(f"{k}.g")
        self.r = gpu_tensors.get(f"{k}.r")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.use_dp4a and self.g is not None and x.is_cuda:
            k_dim = int(x.size(-1))
            if x.numel() == k_dim and k_dim % 512 == 0:
                from f4puli.cuda_kernels import (
                    cuda_fused_rot_d_512_q16,
                    cuda_kernels_available,
                    cuda_ternary_base3_dp4a_gemv,
                )

                if cuda_kernels_available():
                    xq, xs, xsum = cuda_fused_rot_d_512_q16(x, self.d)
                    return cuda_ternary_base3_dp4a_gemv(
                        xq, xs, xsum, self.q, self.s, self.g, self.r,
                        warps_per_block=8, out_shape=(*x.shape[:-1], int(self.s.size(0))),
                    )
            elif k_dim % 512 == 0 and x.numel() % k_dim == 0 and 2 <= (x.numel() // k_dim) <= 8:
                from f4puli.cuda_kernels import (
                    cuda_fused_rot_d_512_q16,
                    cuda_kernels_available,
                    cuda_ternary_base3_dp4a_smallb,
                )

                if cuda_kernels_available():
                    b_sz = x.numel() // k_dim
                    xq, xs, xsum = cuda_fused_rot_d_512_q16(x, self.d)
                    return cuda_ternary_base3_dp4a_smallb(
                        xq, xs, xsum, self.q, self.s, self.g, self.r,
                        batch_size=b_sz, warps_per_block=8, out_shape=(*x.shape[:-1], int(self.s.size(0))),
                    )
        if self.linear_fn is None:
            from packed_ops import linear as linear_fn
        else:
            linear_fn = self.linear_fn
        if self.rot_d_fn is not None:
            z = self.rot_d_fn(x, self.d)
            return linear_fn(z, self.q, self.s, self.g, self.r)
        if self.rot_fn is None:
            from codec import rot as rot_fn
        else:
            rot_fn = self.rot_fn
        z = rot_fn(x.float() * self.d.float())
        return linear_fn(z.to(x.dtype), self.q, self.s, self.g, self.r)


class LayerStreamer:
    """Async double-buffered streaming of the last N decoder layers from pinned host RAM."""

    def __init__(
        self,
        layer_modules: List[nn.Module],
        layer_cpu_dicts: Dict[int, Dict[str, torch.Tensor]],
        device: str = "cuda",
        pin_memory: bool = True,
        rot_fn=None,
        linear_fn=None,
        rot_d_fn=None,
        use_dp4a: bool = False,
    ):
        self.layer_modules = layer_modules
        self.device = device
        self.offloaded_indices = sorted(layer_cpu_dicts.keys())
        self._offloaded_set = set(self.offloaded_indices)
        self.num_slots = min(2, len(self.offloaded_indices))
        self.copy_stream: Optional[torch.cuda.Stream] = None
        self.ready_events: List[torch.cuda.Event] = []
        self.done_events: List[torch.cuda.Event] = []
        self._slots: List[Optional[Dict[str, torch.Tensor]]] = [None] * self.num_slots
        self._slot_for_layer: Dict[int, int] = {}
        self._next_slot = 0
        self._cpu_dicts: Dict[int, Dict[str, torch.Tensor]] = {}
        self._bindings: Dict[int, Tuple[List[_PackedMatrixPlaceholder], List[Tuple[nn.Module, str]]]] = {}

        if not self.offloaded_indices:
            return

        if device.startswith("cuda"):
            self.copy_stream = torch.cuda.Stream(device=device)
            self.ready_events = [torch.cuda.Event() for _ in range(self.num_slots)]
            self.done_events = [torch.cuda.Event() for _ in range(self.num_slots)]

        for idx in self.offloaded_indices:
            pinned = {k: _maybe_pin(v.cpu(), pin_memory) for k, v in layer_cpu_dicts[idx].items()}
            self._cpu_dicts[idx] = pinned
            mod = layer_modules[idx]
            matrices: List[_PackedMatrixPlaceholder] = []
            norms: List[Tuple[nn.Module, str]] = []
            for name, sub in list(mod.named_modules()):
                if isinstance(sub, nn.Linear):
                    ph = _PackedMatrixPlaceholder(
                        f"{name}.weight", rot_fn=rot_fn, linear_fn=linear_fn, rot_d_fn=rot_d_fn, use_dp4a=use_dp4a
                    )
                    mod.set_submodule(name, ph)
                    matrices.append(ph)
                elif "layernorm" in name:
                    norms.append((sub, f"{name}.weight"))
            self._bindings[idx] = (matrices, norms)

        # Pre-allocate reusable GPU buffers per slot from the first offloaded layer's layout
        if self.num_slots > 0:
            template = self._cpu_dicts[self.offloaded_indices[0]]
            for slot in range(self.num_slots):
                self._slots[slot] = {
                    k: torch.empty(v.shape, dtype=v.dtype, device=device) for k, v in template.items()
                }

    def is_offloaded(self, layer_idx: int) -> bool:
        return layer_idx in self._offloaded_set

    def _copy_into_slot(self, slot: int, layer_idx: int) -> None:
        src = self._cpu_dicts[layer_idx]
        dst = self._slots[slot]
        assert dst is not None
        for k, v in src.items():
            if k not in dst or dst[k].shape != v.shape or dst[k].dtype != v.dtype:
                dst[k] = torch.empty(v.shape, dtype=v.dtype, device=self.device)
            dst[k].copy_(v, non_blocking=True)

    def prefetch(self, layer_idx: int) -> None:
        if layer_idx not in self._offloaded_set or self.num_slots == 0:
            return
        if layer_idx in self._slot_for_layer:
            return
        slot = self._next_slot
        self._next_slot = (self._next_slot + 1) % self.num_slots
        # Evict any stale layer mapping pointing to this slot
        for old_idx, old_slot in list(self._slot_for_layer.items()):
            if old_slot == slot:
                del self._slot_for_layer[old_idx]

        if self.copy_stream is not None:
            with torch.cuda.stream(self.copy_stream):
                self.copy_stream.wait_event(self.done_events[slot])
                self._copy_into_slot(slot, layer_idx)
                self.ready_events[slot].record(self.copy_stream)
        else:
            self._copy_into_slot(slot, layer_idx)

        self._slot_for_layer[layer_idx] = slot

    def _bind(self, layer_idx: int, slot: int) -> None:
        gpu_dict = self._slots[slot]
        assert gpu_dict is not None
        matrices, norms = self._bindings[layer_idx]
        for ph in matrices:
            ph.bind(gpu_dict)
        for norm_mod, key in norms:
            norm_mod.weight = nn.Parameter(gpu_dict[key], requires_grad=False)

    @contextmanager
    def use(self, layer_idx: int, next_layer_idx: Optional[int] = None) -> Iterator[None]:
        if layer_idx not in self._offloaded_set:
            if next_layer_idx is not None and next_layer_idx in self._offloaded_set:
                self.prefetch(next_layer_idx)
            yield
            return

        if layer_idx not in self._slot_for_layer:
            self.prefetch(layer_idx)
        slot = self._slot_for_layer[layer_idx]

        if self.copy_stream is not None:
            torch.cuda.current_stream(self.device).wait_event(self.ready_events[slot])

        self._bind(layer_idx, slot)

        if next_layer_idx is not None and next_layer_idx in self._offloaded_set and next_layer_idx != layer_idx:
            self.prefetch(next_layer_idx)

        try:
            yield
        finally:
            if self.copy_stream is not None:
                self.done_events[slot].record(torch.cuda.current_stream(self.device))
            # Clear stale mapping after consumption
            if self._slot_for_layer.get(layer_idx) == slot:
                del self._slot_for_layer[layer_idx]
