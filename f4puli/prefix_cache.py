"""Exact multi-turn Prefix Caching session manager and hardware profile presets."""

from __future__ import annotations

from dataclasses import dataclass
import time
from typing import Any, Dict, Iterator, List, Optional, Tuple

import torch


@dataclass(frozen=True)
class ProfilePreset:
    name: str
    max_context: int
    offload_embedding: bool
    offload_head: bool
    head_chunk_size: int
    offload_layers: int
    kv_dtype: str
    kv_mode: str
    shadow_top_pages: int = 128
    cuda_graph: bool = True


PROFILE_PRESETS: Dict[str, ProfilePreset] = {
    "fast": ProfilePreset(
        name="fast",
        max_context=16384,
        offload_embedding=True,
        offload_head=False,
        head_chunk_size=32768,
        offload_layers=0,
        kv_dtype="fp8",
        kv_mode="dense",
        cuda_graph=True,
    ),
    "long64k": ProfilePreset(
        name="long64k",
        max_context=65536,
        offload_embedding=True,
        offload_head=False,
        head_chunk_size=32768,
        offload_layers=0,
        kv_dtype="int4",
        kv_mode="dense",
        cuda_graph=True,
    ),
    "long256k": ProfilePreset(
        name="long256k",
        max_context=262144,
        offload_embedding=True,
        offload_head=False,
        head_chunk_size=32768,
        offload_layers=0,
        kv_dtype="fp8",
        kv_mode="shadow",
        shadow_top_pages=128,
        cuda_graph=True,
    ),
    "long512k": ProfilePreset(
        name="long512k",
        max_context=524288,
        offload_embedding=True,
        offload_head=False,
        head_chunk_size=32768,
        offload_layers=0,
        kv_dtype="int4",
        kv_mode="shadow",
        shadow_top_pages=128,
        cuda_graph=True,
    ),
    "long1m": ProfilePreset(
        name="long1m",
        max_context=1048576,
        offload_embedding=True,
        offload_head=False,
        head_chunk_size=32768,
        offload_layers=0,
        kv_dtype="int4",
        kv_mode="shadow",
        shadow_top_pages=128,
        cuda_graph=True,
    ),
}


class PrefixSession:
    """Single-slot exact prefix cache session for multi-turn OpenAI chat completions.

    Reuses preallocated KV cache whenever new prompt tokens strictly extend cached_ids
    (pure append multi-turn chat). On any mismatch, resets stream.at = 0 in-place with
    zero extra VRAM allocation.
    """

    def __init__(
        self,
        stream: Any,
        tokenizer: Any,
        head: Any,
        *,
        use_cuda_graph: bool = True,
        prefill_chunk: int = 512,
        stop_tokens: Tuple[int, ...] = (200001, 200008),
    ):
        self.stream = stream
        self.tokenizer = tokenizer
        self.head = head
        self.use_cuda_graph = bool(use_cuda_graph)
        self.prefill_chunk = int(prefill_chunk)
        self.stop_tokens = stop_tokens
        self.cached_ids: List[int] = []
        self._graph_runner: Any = None
        self._device = getattr(stream, "device", "cuda")

    def prepare_prefill(self, new_ids: List[int]) -> Tuple[int, List[int], bool]:
        """Determine incremental delta tokens for exact prefix reuse."""
        n_cached = len(self.cached_ids)
        if n_cached > 0 and len(new_ids) > n_cached and new_ids[:n_cached] == self.cached_ids:
            return n_cached, new_ids[n_cached:], True
        # Divergence or fresh conversation: reset cursors in-place (reuse allocated KV tensors)
        self.stream.at = 0
        self.stream.local_cache = [None] * len(self.stream.model.layers)
        if hasattr(self.stream, "_pending_tail"):
            self.stream._pending_tail = None
        self.cached_ids = []
        return 0, list(new_ids), False

    def _sync_local_from_ring(self) -> None:
        """Copy valid tail from ring_caches into stream.local_cache before incremental prefill."""
        if self._graph_runner is None:
            return
        at = int(self.stream.at)
        win = int(self.stream.c.sliding_window) - 1
        length = min(at, win)
        if length <= 0:
            self.stream.local_cache = [None] * len(self.stream.model.layers)
            return
        start = at - length
        slots = (torch.arange(start, at, device=self._device) % win).long()
        local_list = [None] * len(self.stream.model.layers)
        for i, rc in enumerate(self._graph_runner.ring_caches):
            if rc is not None:
                local_list[i] = (rc.k_buf[:, slots].clone(), rc.v_buf[:, slots].clone())
        self.stream.local_cache = local_list

    def _sync_ring_from_local(self) -> None:
        """Push updated stream.local_cache into graph runner's static ring_caches before replay."""
        if self._graph_runner is None:
            return
        for i, rc in enumerate(self._graph_runner.ring_caches):
            if rc is not None:
                past = self.stream.local_cache[i]
                if past is not None:
                    rc.sync_from_linear(past[0], past[1], next_pos=int(self.stream.at))
        self.stream.local_cache = [None] * len(self.stream.model.layers)

    def _ensure_graph_runner(self) -> None:
        if not self.use_cuda_graph or self._graph_runner is not None:
            return
        if getattr(self.stream, "kv_mode", "dense") == "shadow":
            from f4puli.cuda_graph import ShadowDecodeGraphRunner

            self._graph_runner = ShadowDecodeGraphRunner(self.stream, device=self._device)
        else:
            from f4puli.cuda_graph import DecodeGraphRunner

            self._graph_runner = DecodeGraphRunner(self.stream, device=self._device)

    @torch.inference_mode()
    def generate_stream(
        self,
        messages: List[Dict[str, str]],
        max_tokens: int = 256,
        reasoning_effort: str = "low",
    ) -> Iterator[Dict[str, Any]]:
        ids_list = self.tokenizer.apply_chat_template(
            messages,
            tokenize=True,
            return_dict=False,
            reasoning_effort=reasoning_effort,
            add_generation_prompt=True,
        )
        max_ctx = int(self.stream.end)
        if len(ids_list) >= max_ctx:
            raise ValueError(f"Prompt ({len(ids_list)} tokens) exceeds max_context ({max_ctx})")
        count = min(int(max_tokens), max_ctx - len(ids_list))

        t_start = time.perf_counter()
        if self._graph_runner is not None:
            self._sync_local_from_ring()
        cached_len, delta_ids, prefix_hit = self.prepare_prefill(ids_list)
        if self._graph_runner is not None and not prefix_hit:
            self.stream.local_cache = [None] * len(self.stream.model.layers)

        ids_tensor = torch.tensor([delta_ids], dtype=torch.long, device=self._device)
        h = None
        for part in ids_tensor.split(self.prefill_chunk, dim=1):
            h = self.stream.advance(part)
        assert h is not None

        if self._device.startswith("cuda") and torch.cuda.is_available():
            torch.cuda.synchronize()
        ttft_ms = (time.perf_counter() - t_start) * 1000.0

        t_dec = time.perf_counter()
        generated: List[int] = []
        fed_ids: List[int] = list(ids_list)
        finish_reason = "length"
        prev_text = ""

        first_tok = int(self.head(h)[0, 0].argmax())
        if first_tok in self.stop_tokens:
            finish_reason = "stop"
        else:
            generated.append(first_tok)
            full_text = self.tokenizer.decode(generated, skip_special_tokens=False)
            yield {
                "delta_text": full_text[len(prev_text) :],
                "token_id": first_tok,
                "finish_reason": None,
            }
            prev_text = full_text

        if finish_reason != "stop" and len(generated) < count:
            if self.use_cuda_graph and self._device.startswith("cuda") and torch.cuda.is_available():
                if self._graph_runner is None:
                    self._ensure_graph_runner()
                else:
                    self._sync_ring_from_local()
                tok = generated[-1]
                while len(generated) < count:
                    fed_ids.append(tok)
                    tok = self._graph_runner.step(tok, int(self.stream.at))
                    if tok in self.stop_tokens:
                        finish_reason = "stop"
                        break
                    generated.append(tok)
                    full_text = self.tokenizer.decode(generated, skip_special_tokens=False)
                    yield {
                        "delta_text": full_text[len(prev_text) :],
                        "token_id": tok,
                        "finish_reason": None,
                    }
                    prev_text = full_text
            else:
                tok = generated[-1]
                while len(generated) < count:
                    fed_ids.append(tok)
                    h = self.stream._step(torch.tensor([[tok]], dtype=torch.long, device=self._device))
                    tok = int(self.head(h)[0, 0].argmax())
                    if tok in self.stop_tokens:
                        finish_reason = "stop"
                        break
                    generated.append(tok)
                    full_text = self.tokenizer.decode(generated, skip_special_tokens=False)
                    yield {
                        "delta_text": full_text[len(prev_text) :],
                        "token_id": tok,
                        "finish_reason": None,
                    }
                    prev_text = full_text

        if self._device.startswith("cuda") and torch.cuda.is_available():
            torch.cuda.synchronize()
        dec_s = time.perf_counter() - t_dec
        # Exact token sequence currently committed inside stream KV cache (stream.at == len(fed_ids))
        self.cached_ids = fed_ids

        stats = {
            "prefix_hit": prefix_hit,
            "cached_tokens": cached_len,
            "prompt_tokens": len(ids_list),
            "prefill_tokens": len(delta_ids),
            "completion_tokens": len(generated),
            "ttft_ms": round(ttft_ms, 2),
            "decode_tok_s": round(max(0, len(generated) - 1) / max(dec_s, 1e-6), 2),
            "peak_alloc_gb": round(torch.cuda.max_memory_allocated() / 1e9, 3) if torch.cuda.is_available() else 0.0,
        }
        yield {
            "delta_text": "",
            "token_id": None,
            "finish_reason": finish_reason,
            "stats": stats,
        }
