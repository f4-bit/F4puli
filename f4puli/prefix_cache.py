"""Exact multi-turn Prefix Caching session manager and hardware profile presets."""

from __future__ import annotations

from dataclasses import dataclass
import time
from typing import Any, Dict, Iterator, List, Optional, Tuple

import torch

from f4puli.tools import normalize_messages_for_template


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
    shadow_top_pages: int = 64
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
    "dense131k": ProfilePreset(
        name="dense131k",
        max_context=131072,
        offload_embedding=True,
        offload_head=False,
        head_chunk_size=32768,
        offload_layers=0,
        kv_dtype="tq3",
        kv_mode="dense",
        cuda_graph=True,
    ),
    "dense256k": ProfilePreset(
        name="dense256k",
        max_context=262144,
        offload_embedding=True,
        offload_head=True,
        head_chunk_size=32768,
        offload_layers=0,
        kv_dtype="tq3",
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
        shadow_top_pages=64,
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
        shadow_top_pages=64,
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
        shadow_top_pages=64,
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
        """Determine incremental delta tokens using exact append or LCP rollback."""
        n_cached = len(self.cached_ids)
        if n_cached > 0:
            max_cmp = min(n_cached, len(new_ids))
            lcp = 0
            while lcp < max_cmp and self.cached_ids[lcp] == new_ids[lcp]:
                lcp += 1

            # Case 1: strict append
            if lcp == n_cached and len(new_ids) > n_cached:
                return n_cached, new_ids[n_cached:], True

            # Case 2: LCP rollback within sliding window (only when local caches are populated)
            trim = n_cached - lcp
            if 0 < lcp < n_cached and len(new_ids) > lcp and hasattr(self.stream, "c"):
                win = int(self.stream.c.sliding_window) - 1
                if trim < win:
                    if getattr(self.stream, "kv_mode", "dense") == "shadow":
                        from f4puli.shadow_kv import PAGE_SIZE

                        aligned_lcp = (lcp // PAGE_SIZE) * PAGE_SIZE
                        trim = n_cached - aligned_lcp
                        lcp = aligned_lcp
                    if lcp > 0 and trim < win:
                        # Check local cache availability for sliding layers
                        layer_types = getattr(self.stream.c, "layer_types", None)
                        ok = True
                        new_local = list(self.stream.local_cache)
                        for i, entry in enumerate(self.stream.local_cache):
                            is_local = layer_types is None or layer_types[i] == "sliding_attention"
                            if not is_local:
                                continue
                            if entry is None:
                                ok = False
                                break
                            k_past, v_past = entry
                            keep = int(k_past.shape[1]) - trim
                            if keep <= 0:
                                ok = False
                                break
                            new_local[i] = (k_past[:, :keep].contiguous(), v_past[:, :keep].contiguous())
                        if ok:
                            if getattr(self.stream, "kv_mode", "dense") == "shadow":
                                from f4puli.shadow_kv import PAGE_SIZE

                                start_page = lcp // PAGE_SIZE
                                for gc in getattr(self.stream, "global_cache", []):
                                    if gc is not None and hasattr(gc, "k_min"):
                                        gc.k_min[start_page:] = float("inf")
                                        gc.k_max[start_page:] = -float("inf")
                                        gc.cur_page_id = -1
                            self.stream.local_cache = new_local
                            self.stream.at = lcp
                            if hasattr(self.stream, "_pending_tail"):
                                self.stream._pending_tail = None
                            self.cached_ids = self.cached_ids[:lcp]
                            return lcp, new_ids[lcp:], True

        # Case 3: divergence or fresh conversation -> reset cursors in-place (reuse allocated KV tensors)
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
        messages: List[Dict[str, Any]],
        max_tokens: int = 256,
        reasoning_effort: str = "low",
        tools: Optional[List[Dict[str, Any]]] = None,
        response_format: Optional[Dict[str, Any]] = None,
    ) -> Iterator[Dict[str, Any]]:
        norm_messages = normalize_messages_for_template(messages)
        template_kwargs: Dict[str, Any] = {
            "tokenize": True,
            "return_dict": False,
            "reasoning_effort": reasoning_effort,
            "add_generation_prompt": True,
        }
        if tools is not None:
            template_kwargs["tools"] = tools
        if response_format is not None:
            template_kwargs["response_format"] = response_format
        ids_list = self.tokenizer.apply_chat_template(norm_messages, **template_kwargs)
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
