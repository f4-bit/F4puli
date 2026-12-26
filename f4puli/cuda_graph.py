"""Static CUDA Graph capture & replay for 1-token decode (full or partial resident prefix).

Eliminates Python/PyTorch/ctypes launch overhead for all resident layers. When offload_layers > 0
or lm_head is chunked, captures rotary_emb + layers 0..resident_end-1 in a CUDA Graph and replays
the offloaded tail layers via LayerStreamer using static ring buffers and dynamic global KV.
"""

from __future__ import annotations

from typing import List, Optional

import torch

from f4puli.kv_cache import GlobalKVCache
from f4puli.local_kv import LocalRingKVCache
from f4puli.offload import ChunkedHead


class DecodeGraphRunner:
    """Capture and replay the full 52-layer or resident prefix decode step inside one CUDA Graph."""

    def __init__(self, stream, device: str = "cuda"):
        self.stream = stream
        self.model = stream.model
        self.head = stream.head
        self.c = stream.c
        self.device = device
        self._apply_rope = stream.mods["apply_rotary_pos_emb"]

        num_layers = len(self.model.layers)
        offloaded = stream.streamer.offloaded_indices
        if offloaded:
            self.resident_end = min(offloaded)
            if set(offloaded) != set(range(self.resident_end, num_layers)):
                raise ValueError("Partial CUDA Graph expects contiguous tail offloaded layers")
        else:
            self.resident_end = num_layers
        self.full_graph = (self.resident_end == num_layers) and not isinstance(self.head, ChunkedHead)

        # Choose static split count matching max context
        if stream.end <= 8192:
            self.num_splits = 16
        elif stream.end <= 65536:
            self.num_splits = 32
        else:
            self.num_splits = 64

        # Reuse existing global KV caches (ensure all 13 are allocated before capture)
        for i in range(num_layers):
            if self.c.layer_types[i] == "full_attention" and stream.global_cache[i] is None:
                stream.global_cache[i] = GlobalKVCache(
                    limit=stream.end,
                    num_kv_heads=2,
                    head_dim=128,
                    dtype_mode=stream.kv_dtype,
                    device=device,
                    chunk_size=stream.kv_chunk_size,
                    use_triton=True,
                )

        # Allocate static ring buffers for all 39 local layers and migrate existing linear cache
        self.ring_caches: List[Optional[LocalRingKVCache]] = [None] * num_layers
        for i in range(num_layers):
            if self.c.layer_types[i] == "sliding_attention":
                rc = LocalRingKVCache(window=self.c.sliding_window - 1, num_kv_heads=2, head_dim=128, device=device)
                past = stream.local_cache[i]
                if past is not None:
                    rc.sync_from_linear(past[0], past[1], next_pos=stream.at)
                self.ring_caches[i] = rc
        # Free linear local cache tensors so peak VRAM does NOT double!
        self._saved_local_refs = stream.local_cache
        stream.local_cache = [None] * num_layers
        del self._saved_local_refs
        torch.cuda.empty_cache()

        # Static IO buffers and scratch tensors
        self.static_x = torch.empty((1, 1, self.c.hidden_size), dtype=torch.bfloat16, device=device)
        self.static_mid_x = torch.empty((1, 1, self.c.hidden_size), dtype=torch.bfloat16, device=device)
        self.static_cos = torch.empty((1, 1, self.c.head_dim), dtype=torch.bfloat16, device=device)
        self.static_sin = torch.empty((1, 1, self.c.head_dim), dtype=torch.bfloat16, device=device)
        self.static_pos = torch.zeros((1,), dtype=torch.int32, device=device)
        self.static_pos_2d = self.static_pos.view(1, 1)
        self.static_next_tok = torch.empty((1,), dtype=torch.int64, device=device)
        self._tok_buf = torch.empty((1, 1), dtype=torch.long, device=device)

        self._attn_out = torch.empty((1, 1, 32, 128), dtype=torch.bfloat16, device=device)
        self._split_m = torch.empty((2, self.num_splits, 16), dtype=torch.float32, device=device)
        self._split_l = torch.empty((2, self.num_splits, 16), dtype=torch.float32, device=device)
        self._split_acc = torch.empty((2, self.num_splits, 16, 128), dtype=torch.float32, device=device)

        self.graph: Optional[torch.cuda.CUDAGraph] = None
        self._captured_at = stream.at
        self._capture()

    def _run_layer(self, i: int, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        b = self.model.layers[i]
        a = b.self_attn
        h = b.input_layernorm(x)
        q = a.q_proj(h).view(1, 1, 32, 128).transpose(1, 2)
        k = a.k_proj(h).view(1, 1, 2, 128).transpose(1, 2)
        v = a.v_proj(h).view(1, 1, 2, 128)
        q = a.qk_norm(q) * a.qk_scale_factor
        k = a.qk_norm(k)
        if self.c.layer_rope_theta[i]:
            q, k = self._apply_rope(q, k, cos, sin)
        k = k.transpose(1, 2).contiguous()
        q = q.transpose(1, 2).contiguous()

        if self.c.layer_types[i] == "sliding_attention":
            rc = self.ring_caches[i]
            assert rc is not None
            rc.write_decode_dyn(self.static_pos, k, v)
            y = rc.attend_decode_dyn(q, self.static_pos, scale=a.scaling, out=self._attn_out)
        else:
            gc = self.stream.global_cache[i]
            assert gc is not None
            gc.update_decode_dyn(self.static_pos, k, v)
            y = gc.attend_decode_dyn(
                q,
                self.static_pos,
                scale=a.scaling,
                num_splits=self.num_splits,
                out_m=self._split_m,
                out_l=self._split_l,
                out_acc=self._split_acc,
                out=self._attn_out,
            )

        y = y.reshape(1, 1, -1)
        x = x + b.post_attention_layernorm(a.o_proj(y * torch.sigmoid(a.gate_proj(h))))
        x = x + b.post_feedforward_layernorm(b.mlp(b.pre_feedforward_layernorm(x)))
        return x

    def _forward_body(self) -> None:
        m = self.model
        x = self.static_x
        cos, sin = m.rotary_emb(x, self.static_pos_2d)

        for i in range(self.resident_end):
            x = self._run_layer(i, x, cos, sin)

        if self.full_graph:
            h_out = m.norm(x)
            logits = self.head(h_out)[0, 0]
            self.static_next_tok.copy_(logits.argmax().view(1))
        else:
            self.static_mid_x.copy_(x)
            self.static_cos.copy_(cos)
            self.static_sin.copy_(sin)

    @torch.inference_mode()
    def _capture(self) -> None:
        # Warmup on a side stream so Triton/NVRTC compile cleanly before graph capture
        self.static_pos.fill_(self._captured_at)
        self.static_x.zero_()
        side = torch.cuda.Stream(device=self.device)
        side.wait_stream(torch.cuda.current_stream(self.device))
        with torch.cuda.stream(side):
            for _ in range(2):
                self._forward_body()
        torch.cuda.current_stream(self.device).wait_stream(side)

        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph):
            self._forward_body()

    @torch.inference_mode()
    def step(self, token_id: int, pos: int) -> int:
        assert self.graph is not None
        num_layers = len(self.model.layers)
        is_chunked_head = isinstance(self.head, ChunkedHead)

        # Overlap PCIe prefetch with the resident CUDA Graph replay!
        if not self.full_graph:
            if self.resident_end < num_layers:
                self.stream.streamer.prefetch(self.resident_end)
                if self.resident_end + 1 < num_layers:
                    self.stream.streamer.prefetch(self.resident_end + 1)
            elif is_chunked_head:
                self.head.prefetch_first()

        self._tok_buf.fill_(token_id)
        emb = self.model.embed_tokens(self._tok_buf)
        self.static_x.copy_(emb)
        self.static_pos.fill_(pos)
        self.graph.replay()
        if self.full_graph:
            self.stream.at = pos + 1
            return int(self.static_next_tok.item())

        # Execute offloaded tail layers outside CUDA graph with async double-buffering
        x = self.static_mid_x
        cos = self.static_cos
        sin = self.static_sin
        for i in range(self.resident_end, num_layers):
            next_i = i + 1 if i + 1 < num_layers else None
            with self.stream.streamer.use(i, next_i):
                x = self._run_layer(i, x, cos, sin)
        h_out = self.model.norm(x)
        tok = int(self.head(h_out)[0, 0].argmax())
        self.stream.at = pos + 1
        return tok


class ShadowDecodeGraphRunner:
    """14 segmented CUDA Graphs spanning the 13 global ShadowKVCache layers (N=0, head=GPU).

    Keeps all 52 layers + lm_head resident in 8 GB VRAM while fetching only Top-K Quest
    pages from host RAM at the 13 full_attention boundaries.
    """

    def __init__(self, stream, device: str = "cuda"):
        self.stream = stream
        self.model = stream.model
        self.head = stream.head
        self.c = stream.c
        self.device = device
        self._apply_rope = stream.mods["apply_rotary_pos_emb"]

        num_layers = len(self.model.layers)
        if stream.streamer.offloaded_indices or isinstance(self.head, ChunkedHead):
            raise ValueError("ShadowDecodeGraphRunner requires offload_layers == 0 and head on GPU")

        self.global_indices: List[int] = [
            i for i in range(num_layers) if self.c.layer_types[i] == "full_attention"
        ]
        # Ensure all 13 ShadowKVCache instances exist before capture
        stream._ensure_shadow_pool()
        for g in self.global_indices:
            if stream.global_cache[g] is None:
                stream.global_cache[g] = stream._make_shadow_cache()

        # Migrate 39 local layers to static ring buffers
        self.ring_caches: List[Optional[LocalRingKVCache]] = [None] * num_layers
        for i in range(num_layers):
            if self.c.layer_types[i] == "sliding_attention":
                rc = LocalRingKVCache(window=self.c.sliding_window - 1, num_kv_heads=2, head_dim=128, device=device)
                past = stream.local_cache[i]
                if past is not None:
                    rc.sync_from_linear(past[0], past[1], next_pos=stream.at)
                self.ring_caches[i] = rc
        stream.local_cache = [None] * num_layers
        torch.cuda.empty_cache()

        # Shared static buffers across the 14 graph segments
        self.static_x = torch.empty((1, 1, self.c.hidden_size), dtype=torch.bfloat16, device=device)
        self.static_h = torch.empty((1, 1, self.c.hidden_size), dtype=torch.bfloat16, device=device)
        self.static_cos = torch.empty((1, 1, self.c.head_dim), dtype=torch.bfloat16, device=device)
        self.static_sin = torch.empty((1, 1, self.c.head_dim), dtype=torch.bfloat16, device=device)
        self.static_pos = torch.zeros((1,), dtype=torch.int32, device=device)
        self.static_pos_2d = self.static_pos.view(1, 1)
        self.static_q = torch.empty((1, 1, 32, 128), dtype=torch.bfloat16, device=device)
        self.static_k = torch.empty((1, 1, 2, 128), dtype=torch.bfloat16, device=device)
        self.static_v = torch.empty((1, 1, 2, 128), dtype=torch.bfloat16, device=device)
        self.static_attn_out = torch.empty((1, 1, 32, 128), dtype=torch.bfloat16, device=device)
        self.static_next_tok = torch.empty((1,), dtype=torch.int64, device=device)
        self._tok_buf = torch.empty((1, 1), dtype=torch.long, device=device)

        self.graphs: List[torch.cuda.CUDAGraph] = []
        self._captured_at = stream.at
        self._capture_all()

    def _run_local_layer(self, i: int, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        b = self.model.layers[i]
        a = b.self_attn
        h = b.input_layernorm(x)
        q = a.q_proj(h).view(1, 1, 32, 128).transpose(1, 2)
        k = a.k_proj(h).view(1, 1, 2, 128).transpose(1, 2)
        v = a.v_proj(h).view(1, 1, 2, 128)
        q = a.qk_norm(q) * a.qk_scale_factor
        k = a.qk_norm(k)
        if self.c.layer_rope_theta[i]:
            q, k = self._apply_rope(q, k, cos, sin)
        k = k.transpose(1, 2).contiguous()
        q = q.transpose(1, 2).contiguous()

        rc = self.ring_caches[i]
        assert rc is not None
        rc.write_decode_dyn(self.static_pos, k, v)
        y = rc.attend_decode_dyn(q, self.static_pos, scale=a.scaling, out=self.static_attn_out)
        y = y.reshape(1, 1, -1)
        x = x + b.post_attention_layernorm(a.o_proj(y * torch.sigmoid(a.gate_proj(h))))
        x = x + b.post_feedforward_layernorm(b.mlp(b.pre_feedforward_layernorm(x)))
        return x

    def _run_global_pre(self, g: int, x: torch.Tensor) -> None:
        b = self.model.layers[g]
        a = b.self_attn
        h = b.input_layernorm(x)
        q = a.q_proj(h).view(1, 1, 32, 128).transpose(1, 2)
        k = a.k_proj(h).view(1, 1, 2, 128).transpose(1, 2)
        v = a.v_proj(h).view(1, 1, 2, 128)
        q = a.qk_norm(q) * a.qk_scale_factor
        k = a.qk_norm(k)
        # All 13 full_attention layers in Muse Glimmer are NoPE
        self.static_h.copy_(h)
        self.static_q.copy_(q.transpose(1, 2).contiguous())
        self.static_k.copy_(k.transpose(1, 2).contiguous())
        self.static_v.copy_(v)

    def _run_global_post(self, g: int, x: torch.Tensor) -> torch.Tensor:
        b = self.model.layers[g]
        a = b.self_attn
        y = self.static_attn_out.reshape(1, 1, -1)
        x = x + b.post_attention_layernorm(a.o_proj(y * torch.sigmoid(a.gate_proj(self.static_h))))
        x = x + b.post_feedforward_layernorm(b.mlp(b.pre_feedforward_layernorm(x)))
        return x

    def _segment_fn(self, seg_idx: int) -> None:
        m = self.model
        num_layers = len(m.layers)
        if seg_idx == 0:
            x = self.static_x
            cos, sin = m.rotary_emb(x, self.static_pos_2d)
            g0 = self.global_indices[0]
            for i in range(0, g0):
                x = self._run_local_layer(i, x, cos, sin)
            self._run_global_pre(g0, x)
            self.static_x.copy_(x)
            self.static_cos.copy_(cos)
            self.static_sin.copy_(sin)
            return

        prev_g = self.global_indices[seg_idx - 1]
        x = self._run_global_post(prev_g, self.static_x)
        if seg_idx == len(self.global_indices):
            for i in range(prev_g + 1, num_layers):
                x = self._run_local_layer(i, x, self.static_cos, self.static_sin)
            h_out = m.norm(x)
            logits = self.head(h_out)[0, 0]
            self.static_next_tok.copy_(logits.argmax().view(1))
            return

        next_g = self.global_indices[seg_idx]
        for i in range(prev_g + 1, next_g):
            x = self._run_local_layer(i, x, self.static_cos, self.static_sin)
        self._run_global_pre(next_g, x)
        self.static_x.copy_(x)

    @torch.inference_mode()
    def _capture_all(self) -> None:
        self.static_pos.fill_(self._captured_at)
        self.static_x.zero_()
        self.static_attn_out.zero_()
        n_segs = len(self.global_indices) + 1

        side = torch.cuda.Stream(device=self.device)
        side.wait_stream(torch.cuda.current_stream(self.device))
        with torch.cuda.stream(side):
            for s in range(n_segs):
                self._segment_fn(s)
        torch.cuda.current_stream(self.device).wait_stream(side)

        self.graphs = []
        for s in range(n_segs):
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                self._segment_fn(s)
            self.graphs.append(g)

    @torch.inference_mode()
    def step(self, token_id: int, pos: int) -> int:
        self._tok_buf.fill_(token_id)
        emb = self.model.embed_tokens(self._tok_buf)
        self.static_x.copy_(emb)
        self.static_pos.fill_(pos)

        self.graphs[0].replay()
        for s, g_idx in enumerate(self.global_indices):
            scache = self.stream.global_cache[g_idx]
            scale = self.model.layers[g_idx].self_attn.scaling
            scache.update_and_attend_decode(
                self.static_q,
                self.static_k,
                self.static_v,
                pos=pos,
                scale=scale,
                out=self.static_attn_out,
            )
            self.graphs[s + 1].replay()

        self.stream.at = pos + 1
        return int(self.static_next_tok.item())
