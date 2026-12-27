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
        elif stream.kv_dtype == "tq3":
            self.num_splits = 128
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

        # Use fused 4-way FWHT-512+INT8 for (q, k, v, gate) when resident on GPU (saturates all 24 SMs)
        use_fused = (
            getattr(a.q_proj, "q2", None) is None
            and getattr(a.q_proj, "use_dp4a", False)
            and getattr(a.k_proj, "g", None) is None
        )
        if use_fused:
            from f4puli.cuda_kernels import (
                cuda_fused_rot_d_512_q16_2way,
                cuda_fused_rot_d_512_q16_4way,
                cuda_quad_dp4a_gemv,
                cuda_ternary_base3_dp4a_gemv,
            )

            rq, rk, rv, rg = cuda_fused_rot_d_512_q16_4way(
                h, a.q_proj.d, a.k_proj.d, a.v_proj.d, a.gate_proj.d
            )
            q = cuda_ternary_base3_dp4a_gemv(
                *rq, a.q_proj.q, a.q_proj.s, a.q_proj.g, a.q_proj.r,
                warps_per_block=8, out_shape=(1, 1, 32, 128),
            ).transpose(1, 2)
            k = cuda_quad_dp4a_gemv(
                *rk, a.k_proj.q, a.k_proj.s, warps_per_block=8, out_shape=(1, 1, 2, 128),
            ).transpose(1, 2)
            v = cuda_quad_dp4a_gemv(
                *rv, a.v_proj.q, a.v_proj.s, warps_per_block=8, out_shape=(1, 1, 2, 128),
            )
            gate_out = cuda_ternary_base3_dp4a_gemv(
                *rg, a.gate_proj.q, a.gate_proj.s, a.gate_proj.g, a.gate_proj.r,
                warps_per_block=8, out_shape=(1, 1, a.gate_proj.m),
            )
        else:
            q = a.q_proj(h).view(1, 1, 32, 128).transpose(1, 2)
            k = a.k_proj(h).view(1, 1, 2, 128).transpose(1, 2)
            v = a.v_proj(h).view(1, 1, 2, 128)
            gate_out = None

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
        if gate_out is None:
            gate_out = a.gate_proj(h)
        x = x + b.post_attention_layernorm(a.o_proj(y * torch.sigmoid(gate_out)))
        h_ff = b.pre_feedforward_layernorm(x)
        if use_fused:
            rfg, rfu = cuda_fused_rot_d_512_q16_2way(h_ff, b.mlp.gate_proj.d, b.mlp.up_proj.d)
            g_ff = cuda_ternary_base3_dp4a_gemv(
                *rfg, b.mlp.gate_proj.q, b.mlp.gate_proj.s, b.mlp.gate_proj.g, b.mlp.gate_proj.r,
                warps_per_block=8, out_shape=(1, 1, b.mlp.gate_proj.m),
            )
            u_ff = cuda_ternary_base3_dp4a_gemv(
                *rfu, b.mlp.up_proj.q, b.mlp.up_proj.s, b.mlp.up_proj.g, b.mlp.up_proj.r,
                warps_per_block=8, out_shape=(1, 1, b.mlp.up_proj.m),
            )
            d_ff = b.mlp.down_proj(b.mlp.act_fn(g_ff) * u_ff)
        else:
            d_ff = b.mlp(h_ff)
        x = x + b.post_feedforward_layernorm(d_ff)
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


class SpeculativeGraphRunner:
    """Dual static CUDA Graphs (B=1 and B=draft_k+1) for lossless Prompt-Lookup speculative decode.

    Eliminates Python/PyTorch launch overhead (~82 ms/step) AND rollback recomputation:
    - graph_1: single-token decode step (when no n-gram draft is found).
    - graph_k: batched B=draft_k+1 verification step using b3_dp4a_smallb + batched ring/global KV.
    """

    def __init__(self, stream, draft_k: int = 5, device: str = "cuda"):
        self.stream = stream
        self.model = stream.model
        self.head = stream.head
        self.c = stream.c
        self.device = device
        self.draft_k = int(draft_k)
        self.batch_k = self.draft_k + 1
        assert 2 <= self.batch_k <= 8, f"draft_k+1 must be in [2..8], got {self.batch_k}"
        self._apply_rope = stream.mods["apply_rotary_pos_emb"]

        num_layers = len(self.model.layers)
        if stream.streamer.offloaded_indices or isinstance(self.head, ChunkedHead):
            raise ValueError("SpeculativeGraphRunner requires offload_layers == 0 and head on GPU")
        if stream.kv_dtype not in ("fp8", "int8", "tq3"):
            raise ValueError("SpeculativeGraphRunner requires fp8, int8, or tq3 dense global KV cache")

        if stream.end <= 8192:
            self.num_splits = 16
        elif stream.end <= 65536:
            self.num_splits = 32
        elif stream.kv_dtype == "tq3":
            self.num_splits = 128
        else:
            self.num_splits = 64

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

        self.window = self.c.sliding_window - 1
        self.local_indices: List[int] = [
            i for i in range(num_layers) if self.c.layer_types[i] == "sliding_attention"
        ]
        self.ring_caches: List[Optional[LocalRingKVCache]] = [None] * num_layers
        for i in self.local_indices:
            rc = LocalRingKVCache(
                window=self.window,
                num_kv_heads=2,
                head_dim=128,
                device=device,
                extra_slots=self.batch_k,
            )
            past = stream.local_cache[i]
            if past is not None:
                rc.sync_from_linear(past[0], past[1], next_pos=stream.at)
            self.ring_caches[i] = rc
        stream.local_cache = [None] * num_layers
        torch.cuda.empty_cache()

        # Backup buffers for wrap-around rollback (tiny: ~240 KB total across 39 local layers)
        self._bak_k = torch.empty((len(self.local_indices), self.batch_k, 2, 128), dtype=torch.bfloat16, device=device)
        self._bak_v = torch.empty((len(self.local_indices), self.batch_k, 2, 128), dtype=torch.bfloat16, device=device)
        self._bak_slots: Optional[torch.Tensor] = None

        # Static buffers for B=1
        self.static_x1 = torch.empty((1, 1, self.c.hidden_size), dtype=torch.bfloat16, device=device)
        self.static_pos = torch.zeros((1,), dtype=torch.int32, device=device)
        self.static_pos_1d = self.static_pos.view(1, 1)
        self.static_tok1 = torch.empty((1,), dtype=torch.int64, device=device)
        self._tok_buf1 = torch.empty((1, 1), dtype=torch.long, device=device)
        self._attn_out1 = torch.empty((1, 1, 32, 128), dtype=torch.bfloat16, device=device)
        self._split_m1 = torch.empty((2, self.num_splits, 16), dtype=torch.float32, device=device)
        self._split_l1 = torch.empty((2, self.num_splits, 16), dtype=torch.float32, device=device)
        self._split_acc1 = torch.empty((2, self.num_splits, 16, 128), dtype=torch.float32, device=device)

        # Static buffers for B=batch_k
        bk = self.batch_k
        self.static_xk = torch.empty((1, bk, self.c.hidden_size), dtype=torch.bfloat16, device=device)
        self.static_pos_k = torch.zeros((1, bk), dtype=torch.int32, device=device)
        self.static_preds_k = torch.empty((bk,), dtype=torch.int64, device=device)
        self._tok_bufk = torch.empty((1, bk), dtype=torch.long, device=device)
        self._attn_outk = torch.empty((1, bk, 32, 128), dtype=torch.bfloat16, device=device)
        self._split_mk = torch.empty((bk, 2, self.num_splits, 16), dtype=torch.float32, device=device)
        self._split_lk = torch.empty((bk, 2, self.num_splits, 16), dtype=torch.float32, device=device)
        self._split_acck = torch.empty((bk, 2, self.num_splits, 16, 128), dtype=torch.float32, device=device)

        self.graph_1: Optional[torch.cuda.CUDAGraph] = None
        self.graph_k: Optional[torch.cuda.CUDAGraph] = None
        self._captured_at = stream.at
        self._capture()

    def _forward_1(self) -> None:
        m = self.model
        x = self.static_x1
        cos, sin = m.rotary_emb(x, self.static_pos_1d)
        for i, b in enumerate(m.layers):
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
                y = rc.attend_decode_dyn(q, self.static_pos, scale=a.scaling, out=self._attn_out1)
            else:
                gc = self.stream.global_cache[i]
                assert gc is not None
                gc.update_decode_dyn(self.static_pos, k, v)
                y = gc.attend_decode_dyn(
                    q,
                    self.static_pos,
                    scale=a.scaling,
                    num_splits=self.num_splits,
                    out_m=self._split_m1,
                    out_l=self._split_l1,
                    out_acc=self._split_acc1,
                    out=self._attn_out1,
                )
            y = y.reshape(1, 1, -1)
            x = x + b.post_attention_layernorm(a.o_proj(y * torch.sigmoid(a.gate_proj(h))))
            x = x + b.post_feedforward_layernorm(b.mlp(b.pre_feedforward_layernorm(x)))

        h_out = m.norm(x)
        logits = self.head(h_out)[0, 0]
        self.static_tok1.copy_(logits.argmax().view(1))

    def _forward_k(self) -> None:
        m = self.model
        bk = self.batch_k
        x = self.static_xk
        cos, sin = m.rotary_emb(x, self.static_pos_k)
        for i, b in enumerate(m.layers):
            a = b.self_attn
            h = b.input_layernorm(x)
            q = a.q_proj(h).view(1, bk, 32, 128).transpose(1, 2)
            k = a.k_proj(h).view(1, bk, 2, 128).transpose(1, 2)
            v = a.v_proj(h).view(1, bk, 2, 128)
            q = a.qk_norm(q) * a.qk_scale_factor
            k = a.qk_norm(k)
            if self.c.layer_rope_theta[i]:
                q, k = self._apply_rope(q, k, cos, sin)
            k = k.transpose(1, 2).contiguous()
            q = q.transpose(1, 2).contiguous()

            if self.c.layer_types[i] == "sliding_attention":
                rc = self.ring_caches[i]
                assert rc is not None
                rc.write_batch_dyn(self.static_pos, k, v)
                y = rc.attend_batch_dyn(q, self.static_pos, scale=a.scaling, out=self._attn_outk)
            else:
                gc = self.stream.global_cache[i]
                assert gc is not None
                gc.update_batch_dyn(self.static_pos, k, v)
                y = gc.attend_batch_dyn(
                    q,
                    self.static_pos,
                    scale=a.scaling,
                    num_splits=self.num_splits,
                    out_m=self._split_mk,
                    out_l=self._split_lk,
                    out_acc=self._split_acck,
                    out=self._attn_outk,
                )
            y = y.reshape(1, bk, -1)
            x = x + b.post_attention_layernorm(a.o_proj(y * torch.sigmoid(a.gate_proj(h))))
            x = x + b.post_feedforward_layernorm(b.mlp(b.pre_feedforward_layernorm(x)))

        h_out = m.norm(x)
        logits = self.head(h_out)[0]
        self.static_preds_k.copy_(logits.argmax(dim=-1))

    @torch.inference_mode()
    def _capture(self) -> None:
        self.static_pos.fill_(self._captured_at)
        self.static_pos_k.copy_(
            torch.arange(self._captured_at, self._captured_at + self.batch_k, dtype=torch.int32, device=self.device).view(1, -1)
        )
        self.static_x1.zero_()
        self.static_xk.zero_()

        side = torch.cuda.Stream(device=self.device)
        side.wait_stream(torch.cuda.current_stream(self.device))
        with torch.cuda.stream(side):
            for _ in range(2):
                self._forward_1()
                self._forward_k()
        torch.cuda.current_stream(self.device).wait_stream(side)

        self.graph_1 = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph_1):
            self._forward_1()

        self.graph_k = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph_k):
            self._forward_k()

    @torch.inference_mode()
    def step_1(self, token_id: int, pos: int) -> int:
        assert self.graph_1 is not None
        self._tok_buf1.fill_(token_id)
        self.static_x1.copy_(self.model.embed_tokens(self._tok_buf1))
        self.static_pos.fill_(pos)
        self.graph_1.replay()
        self.stream.at = pos + 1
        return int(self.static_tok1.item())

    @torch.inference_mode()
    def step_k(self, token_ids: List[int], pos: int) -> List[int]:
        """Verify up to batch_k tokens starting at pos using graph_k; caller handles rollback_to()."""
        assert self.graph_k is not None
        n = len(token_ids)
        assert 1 <= n <= self.batch_k
        padded = token_ids + [0] * (self.batch_k - n)

        # Save overwritten ring slots only when ring buffer has wrapped past ring_cap
        ring_cap = self.window + self.batch_k
        if pos + self.batch_k > ring_cap:
            slots = (torch.arange(pos, pos + self.batch_k, device=self.device) % ring_cap).long()
            self._bak_slots = slots
            for li, l_idx in enumerate(self.local_indices):
                rc = self.ring_caches[l_idx]
                assert rc is not None
                self._bak_k[li].copy_(rc.k_buf[0, slots])
                self._bak_v[li].copy_(rc.v_buf[0, slots])
        else:
            self._bak_slots = None

        self._tok_bufk.copy_(torch.tensor([padded], dtype=torch.long, device=self.device))
        self.static_xk.copy_(self.model.embed_tokens(self._tok_bufk))
        self.static_pos.fill_(pos)
        self.static_pos_k.copy_(
            torch.arange(pos, pos + self.batch_k, dtype=torch.int32, device=self.device).view(1, -1)
        )
        self.graph_k.replay()
        return self.static_preds_k[:n].tolist()

    @torch.inference_mode()
    def rollback_to(self, new_pos: int, anchor_pos: int) -> None:
        """Zero-recompute rollback: restore evicted ring slots if wrapped, then set stream.at = new_pos."""
        if self._bak_slots is not None and new_pos < anchor_pos + self.batch_k:
            keep = new_pos - anchor_pos
            if keep < self.batch_k:
                rst_slots = self._bak_slots[keep:]
                for li, l_idx in enumerate(self.local_indices):
                    rc = self.ring_caches[l_idx]
                    assert rc is not None
                    rc.k_buf[0, rst_slots] = self._bak_k[li, keep:]
                    rc.v_buf[0, rst_slots] = self._bak_v[li, keep:]
        self._bak_slots = None
        self.stream.at = new_pos
