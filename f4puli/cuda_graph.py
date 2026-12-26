"""Static CUDA Graph capture & replay for 1-token decode (all 52 layers + norm + head + argmax).

Eliminates ~82 ms/token of Python/PyTorch/ctypes launch overhead when all layers and lm_head
are resident in VRAM (offload_layers == 0 and not offload_head).
"""

from __future__ import annotations

from typing import List, Optional

import torch

from f4puli.kv_cache import GlobalKVCache
from f4puli.local_kv import LocalRingKVCache


class DecodeGraphRunner:
    """Capture and replay the entire 52-layer single-token decode step inside one CUDA Graph."""

    def __init__(self, stream, device: str = "cuda"):
        self.stream = stream
        self.model = stream.model
        self.head = stream.head
        self.c = stream.c
        self.device = device
        self._apply_rope = stream.mods["apply_rotary_pos_emb"]

        num_layers = len(self.model.layers)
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

    def _forward_body(self) -> None:
        m = self.model
        x = self.static_x
        cos, sin = m.rotary_emb(x, self.static_pos_2d)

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

        h_out = m.norm(x)
        logits = self.head(h_out)[0, 0]
        self.static_next_tok.copy_(logits.argmax().view(1))

    @torch.inference_mode()
    def _capture(self) -> None:
        # Warmup on a side stream so Triton/NVRTC compile cleanly before graph capture
        # Use a safe dummy pos=0? Wait: warmup writes into KV at pos=self._captured_at (which will be overwritten on real step!).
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
        self._tok_buf.fill_(token_id)
        emb = self.model.embed_tokens(self._tok_buf)
        self.static_x.copy_(emb)
        self.static_pos.fill_(pos)
        self.graph.replay()
        self.stream.at = pos + 1
        return int(self.static_next_tok.item())
