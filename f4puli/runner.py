"""CLI runner for Loyal-Puli-1.5-30B with selective offloading, chunked head, and quantized global KV cache.

Based on Loyal Puli 1.5 by Loyal (https://loyal.ai/).
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import torch
from torch import nn
import torch.nn.functional as F

from f4puli.kv_cache import GlobalKVCache
from f4puli.memory_plan import compute_memory_plan, format_memory_plan
from f4puli.offload import ChunkedHead, CpuEmbedding, LayerStreamer


def _rss_mb() -> float:
    """Read current process RSS in MiB (Linux/WSL2 via /proc/self/status)."""
    try:
        for line in Path("/proc/self/status").read_text().splitlines():
            if line.startswith("VmRSS:"):
                return int(line.split()[1]) / 1024.0
    except OSError:
        pass
    return 0.0


def _import_model_modules(model_dir: Path):
    """Import original helper modules from the downloaded model folder without modifying them."""
    md = str(model_dir.resolve())
    if md not in sys.path:
        sys.path.insert(0, md)
    sys.dont_write_bytecode = True
    import unpack as unpack_mod
    import codec as codec_mod
    import packed_ops as packed_ops_mod
    import fa as fa_mod
    import streaming as streaming_mod
    from safetensors.torch import load_file
    from transformers import AutoTokenizer
    from transformers.models.muse_glimmer.configuration_muse_glimmer import MuseGlimmerTextConfig
    from transformers.models.muse_glimmer.modeling_muse_glimmer import (
        MuseGlimmerTextModel,
        MuseGlimmerTextRotaryEmbedding,
        apply_rotary_pos_emb,
    )

    return {
        "unpack": unpack_mod,
        "codec": codec_mod,
        "packed_ops": packed_ops_mod,
        "fa": fa_mod,
        "streaming": streaming_mod,
        "load_file": load_file,
        "AutoTokenizer": AutoTokenizer,
        "MuseGlimmerTextConfig": MuseGlimmerTextConfig,
        "MuseGlimmerTextModel": MuseGlimmerTextModel,
        "MuseGlimmerTextRotaryEmbedding": MuseGlimmerTextRotaryEmbedding,
        "apply_rotary_pos_emb": apply_rotary_pos_emb,
    }


class _GpuMatrix(nn.Module):
    def __init__(
        self,
        d: Dict[str, torch.Tensor],
        k: str,
        rot_fn,
        linear_fn,
        rot_d_fn=None,
        weight_format: str = "base3",
        use_dp4a: bool = True,
    ):
        super().__init__()
        self.s, self.d = d[k + ".s"], d[k + ".d"]
        self.g = d.get(k + ".g")
        self.r = d.get(k + ".r")
        self._rot = rot_fn
        self._linear = linear_fn
        self._rot_d = rot_d_fn
        self.use_dp4a = bool(use_dp4a)
        self.m = int(self.s.size(0))
        self.k_dim = int(self.d.size(0))
        self.q2 = None
        self.q = None
        if weight_format == "2bit" and self.g is not None and self.k_dim % 512 == 0:
            from f4puli.cuda_kernels import cuda_kernels_available, repack_ternary_to_2bit

            if cuda_kernels_available():
                self.q2 = repack_ternary_to_2bit(d[k + ".q"], self.m, self.k_dim)
                # Drop base-3 tensor immediately to avoid doubling resident VRAM
                del d[k + ".q"]
            else:
                self.q = d[k + ".q"]
        else:
            self.q = d[k + ".q"]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.q2 is not None:
            from f4puli.cuda_kernels import (
                cuda_fused_rot_d_512_q16,
                cuda_ternary_2bit_dp4a_gemv,
                cuda_ternary_2bit_prefill,
            )

            if x.numel() == self.k_dim:
                xq, xs, xsum = cuda_fused_rot_d_512_q16(x, self.d)
                return cuda_ternary_2bit_dp4a_gemv(
                    xq, xs, xsum, self.q2, self.s, self.g, self.r,
                    warps_per_block=8, out_shape=(*x.shape[:-1], self.m),
                )
            z = self._rot_d(x, self.d) if self._rot_d is not None else self._rot(x.float() * self.d.float()).to(x.dtype)
            return cuda_ternary_2bit_prefill(z, self.q2, self.s, self.g, self.r)
        if self.use_dp4a and self.g is not None and x.is_cuda and self.k_dim % 512 == 0:
            if x.numel() == self.k_dim:
                from f4puli.cuda_kernels import (
                    cuda_fused_rot_d_512_q16,
                    cuda_kernels_available,
                    cuda_ternary_base3_dp4a_gemv,
                )

                if cuda_kernels_available():
                    xq, xs, xsum = cuda_fused_rot_d_512_q16(x, self.d)
                    return cuda_ternary_base3_dp4a_gemv(
                        xq, xs, xsum, self.q, self.s, self.g, self.r,
                        warps_per_block=8, out_shape=(*x.shape[:-1], self.m),
                    )
            elif x.numel() % self.k_dim == 0 and 2 <= (x.numel() // self.k_dim) <= 8:
                from f4puli.cuda_kernels import (
                    cuda_fused_rot_d_512_q16,
                    cuda_kernels_available,
                    cuda_ternary_base3_dp4a_smallb,
                )

                if cuda_kernels_available():
                    b_sz = x.numel() // self.k_dim
                    xq, xs, xsum = cuda_fused_rot_d_512_q16(x, self.d)
                    return cuda_ternary_base3_dp4a_smallb(
                        xq, xs, xsum, self.q, self.s, self.g, self.r,
                        batch_size=b_sz, warps_per_block=8, out_shape=(*x.shape[:-1], self.m),
                    )
        elif self.use_dp4a and self.g is None and x.is_cuda and x.numel() == self.k_dim and self.k_dim % 512 == 0:
            from f4puli.cuda_kernels import (
                cuda_fused_rot_d_512_q16,
                cuda_kernels_available,
                cuda_quad_dp4a_gemv,
            )

            if cuda_kernels_available():
                xq, xs, xsum = cuda_fused_rot_d_512_q16(x, self.d)
                return cuda_quad_dp4a_gemv(
                    xq, xs, xsum, self.q, self.s,
                    warps_per_block=8, out_shape=(*x.shape[:-1], self.m),
                )
        if self._rot_d is not None:
            z = self._rot_d(x, self.d)
            return self._linear(z, self.q, self.s, self.g, self.r)
        z = self._rot(x.float() * self.d.float())
        return self._linear(z.to(x.dtype), self.q, self.s, self.g, self.r)


class _GpuEmbedding(nn.Module):
    def __init__(self, d: Dict[str, torch.Tensor], eps: float, unpack_fn):
        super().__init__()
        self.d = d
        self.eps = eps
        self._unpack = unpack_fn

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        k = "model.language_model.embed_tokens.weight"
        sub = {s: (v[ids.flatten()] if v.ndim > 1 else v) for s, v in self.d.items()}
        a = self._unpack(sub, k).float()
        return (a * torch.pow(a.square().mean(-1, True) + self.eps, -0.5)).bfloat16().view(*ids.shape, -1)


def load_model(
    model_dir: Path,
    mods: dict,
    *,
    offload_embedding: bool,
    offload_head: bool,
    head_chunk_size: int,
    offload_layers: int,
    pin_memory: bool,
    fast_kernels: bool = True,
    weight_format: str = "base3",
    use_dp4a: bool = True,
    device: str = "cuda",
):
    load_file = mods["load_file"]
    unpack_mod = mods["unpack"]
    rot_fn = mods["codec"].rot
    if fast_kernels:
        from f4puli.fast_ops import fast_linear as linear_fn, fast_rot_d as rot_d_fn
    else:
        linear_fn = mods["packed_ops"].linear
        rot_d_fn = None

    cfg_raw = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
    c = mods["MuseGlimmerTextConfig"](**cfg_raw["text_config"])
    c._attn_implementation = "sdpa"
    with torch.device("meta"):
        m = mods["MuseGlimmerTextModel"](c)

    m.rotary_emb = mods["MuseGlimmerTextRotaryEmbedding"](c).to(device)

    if offload_embedding:
        m.embed_tokens = CpuEmbedding(
            load_file(str(model_dir / "embedding.st"), device="cpu"),
            c.rms_norm_eps,
            mods["codec"].unpack,
            target_device=device,
        )
    else:
        m.embed_tokens = _GpuEmbedding(
            load_file(str(model_dir / "embedding.st"), device=device),
            c.rms_norm_eps,
            mods["codec"].unpack,
        )

    if offload_head:
        h_cpu = load_file(str(model_dir / "head.st"), device="cpu")
        m.norm.weight = nn.Parameter(
            h_cpu["model.language_model.norm.weight"].to(device), requires_grad=False
        )
        head = ChunkedHead(
            h_cpu,
            key="lm_head.weight",
            chunk_size=head_chunk_size,
            device=device,
            pin_memory=pin_memory,
            rot_fn=rot_fn,
            linear_fn=linear_fn,
            rot_d_fn=rot_d_fn,
        )
        del h_cpu
    else:
        h_gpu = load_file(str(model_dir / "head.st"), device=device)
        m.norm.weight = nn.Parameter(h_gpu["model.language_model.norm.weight"], requires_grad=False)
        head = _GpuMatrix(h_gpu, "lm_head.weight", rot_fn, linear_fn, rot_d_fn=rot_d_fn)

    scales = load_file(str(model_dir / "scales.st"), device="cpu")
    num_layers = len(m.layers)
    offload_start = num_layers - offload_layers
    layer_cpu_dicts: Dict[int, Dict[str, torch.Tensor]] = {}

    # Pre-group scales once (avoid 52 full dict scans)
    scales_by_layer: List[Dict[str, torch.Tensor]] = [{} for _ in range(num_layers)]
    for k_s, v_s in scales.items():
        idx_s, rest = k_s.split(".", 1)
        scales_by_layer[int(idx_s)][rest] = v_s

    # Read layer-XX.st files in parallel on CPU (overlaps I/O, releases GIL in safetensors)
    def _read_layer_cpu(i: int) -> Dict[str, torch.Tensor]:
        d_cpu = load_file(str(model_dir / f"layer-{i:02}.st"), device="cpu")
        d_cpu.update(scales_by_layer[i])
        return d_cpu

    with ThreadPoolExecutor(max_workers=8) as pool:
        loaded_cpu = list(pool.map(_read_layer_cpu, range(num_layers)))

    for i, b in enumerate(m.layers):
        d_cpu = loaded_cpu[i]
        if i >= offload_start:
            layer_cpu_dicts[i] = d_cpu
        else:
            d_gpu = {k_t: v_t.to(device, non_blocking=False) for k_t, v_t in d_cpu.items()}
            loaded_cpu[i] = None  # release host copy immediately
            for k, l in list(b.named_modules()):
                if isinstance(l, nn.Linear):
                    b.set_submodule(
                        k,
                        _GpuMatrix(
                            d_gpu,
                            k + ".weight",
                            rot_fn,
                            linear_fn,
                            rot_d_fn=rot_d_fn,
                            weight_format=weight_format,
                            use_dp4a=(use_dp4a and fast_kernels),
                        ),
                    )
                elif "layernorm" in k:
                    l.weight = nn.Parameter(d_gpu[k + ".weight"], requires_grad=False)

    streamer = LayerStreamer(
        list(m.layers),
        layer_cpu_dicts,
        device=device,
        pin_memory=pin_memory,
        rot_fn=rot_fn,
        linear_fn=linear_fn,
        rot_d_fn=rot_d_fn,
        use_dp4a=(use_dp4a and fast_kernels),
    )
    return m.eval(), head, streamer


class OptimizedStream:
    """Drop-in replacement for streaming.Stream with LayerStreamer and quantized GlobalKVCache."""

    def __init__(
        self,
        model,
        head,
        streamer: LayerStreamer,
        limit: int,
        mods: dict,
        kv_dtype: str = "fp8",
        kv_chunk_size: int = 4096,
        kv_mode: str = "dense",
        shadow_top_pages: int = 64,
        fast_kernels: bool = True,
        device: str = "cuda",
    ):
        self.model = model
        self.head = head
        self.streamer = streamer
        self.c = model.config
        self.mods = mods
        self.kv_dtype = kv_dtype
        self.kv_chunk_size = kv_chunk_size
        self.kv_mode = kv_mode
        self.shadow_top_pages = int(shadow_top_pages)
        self.fast_kernels = fast_kernels
        self.device = device
        self._shadow_pool = None
        self._apply_rope = mods["apply_rotary_pos_emb"]
        self._flash_fn = mods["fa"].Flash.apply
        if not 1 <= limit <= self.c.max_position_embeddings:
            raise ValueError(f"Sequence limit {limit} exceeds supported {self.c.max_position_embeddings}")
        self.end = int(limit)
        self.local_cache: List[Optional[Tuple[torch.Tensor, torch.Tensor]]] = [None] * len(model.layers)
        self.global_cache: List[Optional[GlobalKVCache]] = [None] * len(model.layers)
        self._pending_tail: Optional[Tuple[torch.Tensor, List[Optional[Tuple[torch.Tensor, torch.Tensor]]], int]] = None
        self.at = 0

    def _ensure_shadow_pool(self):
        if self._shadow_pool is None:
            from f4puli.shadow_kv import ShadowStagingPool

            self._shadow_pool = ShadowStagingPool(
                max_sel_pages=self.shadow_top_pages,
                num_kv_heads=2,
                head_dim=128,
                dtype_mode=self.kv_dtype if self.kv_dtype in ("fp8", "int4") else "fp8",
                device=self.device,
                pin_memory=True,
            )
        return self._shadow_pool

    def _make_shadow_cache(self):
        from f4puli.shadow_kv import ShadowKVCache

        return ShadowKVCache(
            limit=self.end,
            num_kv_heads=2,
            head_dim=128,
            dtype_mode=self.kv_dtype if self.kv_dtype in ("fp8", "int4") else "fp8",
            top_pages=self.shadow_top_pages,
            device=self.device,
            pin_memory=True,
            staging_pool=self._ensure_shadow_pool(),
        )

    def _snapshot_local(self) -> List[Optional[Tuple[torch.Tensor, torch.Tensor]]]:
        return list(self.local_cache)

    def advance(self, ids: torch.Tensor) -> torch.Tensor:
        if ids.ndim != 2 or ids.shape[0] != 1 or not ids.shape[1] or self.at + ids.shape[1] > self.end:
            raise ValueError("Invalid prefill length")
        block = self.c.sliding_window
        if self._pending_tail is not None:
            tail, prior_local, prior_at = self._pending_tail
            self._pending_tail = None
            self.at = prior_at
            ids = torch.cat((tail, ids), dim=1)
            self.local_cache = list(prior_local)
        h = None
        for part in ids.split(block, dim=1):
            partial = part.size(1) < block
            if partial:
                prior_local = self._snapshot_local()
                prior_at = self.at
            h = self._step(part)
            if partial:
                self._pending_tail = (part.clone(), prior_local, prior_at)
        assert h is not None
        return h

    def _step(self, ids: torch.Tensor, *, return_all_hidden: bool = False) -> torch.Tensor:
        m = self.model
        size = ids.size(1)
        assert ids.size(0) == 1 and self.at + size <= self.end
        x = m.embed_tokens(ids)
        position = torch.arange(self.at, self.at + size, device=x.device)[None]
        cos, sin = m.rotary_emb(x, position)
        num_layers = len(m.layers)

        for i, b in enumerate(m.layers):
            next_i = i + 1 if i + 1 < num_layers else None
            with self.streamer.use(i, next_i):
                a = b.self_attn
                h = b.input_layernorm(x)
                q = a.q_proj(h).view(1, size, 32, 128).transpose(1, 2)
                k = a.k_proj(h).view(1, size, 2, 128).transpose(1, 2)
                v = a.v_proj(h).view(1, size, 2, 128)
                q = a.qk_norm(q) * a.qk_scale_factor
                k = a.qk_norm(k)
                if self.c.layer_rope_theta[i]:
                    q, k = self._apply_rope(q, k, cos, sin)
                k = k.transpose(1, 2).contiguous()
                q = q.transpose(1, 2).contiguous()

                if self.c.layer_types[i] == "sliding_attention":
                    win = self.c.sliding_window - 1
                    past = self.local_cache[i]
                    if past is not None:
                        k = torch.cat((past[0], k), dim=1)
                        v = torch.cat((past[1], v), dim=1)
                    self.local_cache[i] = (k[:, -win:].clone(), v[:, -win:].clone())
                    if not self.at and size <= self.c.sliding_window:
                        y = F.scaled_dot_product_attention(
                            q.transpose(1, 2),
                            k.transpose(1, 2),
                            v.transpose(1, 2),
                            is_causal=size > 1,
                            enable_gqa=True,
                            scale=a.scaling,
                        ).transpose(1, 2)
                    else:
                        y = self._flash_fn(q, k, v, win)
                else:
                    gcache = self.global_cache[i]
                    if gcache is None:
                        if self.kv_mode == "shadow":
                            gcache = self._make_shadow_cache()
                        else:
                            gcache = GlobalKVCache(
                                limit=self.end,
                                num_kv_heads=2,
                                head_dim=128,
                                dtype_mode=self.kv_dtype,
                                device=x.device.type if x.device.index is None else str(x.device),
                                chunk_size=self.kv_chunk_size,
                                use_triton=self.fast_kernels,
                            )
                        self.global_cache[i] = gcache
                    if self.kv_mode == "shadow" and size == 1:
                        y = gcache.update_and_attend_decode(q, k, v, pos=self.at, scale=a.scaling)
                    else:
                        gcache.update(self.at, k, v)
                        y = gcache.attend(
                            q,
                            total_len=self.at + size,
                            q_start_pos=self.at,
                            scale=a.scaling,
                            flash_fn=self._flash_fn,
                        )

                y = y.reshape(1, size, -1)
                x = x + b.post_attention_layernorm(a.o_proj(y * torch.sigmoid(a.gate_proj(h))))
                x = x + b.post_feedforward_layernorm(b.mlp(b.pre_feedforward_layernorm(x)))

        self.at += size
        if return_all_hidden:
            return m.norm(x)
        return m.norm(x[:, -1:])

    def prefill_synthetic_global_kv(self, fill_len: int) -> None:
        """Allocate and fill all 13 global KV caches to fill_len for stress benchmarking."""
        for i in range(len(self.model.layers)):
            if self.c.layer_types[i] == "full_attention":
                if self.kv_mode == "shadow":
                    gcache = self._make_shadow_cache()
                else:
                    gcache = GlobalKVCache(
                        limit=self.end,
                        num_kv_heads=2,
                        head_dim=128,
                        dtype_mode=self.kv_dtype,
                        device=self.device,
                        chunk_size=self.kv_chunk_size,
                        use_triton=self.fast_kernels,
                    )
                gcache.fill_synthetic(fill_len, seed=100 + i)
                self.global_cache[i] = gcache
        self.at = fill_len

    @torch.inference_mode()
    def generate(self, ids: torch.Tensor, count: int, chunk: int = 512, *, recover: bool = True, model_dir: Optional[Path] = None):
        st = self.mods["streaming"]
        if count <= 0 or ids.shape[1] + count > self.end or chunk <= 0:
            raise ValueError("Invalid token budget")
        if not ids.numel():
            raise ValueError("Missing generation prompt")
        self.recoveries = []
        self.restarted = False
        spec = None
        self.literal_complete = False
        tok = None
        literal = False
        if recover:
            from tokenizers import Tokenizer

            tok_path = (model_dir or Path(".")).joinpath("tokenizer.json")
            tok = Tokenizer.from_file(str(tok_path))
            prompt = tok.decode(ids[0].tolist(), skip_special_tokens=False)
            user = prompt.rsplit("<|start|>user<|message|>", 1)[-1].split("<|eot|>", 1)[0]
            spec = st.copies(user)
            literal = st.literal_request(user) or bool(spec)

        h = None
        for x in ids.split(chunk, dim=1):
            h = self.advance(x)
        assert h is not None

        if literal or not recover:
            seen = []
            for j in range(count):
                token = int(self.head(h)[0, 0].argmax())
                if token in (200001, 200008):
                    return
                if spec and tok is not None:
                    seen.append(token)
                    self.literal_complete = st.literal_completed(seen, tok, spec)
                yield token
                if self.literal_complete:
                    return
                if j + 1 < count:
                    h = self._step(ids.new_tensor([[token]]))
            return

        anchor = self.at
        saved_local = self._snapshot_local()
        saved_pending = self._pending_tail
        self._restart_state = (anchor, saved_local, saved_pending, h)
        try:
            yield from self._respond(ids, count, False)
        except st.RepetitionError:
            self.restarted = True
            self.at = anchor
            self.local_cache = list(saved_local)
            self._pending_tail = saved_pending
            yield from self._respond(ids, count, True)
        finally:
            del self._restart_state

    def _respond(self, ids: torch.Tensor, count: int, resample: bool):
        st = self.mods["streaming"]
        anchor, saved_local, saved_pending, h = self._restart_state
        ctrl = st.Recovery()
        if resample:
            rng = torch.Generator(device=ids.device).manual_seed(72431)
        y: List[int] = []
        ban: List[int] = []
        transition = False
        while len(y) < count:
            scores = self.head(h)[0, 0]
            if ban:
                scores[ban] = -float("inf")
            if transition:
                token = 200007
            elif resample:
                vals, indices = scores.topk(min(32, scores.numel()))
                probs = (vals.float() / 0.8).softmax(-1)
                token = int(indices[torch.multinomial(probs, 1, generator=rng)[0]])
            else:
                token = int(scores.argmax())
            if token in (200001, 200008):
                break
            y.append(token)
            ban = []
            transition = False
            event = ctrl.feed(token)
            if event is not None:
                self.recoveries.append(ctrl.events[-1])
                n, ban, transition = event
                del y[n:]
                self.at = anchor
                self.local_cache = list(saved_local)
                self._pending_tail = saved_pending
                for part in ids.new_tensor([y]).split(self.c.sliding_window, dim=1):
                    h = self._step(part)
            elif len(y) < count:
                h = self._step(ids.new_tensor([[token]]))
        yield from y


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="Optimized CUDA runner for Loyal-Puli-1.5-30B (Based on Loyal Puli 1.5 by Loyal)"
    )
    ap.add_argument("prompt", nargs="?")
    ap.add_argument("--file", type=Path)
    ap.add_argument("--model-dir", type=Path, default=Path("models/Loyal-Puli-1.5-30B"))
    ap.add_argument("--prefill", type=int, default=512)
    ap.add_argument("--max-tokens", type=int, default=512)
    ap.add_argument("--max-context", type=int, default=None, help="Explicit KV cache cap (never allocates 1M implicitly)")
    ap.add_argument("--strength", choices=["low", "medium", "high", "xhigh"], default="low")
    ap.add_argument("--raw", action="store_true")
    ap.add_argument("--no-recover", action="store_true")
    ap.add_argument("--skip-checksum", action="store_true")

    ap.add_argument("--offload-embedding", dest="offload_embedding", action="store_true", default=True)
    ap.add_argument("--no-offload-embedding", dest="offload_embedding", action="store_false")
    ap.add_argument("--offload-head", dest="offload_head", action="store_true", default=True)
    ap.add_argument("--no-offload-head", dest="offload_head", action="store_false")
    ap.add_argument("--head-chunk-size", type=int, default=32768)
    ap.add_argument("--offload-layers", type=int, default=8)
    ap.add_argument("--kv-dtype", choices=["bf16", "int8", "fp8", "int4", "tq3"], default="fp8")
    ap.add_argument("--kv-mode", choices=["dense", "shadow"], default="dense", help="dense (VRAM) or shadow (RAM KV + Quest VRAM landmarks)")
    ap.add_argument("--shadow-top-pages", type=int, default=64, help="Top-K 64-token pages fetched per global layer in --kv-mode shadow")
    ap.add_argument("--kv-chunk-size", type=int, default=4096)
    ap.add_argument("--no-pin-memory", action="store_true")
    ap.add_argument("--fast-kernels", dest="fast_kernels", action="store_true", default=True)
    ap.add_argument("--no-fast-kernels", dest="fast_kernels", action="store_false")
    ap.add_argument("--weight-format", choices=["base3", "2bit"], default="base3")
    ap.add_argument("--dp4a", dest="use_dp4a", action="store_true", default=True)
    ap.add_argument("--no-dp4a", dest="use_dp4a", action="store_false")
    ap.add_argument("--cuda-graph", dest="cuda_graph", action="store_true", default=True)
    ap.add_argument("--no-cuda-graph", dest="cuda_graph", action="store_false")
    ap.add_argument("--speculative", choices=["none", "ngram"], default="none")
    ap.add_argument("--draft-k", type=int, default=5)
    ap.add_argument("--ngram-max", type=int, default=4)
    ap.add_argument("--vram-budget-gb", type=float, default=7.0)
    ap.add_argument("--memory-plan", action="store_true", help="Print VRAM/RAM estimate and exit")
    ap.add_argument("--benchmark-context", type=int, default=None, help="Synthetic KV stress test length")
    ap.add_argument("--benchmark-prefill", type=int, default=512, help="Real prefill tokens during --benchmark-context")
    ap.add_argument("--benchmark-decode", type=int, default=16, help="Real decode tokens during --benchmark-context")
    ap.add_argument("--emit-token-ids", action="store_true", help="Print generated token IDs to stderr as JSON")
    return ap


@torch.inference_mode()
def main(argv: Optional[List[str]] = None) -> int:
    a = build_parser().parse_args(argv)
    pin_memory = not a.no_pin_memory

    plan_ctx = a.benchmark_context or a.max_context or 131072
    if a.memory_plan:
        plan = compute_memory_plan(
            model_dir=a.model_dir,
            max_context=plan_ctx,
            prefill_chunk=a.prefill,
            offload_embedding=a.offload_embedding,
            offload_head=a.offload_head,
            head_chunk_size=a.head_chunk_size,
            offload_layers=a.offload_layers,
            kv_dtype=a.kv_dtype,
            pin_memory=pin_memory,
            vram_budget_gb=a.vram_budget_gb,
            fast_kernels=a.fast_kernels,
            weight_format=a.weight_format,
        )
        print(format_memory_plan(plan))
        return 0

    if a.benchmark_context is None and (a.prompt is None) == (a.file is None):
        build_parser().error("Supply a prompt, --file, --memory-plan, or --benchmark-context")

    mods = _import_model_modules(a.model_dir)
    if not a.skip_checksum:
        mods["unpack"].check()

    torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    model, head, streamer = load_model(
        a.model_dir,
        mods,
        offload_embedding=a.offload_embedding,
        offload_head=a.offload_head,
        head_chunk_size=a.head_chunk_size,
        offload_layers=a.offload_layers,
        pin_memory=pin_memory,
        fast_kernels=a.fast_kernels,
        weight_format=a.weight_format,
        use_dp4a=a.use_dp4a,
        device="cuda",
    )
    load_s = time.perf_counter() - t0
    print(f"Loaded in {load_s:.2f}s | RSS={_rss_mb():.1f} MiB | alloc={torch.cuda.memory_allocated()/1e9:.3f} GB", file=sys.stderr)

    if a.benchmark_context is not None:
        total_ctx = int(a.benchmark_context)
        n_prefill = min(int(a.benchmark_prefill), total_ctx)
        n_decode = int(a.benchmark_decode)
        fill_len = max(0, total_ctx - n_prefill)
        limit = total_ctx + n_decode
        stream = OptimizedStream(
            model,
            head,
            streamer,
            limit,
            mods,
            kv_dtype=a.kv_dtype,
            kv_chunk_size=a.kv_chunk_size,
            kv_mode=a.kv_mode,
            shadow_top_pages=a.shadow_top_pages,
            fast_kernels=a.fast_kernels,
        )
        if fill_len > 0:
            stream.prefill_synthetic_global_kv(fill_len)
        # Warm/real prefill slice
        syn_ids = torch.full((1, n_prefill), 200, dtype=torch.long, device="cuda")
        torch.cuda.synchronize()
        tp = time.perf_counter()
        h = stream._step(syn_ids)
        torch.cuda.synchronize()
        prefill_s = time.perf_counter() - tp
        # Real decode loop (full/partial CUDA Graph or 14-segment ShadowDecodeGraphRunner)
        use_graph = (
            a.cuda_graph
            and a.fast_kernels
            and a.weight_format == "base3"
            and (a.kv_mode == "shadow" or a.kv_dtype in ("fp8", "int8", "int4", "tq3"))
        )
        if use_graph:
            if a.kv_mode == "shadow":
                from f4puli.cuda_graph import ShadowDecodeGraphRunner

                tok = int(head(h)[0, 0].argmax())
                graph_runner = ShadowDecodeGraphRunner(stream, device="cuda")
            else:
                from f4puli.cuda_graph import DecodeGraphRunner

                tok = int(head(h)[0, 0].argmax())
                graph_runner = DecodeGraphRunner(stream, device="cuda")
            torch.cuda.synchronize()
            td = time.perf_counter()
            for j in range(1, n_decode):
                tok = graph_runner.step(tok, stream.at)
            torch.cuda.synchronize()
            decode_s = time.perf_counter() - td
        else:
            td = time.perf_counter()
            tok = int(head(h)[0, 0].argmax())
            for j in range(1, n_decode):
                h = stream._step(torch.tensor([[tok]], dtype=torch.long, device="cuda"))
                tok = int(head(h)[0, 0].argmax())
            torch.cuda.synchronize()
            decode_s = time.perf_counter() - td
        result = {
            "context_tokens": total_ctx,
            "synthetic_fill_tokens": fill_len,
            "real_prefill_tokens": n_prefill,
            "real_decode_tokens": n_decode,
            "kv_dtype": a.kv_dtype,
            "kv_mode": a.kv_mode,
            "shadow_top_pages": a.shadow_top_pages if a.kv_mode == "shadow" else None,
            "offload_embedding": a.offload_embedding,
            "offload_head": a.offload_head,
            "offload_layers": a.offload_layers,
            "head_chunk_size": a.head_chunk_size,
            "fast_kernels": a.fast_kernels,
            "weight_format": a.weight_format,
            "cuda_graph": use_graph,
            "prefill_tok_s": round(n_prefill / max(prefill_s, 1e-6), 2),
            "decode_tok_s": round(n_decode / max(decode_s, 1e-6), 2),
            "peak_alloc_gb": round(torch.cuda.max_memory_allocated() / 1e9, 3),
            "peak_reserved_gb": round(torch.cuda.max_memory_reserved() / 1e9, 3),
            "rss_mib": round(_rss_mb(), 1),
        }
        print(json.dumps(result, indent=2))
        return 0

    prompt_text = a.file.read_text(encoding="utf-8") if a.file else a.prompt
    t = mods["AutoTokenizer"].from_pretrained(str(a.model_dir), local_files_only=True)
    ids_list = t.apply_chat_template(
        [dict(role="user", content=prompt_text)],
        tokenize=True,
        return_dict=False,
        reasoning_effort=a.strength,
        add_generation_prompt=True,
    )
    ids = torch.tensor([ids_list], device="cuda")

    if a.max_context is not None:
        limit = int(a.max_context)
    else:
        limit = min(ids.shape[1] + a.max_tokens, 131072)

    free = limit - ids.shape[1]
    if free <= 0:
        build_parser().error("The prompt plus template fills --max-context")
    count = min(a.max_tokens, free)

    stream = OptimizedStream(
        model,
        head,
        streamer,
        limit,
        mods,
        kv_dtype=a.kv_dtype,
        kv_chunk_size=a.kv_chunk_size,
        kv_mode=a.kv_mode,
        shadow_top_pages=a.shadow_top_pages,
        fast_kernels=a.fast_kernels,
    )
    tg = time.perf_counter()
    if a.speculative == "ngram":
        use_spec_graph = (
            a.cuda_graph
            and a.fast_kernels
            and a.offload_layers == 0
            and not a.offload_head
            and a.kv_dtype in ("fp8", "int8")
            and a.kv_mode == "dense"
            and a.weight_format == "base3"
            and 1 <= a.draft_k <= 7
        )
        if use_spec_graph:
            from f4puli.speculative import speculative_generate_graph

            tokens, spec_stats = speculative_generate_graph(
                stream, ids, count, a.prefill, draft_k=a.draft_k, ngram_max=a.ngram_max
            )
            dec_tps = (len(tokens) - 1) / max(spec_stats.decode_s, 1e-6)
            pre_tps = ids.shape[1] / max(spec_stats.prefill_s, 1e-6)
            print(
                f"SpeculativeGraph (ngram, k={a.draft_k}): steps={spec_stats.steps} "
                f"proposed={spec_stats.proposed_draft_tokens} accepted={spec_stats.accepted_draft_tokens} "
                f"accept_rate={spec_stats.acceptance_rate*100:.1f}% avg_tok_per_step={spec_stats.avg_tokens_per_step:.2f} "
                f"| prefill={pre_tps:.2f} tok/s ({spec_stats.prefill_s:.2f}s) "
                f"| decode={dec_tps:.2f} tok/s ({spec_stats.decode_s:.2f}s)",
                file=sys.stderr,
            )
        else:
            from f4puli.speculative import speculative_generate

            tokens, spec_stats = speculative_generate(
                stream, ids, count, a.prefill, draft_k=a.draft_k, ngram_max=a.ngram_max
            )
            print(
                f"Speculative (ngram, k={a.draft_k}): steps={spec_stats.steps} "
                f"proposed={spec_stats.proposed_draft_tokens} accepted={spec_stats.accepted_draft_tokens} "
                f"accept_rate={spec_stats.acceptance_rate*100:.1f}% avg_tok_per_step={spec_stats.avg_tokens_per_step:.2f}",
                file=sys.stderr,
            )
    else:
        use_graph_gen = (
            a.cuda_graph
            and a.no_recover
            and a.fast_kernels
            and a.weight_format == "base3"
            and (a.kv_mode == "shadow" or a.kv_dtype in ("fp8", "int8", "int4", "tq3"))
        )
        if use_graph_gen:
            if a.kv_mode == "shadow":
                from f4puli.cuda_graph import ShadowDecodeGraphRunner

                graph_cls = ShadowDecodeGraphRunner
            else:
                from f4puli.cuda_graph import DecodeGraphRunner

                graph_cls = DecodeGraphRunner

            h = None
            for x in ids.split(a.prefill, dim=1):
                h = stream.advance(x)
            assert h is not None
            tokens = []
            tok = int(head(h)[0, 0].argmax())
            if tok not in (200001, 200008):
                tokens.append(tok)
                if len(tokens) < count:
                    graph_runner = graph_cls(stream, device="cuda")
                    while len(tokens) < count:
                        tok = graph_runner.step(tok, stream.at)
                        if tok in (200001, 200008):
                            break
                        tokens.append(tok)
        else:
            tokens = list(
                stream.generate(ids, count, a.prefill, recover=not a.no_recover, model_dir=a.model_dir)
            )
    gen_s = time.perf_counter() - tg

    print(
        f"Input tokens {ids.shape[1]} Finished by {'budget' if len(tokens)==count else 'stop'} | "
        f"Time {gen_s:.2f}s ({len(tokens)/max(gen_s,1e-6):.2f} tok/s incl prefill)",
        file=sys.stderr,
    )
    if a.emit_token_ids:
        print("TOKEN_IDS=" + json.dumps(tokens), file=sys.stderr)
    raw = t.decode(tokens, skip_special_tokens=False)
    if a.raw:
        print(raw)
    else:
        sep = " to=user<|message|>"
        print(raw.split(sep, 1)[1] if sep in raw else "[No final answer within the token limit]")
    print(
        f"Tokens {len(tokens)} Peak PyTorch GPU allocation in GB {round(torch.cuda.max_memory_allocated()/1e9,3)} "
        f"Reserved {round(torch.cuda.max_memory_reserved()/1e9,3)} RSS MiB {round(_rss_mb(),1)}",
        file=sys.stderr,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
