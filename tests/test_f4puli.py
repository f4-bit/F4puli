"""Unit and adversarial GPU tests for f4puli components (no 7 GB weights required)."""

from __future__ import annotations

from pathlib import Path
import sys
import pytest
import torch
from torch import nn
import torch.nn.functional as F

from f4puli.kv_cache import GlobalKVCache
from f4puli.memory_plan import compute_memory_plan, format_memory_plan
from f4puli.offload import ChunkedHead, CpuEmbedding, LayerStreamer

MODEL_DIR = Path(__file__).resolve().parent.parent / "models" / "Loyal-Puli-1.5-30B"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def _require_cuda():
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")


def _ref_global_attention(q, k, v, q_start_pos, scale):
    m, n = q.shape[1], k.shape[1]
    k_pos = torch.arange(n, device=q.device)[None, :]
    q_pos = (q_start_pos + torch.arange(m, device=q.device))[:, None]
    mask = k_pos <= q_pos
    return F.scaled_dot_product_attention(
        q.transpose(1, 2).float(),
        k.transpose(1, 2).float(),
        v.transpose(1, 2).float(),
        attn_mask=mask,
        enable_gqa=True,
        scale=scale,
    ).transpose(1, 2)


# --- memory_plan tests ---

def test_memory_plan_scales_and_bounds():
    if not (MODEL_DIR / "config.json").is_file():
        pytest.skip("model config.json not present")
    p16 = compute_memory_plan(MODEL_DIR, max_context=16384, offload_layers=0, kv_dtype="bf16")
    p256_bf16 = compute_memory_plan(MODEL_DIR, max_context=262144, offload_layers=8, kv_dtype="bf16")
    p256_fp8 = compute_memory_plan(MODEL_DIR, max_context=262144, offload_layers=12, kv_dtype="fp8")

    # 13 global layers * 2 * 1024 * 2 * 128 * 2 = 13 MiB per 1K tokens in BF16
    assert p256_bf16.vram_kv_global == 256 * 13 * 1024 * 1024
    assert p256_fp8.vram_kv_global < p256_bf16.vram_kv_global * 0.55
    assert p16.vram_kv_local == p256_fp8.vram_kv_local
    text = format_memory_plan(p256_fp8)
    assert "TOTAL EST. PEAK VRAM" in text

    with pytest.raises(ValueError):
        compute_memory_plan(MODEL_DIR, max_context=0)
    with pytest.raises(ValueError):
        compute_memory_plan(MODEL_DIR, max_context=16384, kv_dtype="fp4")
    with pytest.raises(ValueError):
        compute_memory_plan(MODEL_DIR, max_context=16384, offload_layers=99)


# --- CpuEmbedding tests ---

def test_cpu_embedding_matches_cuda_exact():
    _require_cuda()
    if str(MODEL_DIR) not in sys.path:
        sys.path.insert(0, str(MODEL_DIR))
    from codec import pack3, unpack

    torch.manual_seed(0)
    vocab, hidden = 64, 128
    raw = torch.randint(0, 8, (vocab, hidden), dtype=torch.uint8)
    q = pack3(raw)
    s = torch.rand((vocab, hidden // 64), dtype=torch.float32) * 0.1
    d_cpu = {
        "model.language_model.embed_tokens.weight.q": q,
        "model.language_model.embed_tokens.weight.s": s,
    }
    emb_cpu = CpuEmbedding(d_cpu, eps=1e-5, unpack_fn=unpack, target_device=DEVICE)
    ids = torch.tensor([[0, 5, 63, 1]], device=DEVICE)
    y_cpu = emb_cpu(ids)

    # Reference directly on CUDA
    d_gpu = {k: v.to(DEVICE) for k, v in d_cpu.items()}
    a = unpack({k: (v[ids.flatten()] if v.ndim > 1 else v) for k, v in d_gpu.items()}, "model.language_model.embed_tokens.weight").float()
    y_gpu = (a * torch.pow(a.square().mean(-1, True) + 1e-5, -0.5)).bfloat16().view(*ids.shape, -1)

    assert y_cpu.device.type == "cuda"
    assert torch.equal(y_cpu, y_gpu)


# --- ChunkedHead tests ---

def test_chunked_head_non_divisible_vocab_parity():
    _require_cuda()
    if str(MODEL_DIR) not in sys.path:
        sys.path.insert(0, str(MODEL_DIR))
    from codec import pack4, rot
    from packed_ops import linear

    torch.manual_seed(42)
    # Non-divisible vocab size (1000 % 300 != 0)
    vocab, k = 1000, 512
    q_raw = torch.randint(0, 16, (vocab, k), dtype=torch.uint8)
    q = pack4(q_raw)
    s = (torch.rand((vocab, k // 64), dtype=torch.float32) * 0.05).bfloat16()
    d = torch.randn((k,), dtype=torch.float32)

    weights_cpu = {"lm_head.weight.q": q, "lm_head.weight.s": s, "lm_head.weight.d": d}
    head = ChunkedHead(weights_cpu, chunk_size=300, device=DEVICE, pin_memory=True, rot_fn=rot, linear_fn=linear)

    x = torch.randn((1, 1, k), device=DEVICE, dtype=torch.bfloat16)
    y_chunked = head(x)

    z = rot(x.float() * d.to(DEVICE).float()).to(x.dtype)
    y_ref = linear(z, q.to(DEVICE), s.to(DEVICE), None, None)

    assert y_chunked.shape == (1, 1, vocab)
    assert torch.allclose(y_chunked, y_ref, atol=1e-3, rtol=1e-3)
    assert int(y_chunked.argmax()) == int(y_ref.argmax())

    # Validate async double-buffering via prefetch_first() across two consecutive passes
    head.prefetch_first()
    y_prefetched_1 = head(x)
    head.prefetch_first()
    y_prefetched_2 = head(x)
    assert head.num_slots == 2
    assert torch.allclose(y_prefetched_1, y_ref, atol=1e-3, rtol=1e-3)
    assert torch.allclose(y_prefetched_2, y_ref, atol=1e-3, rtol=1e-3)


# --- GlobalKVCache tests ---

@pytest.mark.parametrize("dtype_mode", ["bf16", "int8", "fp8", "int4", "tq3"])
def test_global_kv_cache_prefill_decode_and_rewind(dtype_mode):
    _require_cuda()
    torch.manual_seed(7)
    limit = 64
    chunk_size = 13  # intentionally non-divisible
    scale = 1.0 / (128 ** 0.5)
    cache = GlobalKVCache(limit=limit, num_kv_heads=2, head_dim=128, dtype_mode=dtype_mode, device=DEVICE, chunk_size=chunk_size)

    # Prefill 31 tokens (spans multiple chunks, tail partial)
    k1 = torch.randn((1, 31, 2, 128), device=DEVICE, dtype=torch.bfloat16) * 0.5
    v1 = torch.randn((1, 31, 2, 128), device=DEVICE, dtype=torch.bfloat16) * 0.5
    q1 = torch.randn((1, 31, 32, 128), device=DEVICE, dtype=torch.bfloat16) * 0.5
    cache.update(0, k1, v1)
    y1 = cache.attend(q1, total_len=31, q_start_pos=0, scale=scale)
    ref1 = _ref_global_attention(q1, k1, v1, q_start_pos=0, scale=scale)
    rel1 = float((y1.float() - ref1).norm() / ref1.norm())

    # Decode 1 token at position 31
    k2 = torch.randn((1, 1, 2, 128), device=DEVICE, dtype=torch.bfloat16) * 0.5
    v2 = torch.randn((1, 1, 2, 128), device=DEVICE, dtype=torch.bfloat16) * 0.5
    q2 = torch.randn((1, 1, 32, 128), device=DEVICE, dtype=torch.bfloat16) * 0.5
    cache.update(31, k2, v2)
    y2 = cache.attend(q2, total_len=32, q_start_pos=31, scale=scale)
    k_all = torch.cat([k1, k2], dim=1)
    v_all = torch.cat([v1, v2], dim=1)
    ref2 = _ref_global_attention(q2, k_all, v_all, q_start_pos=31, scale=scale)
    rel2 = float((y2.float() - ref2).norm() / ref2.norm())

    # Rewind & overwrite suffix starting at position 20 (simulating Recovery)
    k3 = torch.randn((1, 5, 2, 128), device=DEVICE, dtype=torch.bfloat16) * 0.5
    v3 = torch.randn((1, 5, 2, 128), device=DEVICE, dtype=torch.bfloat16) * 0.5
    q3 = torch.randn((1, 5, 32, 128), device=DEVICE, dtype=torch.bfloat16) * 0.5
    cache.update(20, k3, v3)
    y3 = cache.attend(q3, total_len=25, q_start_pos=20, scale=scale)
    k_rew = torch.cat([k1[:, :20], k3], dim=1)
    v_rew = torch.cat([v1[:, :20], v3], dim=1)
    ref3 = _ref_global_attention(q3, k_rew, v_rew, q_start_pos=20, scale=scale)
    rel3 = float((y3.float() - ref3).norm() / ref3.norm())

    tol = 0.02 if dtype_mode == "bf16" else (0.04 if dtype_mode == "int8" else (0.10 if dtype_mode == "fp8" else (0.15 if dtype_mode == "int4" else 0.30)))
    assert max(rel1, rel2, rel3) < tol, (dtype_mode, rel1, rel2, rel3)

    # Boundary checks
    with pytest.raises(ValueError):
        cache.update(limit - 2, k3, v3)
    with pytest.raises(ValueError):
        cache.attend(q2, total_len=limit + 1, q_start_pos=31, scale=scale)


# --- LayerStreamer tests ---

class _DummyLayer(nn.Module):
    def __init__(self, k=512):
        super().__init__()
        self.proj = nn.Linear(k, 64, bias=False)
        self.input_layernorm = nn.RMSNorm(k)


def test_layer_streamer_odd_and_zero_offload():
    _require_cuda()
    if str(MODEL_DIR) not in sys.path:
        sys.path.insert(0, str(MODEL_DIR))
    from codec import pack4, rot
    from packed_ops import linear

    torch.manual_seed(11)
    k, m = 512, 64
    layers = [_DummyLayer(k) for _ in range(3)]
    cpu_dicts = {}
    for i in range(3):
        cpu_dicts[i] = {
            "proj.weight.q": pack4(torch.randint(0, 16, (m, k), dtype=torch.uint8)),
            "proj.weight.s": (torch.rand((m, k // 64), dtype=torch.float32) * 0.05).bfloat16(),
            "proj.weight.d": torch.randn((k,), dtype=torch.float32),
            "input_layernorm.weight": torch.ones((k,), dtype=torch.bfloat16),
        }

    # Test odd number of offloaded layers (3) across two sequential passes
    streamer = LayerStreamer(layers, cpu_dicts, device=DEVICE, pin_memory=True, rot_fn=rot, linear_fn=linear)
    x = torch.randn((1, 1, k), device=DEVICE, dtype=torch.bfloat16)

    for _ in range(2):
        outs = []
        for i, layer in enumerate(layers):
            nxt = i + 1 if i + 1 < len(layers) else None
            with streamer.use(i, nxt):
                h = layer.input_layernorm(x)
                outs.append(layer.proj(h).clone())
        # Reference direct computation
        for i, out in enumerate(outs):
            d = cpu_dicts[i]
            z = rot(x.float() * d["proj.weight.d"].to(DEVICE).float()).to(x.dtype)
            # input_layernorm with ones weight
            h_ref = F.rms_norm(x, (k,), d["input_layernorm.weight"].to(DEVICE))
            z = rot(h_ref.float() * d["proj.weight.d"].to(DEVICE).float()).to(x.dtype)
            ref = linear(z, d["proj.weight.q"].to(DEVICE), d["proj.weight.s"].to(DEVICE), None, None)
            assert torch.allclose(out, ref, atol=1e-3, rtol=1e-3)

    # Test N=0 no-op
    noop = LayerStreamer([], {}, device=DEVICE)
    assert not noop.is_offloaded(0)
    with noop.use(0, None):
        pass


# --- fast_ops tests ---

def test_magic_multiplier_base3_exact_all_bytes():
    for b in range(243):
        for p in range(5):
            if p == 0:
                d = b
            elif p == 1:
                d = (b * 171) >> 9
            elif p == 2:
                d = (b * 57) >> 9
            elif p == 3:
                d = (b * 19) >> 9
            else:
                d = (b * 810) >> 16
            z = d - 3 * ((d * 171) >> 9) - 1
            ref = ((b // (3 ** p)) % 3) - 1
            assert z == ref, f"Mismatch at b={b}, p={p}: got {z}, expected {ref}"


@pytest.mark.parametrize("M,K", [(19968, 6656), (4096, 6656), (130, 512)])
def test_fast_linear_ternary_decode_parity(M, K):
    _require_cuda()
    if str(MODEL_DIR) not in sys.path:
        sys.path.insert(0, str(MODEL_DIR))
    from packed_ops import linear as orig_linear
    from f4puli.fast_ops import fast_linear

    torch.manual_seed(123)
    x = torch.randn((1, 1, K), device=DEVICE, dtype=torch.bfloat16)
    q = torch.randint(0, 243, ((M * K + 4) // 5,), device=DEVICE, dtype=torch.uint8)
    s = torch.randint(100, 150, (M, K // 128), device=DEVICE, dtype=torch.uint8)
    g = torch.randint(0, 256, (M, K // 64), device=DEVICE, dtype=torch.uint8)
    r = torch.ones((M,), device=DEVICE, dtype=torch.float32) * 0.01

    ref = orig_linear(x, q, s, g, r)
    out = fast_linear(x, q, s, g, r)
    assert out.shape == ref.shape
    # BF16 has 7 mantissa bits (~0.0039 ULP at magnitude 0.5-1.0); 2e-3 checks <=1 ULP rounding diff
    assert torch.allclose(out, ref, atol=2e-3, rtol=2e-3), float((out.float() - ref.float()).abs().max())


def test_fast_linear_ternary_prefill_chunked_and_quad():
    _require_cuda()
    if str(MODEL_DIR) not in sys.path:
        sys.path.insert(0, str(MODEL_DIR))
    from packed_ops import linear as orig_linear
    from f4puli.fast_ops import fast_linear

    torch.manual_seed(321)
    # Ternary prefill with non-divisible M=4100 vs row_chunk=2048
    M, K, S = 4100, 512, 17
    x = torch.randn((1, S, K), device=DEVICE, dtype=torch.bfloat16)
    q = torch.randint(0, 243, ((M * K + 4) // 5,), device=DEVICE, dtype=torch.uint8)
    s = torch.randint(100, 150, (M, K // 128), device=DEVICE, dtype=torch.uint8)
    g = torch.randint(0, 256, (M, K // 64), device=DEVICE, dtype=torch.uint8)
    r = torch.ones((M,), device=DEVICE, dtype=torch.float32) * 0.01

    ref = orig_linear(x, q, s, g, r)
    out = fast_linear(x, q, s, g, r, row_chunk=2048)
    assert torch.allclose(out, ref, atol=1e-3, rtol=1e-3)

    # 4-bit decode & prefill
    M4, K4 = 1000, 512
    q4 = torch.randint(0, 256, (M4, K4 // 2), device=DEVICE, dtype=torch.uint8)
    s4 = (torch.rand((M4, K4 // 64), device=DEVICE, dtype=torch.float32) * 0.05).bfloat16()
    xd = torch.randn((1, 1, K4), device=DEVICE, dtype=torch.bfloat16)
    assert torch.allclose(fast_linear(xd, q4, s4, None, None), orig_linear(xd, q4, s4, None, None), atol=1e-3, rtol=1e-3)
    xp = torch.randn((1, 11, K4), device=DEVICE, dtype=torch.bfloat16)
    assert torch.allclose(fast_linear(xp, q4, s4, None, None, row_chunk=300), orig_linear(xp, q4, s4, None, None), atol=1e-3, rtol=1e-3)


# --- flash_kv Triton tests ---

@pytest.mark.parametrize("dtype_mode", ["int8", "fp8"])
@pytest.mark.parametrize("total_len", [1, 37, 4097])
def test_flash_kv_decode_matches_reference(dtype_mode, total_len):
    _require_cuda()
    from f4puli.flash_kv import flash_kv_attend

    torch.manual_seed(99)
    scale = 1.0 / (128 ** 0.5)
    cache = GlobalKVCache(limit=total_len, dtype_mode=dtype_mode, device=DEVICE, use_triton=False)
    cache.fill_synthetic(total_len, seed=42)
    q = torch.randn((1, 1, 32, 128), device=DEVICE, dtype=torch.bfloat16) * 0.5

    ref = cache.attend(q, total_len=total_len, q_start_pos=total_len - 1, scale=scale)
    out = flash_kv_attend(q, cache.k, cache.k_scale, cache.v, cache.v_scale, total_len=total_len, q_start_pos=total_len - 1, scale=scale)
    rel = float((out.float() - ref.float()).norm() / ref.float().norm().clamp_min(1e-6))
    assert rel < 0.015, (dtype_mode, total_len, rel)


@pytest.mark.parametrize("dtype_mode", ["int8", "fp8"])
@pytest.mark.parametrize("q_len,q_start_pos", [(17, 0), (65, 100)])
def test_flash_kv_prefill_causal_offset(dtype_mode, q_len, q_start_pos):
    _require_cuda()
    from f4puli.flash_kv import flash_kv_attend

    torch.manual_seed(77)
    total_len = q_start_pos + q_len
    scale = 1.0 / (128 ** 0.5)
    cache = GlobalKVCache(limit=total_len, dtype_mode=dtype_mode, device=DEVICE, use_triton=False)
    cache.fill_synthetic(total_len, seed=7)
    q = torch.randn((1, q_len, 32, 128), device=DEVICE, dtype=torch.bfloat16) * 0.5

    ref = cache.attend(q, total_len=total_len, q_start_pos=q_start_pos, scale=scale)
    out = flash_kv_attend(q, cache.k, cache.k_scale, cache.v, cache.v_scale, total_len=total_len, q_start_pos=q_start_pos, scale=scale)
    rel = float((out.float() - ref.float()).norm() / ref.float().norm().clamp_min(1e-6))
    assert rel < 0.015, (dtype_mode, q_len, q_start_pos, rel)


# --- NVRTC CUDA C++ kernels tests ---

def test_cuda_fused_rot_d_512_exact():
    _require_cuda()
    if str(MODEL_DIR) not in sys.path:
        sys.path.insert(0, str(MODEL_DIR))
    from codec import rot
    from f4puli.cuda_kernels import cuda_fused_rot_d_512, cuda_kernels_available

    if not cuda_kernels_available():
        pytest.skip("NVRTC CUDA kernels unavailable")
    torch.manual_seed(55)
    for seq in (1, 17):
        x = torch.randn((1, seq, 6656), device=DEVICE, dtype=torch.bfloat16)
        d = torch.randn((6656,), device=DEVICE, dtype=torch.float32)
        ref = rot(x.float() * d).to(torch.bfloat16)
        out = cuda_fused_rot_d_512(x, d)
        assert out.shape == ref.shape
        assert torch.allclose(out, ref, atol=1e-2, rtol=1e-2)
        assert float((out.float() - ref.float()).abs().max()) <= 0.016


def test_cuda_ternary_and_quad_gemv_parity():
    _require_cuda()
    if str(MODEL_DIR) not in sys.path:
        sys.path.insert(0, str(MODEL_DIR))
    from packed_ops import linear as orig_linear
    from f4puli.cuda_kernels import cuda_kernels_available, cuda_quad_gemv, cuda_ternary_gemv

    if not cuda_kernels_available():
        pytest.skip("NVRTC CUDA kernels unavailable")
    torch.manual_seed(66)
    M, K = 19968, 6656
    x = torch.randn((1, 1, K), device=DEVICE, dtype=torch.bfloat16)
    q = torch.randint(0, 243, ((M * K + 4) // 5,), device=DEVICE, dtype=torch.uint8)
    s = torch.randint(100, 150, (M, K // 128), device=DEVICE, dtype=torch.uint8)
    g = torch.randint(0, 256, (M, K // 64), device=DEVICE, dtype=torch.uint8)
    r = torch.ones((M,), device=DEVICE, dtype=torch.float32) * 0.01
    ref_t = orig_linear(x, q, s, g, r)
    out_t = cuda_ternary_gemv(x, q, s, g, r)
    assert torch.allclose(out_t, ref_t, atol=2e-3, rtol=2e-3)

    MH = 1000
    qh = torch.randint(0, 256, (MH, K // 2), device=DEVICE, dtype=torch.uint8)
    sh = (torch.rand((MH, K // 64), device=DEVICE, dtype=torch.float32) * 0.05).bfloat16()
    ref_q = orig_linear(x, qh, sh, None, None)
    out_q = cuda_quad_gemv(x, qh, sh)
    assert torch.allclose(out_q, ref_q, atol=2e-2, rtol=2e-2)

    # Regression REG-001: real checkpoint uses float16 for r, s (quad), and d
    r_f16 = r.half()
    assert torch.allclose(cuda_ternary_gemv(x, q, s, g, r_f16), orig_linear(x, q, s, g, r_f16), atol=2e-3, rtol=2e-3)
    sh_f16 = sh.half()
    assert torch.allclose(cuda_quad_gemv(x, qh, sh_f16), orig_linear(x, qh, sh_f16, None, None), atol=2e-2, rtol=2e-2)
    from f4puli.cuda_kernels import cuda_fused_rot_d_512
    from codec import rot
    d_f16 = torch.randn((K,), device=DEVICE, dtype=torch.float16)
    assert torch.allclose(cuda_fused_rot_d_512(x, d_f16), rot(x.float() * d_f16.float()).to(torch.bfloat16), atol=1e-2, rtol=1e-2)


def test_cuda_ternary_2bit_repack_and_gemv_parity():
    _require_cuda()
    if str(MODEL_DIR) not in sys.path:
        sys.path.insert(0, str(MODEL_DIR))
    from packed_ops import linear as orig_linear
    from f4puli.cuda_kernels import cuda_kernels_available, cuda_ternary_2bit_gemv, repack_ternary_to_2bit

    if not cuda_kernels_available():
        pytest.skip("NVRTC CUDA kernels unavailable")
    torch.manual_seed(88)
    M, K = 4096, 6656
    x = torch.randn((1, 1, K), device=DEVICE, dtype=torch.bfloat16)
    q = torch.randint(0, 243, ((M * K + 4) // 5,), device=DEVICE, dtype=torch.uint8)
    s = torch.randint(100, 150, (M, K // 128), device=DEVICE, dtype=torch.uint8)
    g = torch.randint(0, 256, (M, K // 64), device=DEVICE, dtype=torch.uint8)
    r = (torch.ones((M,), device=DEVICE, dtype=torch.float32) * 0.01).half()

    q2 = repack_ternary_to_2bit(q, M, K)
    ref = orig_linear(x, q, s, g, r)
    out = cuda_ternary_2bit_gemv(x, q2, s, g, r)
    rel = float((out.float() - ref.float()).norm() / ref.float().norm().clamp_min(1e-6))
    assert rel < 1e-3, rel


def test_speculative_ngram_drafter_and_lossless_verify():
    from f4puli.speculative import PromptLookupDrafter, speculative_generate

    drafter = PromptLookupDrafter(ngram_max=4, ngram_min=2, draft_k=4)
    hist = [10, 20, 30, 40, 50, 60, 70, 10, 20, 30]
    assert drafter.propose(hist) == [40, 50, 60, 70]
    assert drafter.propose([1, 2]) == []

    # Deterministic mock stream where greedy target is a periodic sequence over prompt tokens
    seq = [10, 20, 30, 40, 50, 60, 70, 80]

    class _MockStream:
        def __init__(self):
            self.end = 100
            self.at = 0
            self.local_cache = []
            self._pending_tail = None

        def _snapshot_local(self):
            return list(self.local_cache)

        def advance(self, ids):
            self.at += ids.shape[1]
            return torch.tensor([[[self.at]]], dtype=torch.long)

        def _step(self, ids, *, return_all_hidden=False):
            start = self.at
            sz = ids.shape[1]
            self.at += sz
            hs = torch.arange(start + 1, start + sz + 1, dtype=torch.long).view(1, sz, 1)
            return hs if return_all_hidden else hs[:, -1:]

        def head(self, h):
            # Returns logits [1, seq, 100] with argmax determined solely by position
            bsz, slen, _ = h.shape
            logits = torch.full((bsz, slen, 100), -10.0)
            for j in range(slen):
                pos = int(h[0, j, 0].item())
                tok = seq[pos % len(seq)]
                logits[0, j, tok] = 10.0
            return logits

    prompt = torch.tensor([[10, 20, 30, 40, 50, 60, 70, 80]], dtype=torch.long)
    ms_spec = _MockStream()
    spec_toks, stats = speculative_generate(ms_spec, prompt, count=20, draft_k=4, ngram_max=3)

    # Compare against pure greedy reference on same mock
    ms_ref = _MockStream()
    h = ms_ref.advance(prompt)
    ref_toks = []
    for j in range(20):
        tok = int(ms_ref.head(h)[0, 0].argmax())
        ref_toks.append(tok)
        if j + 1 < 20:
            h = ms_ref._step(torch.tensor([[tok]]))

    assert spec_toks == ref_toks
    assert stats.accepted_draft_tokens > 0
    assert stats.avg_tokens_per_step > 1.0


def test_cuda_2bit_dp4a_gemv_and_prefill_parity():
    _require_cuda()
    if str(MODEL_DIR) not in sys.path:
        sys.path.insert(0, str(MODEL_DIR))
    from codec import rot
    from packed_ops import linear as orig_linear
    from f4puli.cuda_kernels import (
        cuda_fused_rot_d_512_q16,
        cuda_kernels_available,
        cuda_ternary_2bit_dp4a_gemv,
        cuda_ternary_2bit_prefill,
        repack_ternary_to_2bit,
    )

    if not cuda_kernels_available():
        pytest.skip("NVRTC CUDA kernels unavailable")
    torch.manual_seed(2026)
    M, K = 4096, 6656
    x = torch.randn((1, 1, K), device=DEVICE, dtype=torch.bfloat16)
    d = torch.randn((K,), device=DEVICE, dtype=torch.float16)
    q = torch.randint(0, 243, ((M * K + 4) // 5,), device=DEVICE, dtype=torch.uint8)
    s = torch.randint(100, 150, (M, K // 128), device=DEVICE, dtype=torch.uint8)
    g = torch.randint(0, 256, (M, K // 64), device=DEVICE, dtype=torch.uint8)
    r = (torch.ones((M,), device=DEVICE, dtype=torch.float32) * 0.01).half()

    q2 = repack_ternary_to_2bit(q, M, K)
    z_ref = rot(x.float() * d.float()).to(torch.bfloat16)
    ref_dec = orig_linear(z_ref, q, s, g, r)
    xq, xs, xsum = cuda_fused_rot_d_512_q16(x, d)
    out_dec = cuda_ternary_2bit_dp4a_gemv(xq, xs, xsum, q2, s, g, r)
    rel_dec = float((out_dec.float() - ref_dec.float()).norm() / ref_dec.float().norm().clamp_min(1e-6))
    assert rel_dec < 0.02, rel_dec

    # Prefill chunked 2-bit
    xp = torch.randn((1, 13, K), device=DEVICE, dtype=torch.bfloat16)
    zp = rot(xp.float() * d.float()).to(torch.bfloat16)
    ref_pre = orig_linear(zp, q, s, g, r)
    out_pre = cuda_ternary_2bit_prefill(zp, q2, s, g, r, row_chunk=2048)
    rel_pre = float((out_pre.float() - ref_pre.float()).norm() / ref_pre.float().norm().clamp_min(1e-6))
    assert rel_pre < 1e-3, rel_pre


def test_cuda_base3_dp4a_gemv_parity():
    _require_cuda()
    if str(MODEL_DIR) not in sys.path:
        sys.path.insert(0, str(MODEL_DIR))
    from codec import rot
    from packed_ops import linear as orig_linear
    from f4puli.cuda_kernels import (
        cuda_fused_rot_d_512_q16,
        cuda_kernels_available,
        cuda_ternary_base3_dp4a_gemv,
    )

    if not cuda_kernels_available():
        pytest.skip("NVRTC CUDA kernels unavailable")
    torch.manual_seed(777)
    for M, K in ((19968, 6656), (6656, 19968), (4096, 6656)):
        x = torch.randn((1, 1, K), device=DEVICE, dtype=torch.bfloat16)
        d = torch.randn((K,), device=DEVICE, dtype=torch.float16)
        q = torch.randint(0, 243, ((M * K + 4) // 5,), device=DEVICE, dtype=torch.uint8)
        s = torch.randint(100, 150, (M, K // 128), device=DEVICE, dtype=torch.uint8)
        g = torch.randint(0, 256, (M, K // 64), device=DEVICE, dtype=torch.uint8)
        r = (torch.ones((M,), device=DEVICE, dtype=torch.float32) * 0.01).half()

        z_ref = rot(x.float() * d.float()).to(torch.bfloat16)
        ref = orig_linear(z_ref, q, s, g, r)
        xq, xs, xsum = cuda_fused_rot_d_512_q16(x, d)
        out = cuda_ternary_base3_dp4a_gemv(xq, xs, xsum, q, s, g, r, warps_per_block=8)
        rel = float((out.float() - ref.float()).norm() / ref.float().norm().clamp_min(1e-6))
        assert rel < 0.015, (M, K, rel)


# --- LocalRingKVCache & CUDA Graph dynamic KV tests ---

def test_local_ring_kv_matches_reference_before_and_after_wrap():
    _require_cuda()
    from f4puli.local_kv import LocalRingKVCache

    torch.manual_seed(404)
    window = 64  # small window to exercise wrap-around cleanly
    scale = 1.0 / (128 ** 0.5)
    rc = LocalRingKVCache(window=window, num_kv_heads=2, head_dim=128, device=DEVICE)

    hist_k, hist_v = [], []
    pos_buf = torch.zeros((1,), dtype=torch.int32, device=DEVICE)

    for pos in range(window + 25):
        k = torch.randn((1, 1, 2, 128), device=DEVICE, dtype=torch.bfloat16) * 0.5
        v = torch.randn((1, 1, 2, 128), device=DEVICE, dtype=torch.bfloat16) * 0.5
        hist_k.append(k)
        hist_v.append(v)
        pos_buf.fill_(pos)
        rc.write_decode_dyn(pos_buf, k, v)

        if pos in (0, 5, window - 1, window, window + 24):
            q = torch.randn((1, 1, 32, 128), device=DEVICE, dtype=torch.bfloat16) * 0.5
            out = rc.attend_decode_dyn(q, pos_buf, scale=scale)
            k_cat = torch.cat(hist_k[-window:], dim=1)
            v_cat = torch.cat(hist_v[-window:], dim=1)
            ref = F.scaled_dot_product_attention(
                q.transpose(1, 2).float(),
                k_cat.transpose(1, 2).float(),
                v_cat.transpose(1, 2).float(),
                enable_gqa=True,
                scale=scale,
            ).transpose(1, 2)
            rel = float((out.float() - ref).norm() / ref.norm().clamp_min(1e-6))
            assert rel < 0.015, (pos, rel)

    # Regression REG-002: sync_from_linear must mutate k_buf/v_buf in-place (not copy of advanced index)
    rc2 = LocalRingKVCache(window=window, num_kv_heads=2, head_dim=128, device=DEVICE)
    k_lin = torch.cat(hist_k[-window:], dim=1)
    v_lin = torch.cat(hist_v[-window:], dim=1)
    rc2.sync_from_linear(k_lin, v_lin, next_pos=window + 25)
    pos_buf.fill_(window + 24)
    q_chk = torch.randn((1, 1, 32, 128), device=DEVICE, dtype=torch.bfloat16) * 0.5
    out_orig = rc.attend_decode_dyn(q_chk, pos_buf, scale=scale)
    out_sync = rc2.attend_decode_dyn(q_chk, pos_buf, scale=scale)
    assert torch.allclose(out_sync, out_orig, atol=1e-3, rtol=1e-3)


@pytest.mark.parametrize("dtype_mode", ["fp8", "int8", "int4", "tq3"])
def test_global_kv_dyn_write_and_attend_cuda_graph(dtype_mode):
    _require_cuda()
    torch.manual_seed(505)
    limit = 128
    scale = 1.0 / (128 ** 0.5)
    gc = GlobalKVCache(limit=limit, dtype_mode=dtype_mode, device=DEVICE, use_triton=True)
    gc.fill_synthetic(10, seed=1)

    q_buf = torch.randn((1, 1, 32, 128), device=DEVICE, dtype=torch.bfloat16) * 0.5
    k_buf = torch.randn((1, 1, 2, 128), device=DEVICE, dtype=torch.bfloat16) * 0.5
    v_buf = torch.randn((1, 1, 2, 128), device=DEVICE, dtype=torch.bfloat16) * 0.5
    pos_buf = torch.tensor([10], dtype=torch.int32, device=DEVICE)
    out_buf = torch.empty_like(q_buf)
    om = torch.empty((2, 4, 16), dtype=torch.float32, device=DEVICE)
    ol = torch.empty((2, 4, 16), dtype=torch.float32, device=DEVICE)
    oa = torch.empty((2, 4, 16, 128), dtype=torch.float32, device=DEVICE)

    # Warmup on side stream
    side = torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side):
        gc.update_decode_dyn(pos_buf, k_buf, v_buf)
        gc.attend_decode_dyn(q_buf, pos_buf, scale=scale, num_splits=4, out_m=om, out_l=ol, out_acc=oa, out=out_buf)
    torch.cuda.current_stream().wait_stream(side)

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        gc.update_decode_dyn(pos_buf, k_buf, v_buf)
        gc.attend_decode_dyn(q_buf, pos_buf, scale=scale, num_splits=4, out_m=om, out_l=ol, out_acc=oa, out=out_buf)

    for pos in (10, 11, 12):
        kn = torch.randn((1, 1, 2, 128), device=DEVICE, dtype=torch.bfloat16) * 0.5
        vn = torch.randn((1, 1, 2, 128), device=DEVICE, dtype=torch.bfloat16) * 0.5
        qn = torch.randn((1, 1, 32, 128), device=DEVICE, dtype=torch.bfloat16) * 0.5
        k_buf.copy_(kn)
        v_buf.copy_(vn)
        q_buf.copy_(qn)
        pos_buf.fill_(pos)
        graph.replay()
        ref = gc.attend(qn, total_len=pos + 1, q_start_pos=pos, scale=scale)
        rel = float((out_buf.float() - ref.float()).norm() / ref.float().norm().clamp_min(1e-6))
        assert rel < 0.015, (dtype_mode, pos, rel)


# --- ShadowKVCache (Quest + CPU FP8 KV) tests ---

def test_shadow_kv_short_context_exact_fp8_parity():
    _require_cuda()
    from f4puli.shadow_kv import PAGE_SIZE, ShadowKVCache

    torch.manual_seed(606)
    limit = 256
    scale = 1.0 / (128 ** 0.5)
    dense = GlobalKVCache(limit=limit, dtype_mode="fp8", device=DEVICE, use_triton=True)
    shadow = ShadowKVCache(limit=limit, top_pages=8, device=DEVICE, pin_memory=True)

    # Prefill 100 tokens (spans page 0 + partial page 1)
    k1 = torch.randn((1, 100, 2, 128), device=DEVICE, dtype=torch.bfloat16) * 0.5
    v1 = torch.randn((1, 100, 2, 128), device=DEVICE, dtype=torch.bfloat16) * 0.5
    q1 = torch.randn((1, 100, 32, 128), device=DEVICE, dtype=torch.bfloat16) * 0.5
    dense.update(0, k1, v1)
    shadow.update(0, k1, v1)

    y_ref = dense.attend(q1, total_len=100, q_start_pos=0, scale=scale)
    y_sh = shadow.attend(q1, total_len=100, q_start_pos=0, scale=scale)
    rel_pre = float((y_sh.float() - y_ref.float()).norm() / y_ref.float().norm().clamp_min(1e-6))
    assert rel_pre < 1e-3, rel_pre

    # Decode across page boundary (100 -> 132, crossing PAGE_SIZE=64 at 127 -> 128!)
    for pos in range(100, 2 * PAGE_SIZE + 5):
        kn = torch.randn((1, 1, 2, 128), device=DEVICE, dtype=torch.bfloat16) * 0.5
        vn = torch.randn((1, 1, 2, 128), device=DEVICE, dtype=torch.bfloat16) * 0.5
        qn = torch.randn((1, 1, 32, 128), device=DEVICE, dtype=torch.bfloat16) * 0.5
        dense.update(pos, kn, vn)
        yd = dense.attend(qn, total_len=pos + 1, q_start_pos=pos, scale=scale)
        ys = shadow.update_and_attend_decode(qn, kn, vn, pos=pos, scale=scale)
        if pos in (100, 127, 128, 132):
            rel = float((ys.float() - yd.float()).norm() / yd.float().norm().clamp_min(1e-6))
            assert rel < 1e-3, (pos, rel)


def test_shadow_kv_needle_in_haystack_retrieval():
    _require_cuda()
    from f4puli.shadow_kv import PAGE_SIZE, ShadowKVCache

    torch.manual_seed(707)
    total_len = 8192  # 128 pages of 64 tokens
    needle_pos = 37 * PAGE_SIZE + 11  # page 37
    scale = 1.0 / (128 ** 0.5)

    shadow = ShadowKVCache(limit=total_len + 16, top_pages=8, sink_pages=1, recent_pages=1, device=DEVICE, pin_memory=True)
    dense_bf16 = GlobalKVCache(limit=total_len + 16, dtype_mode="bf16", device=DEVICE, use_triton=False)

    k_all = torch.randn((1, total_len, 2, 128), device=DEVICE, dtype=torch.bfloat16) * 0.1
    v_all = torch.randn((1, total_len, 2, 128), device=DEVICE, dtype=torch.bfloat16) * 0.1
    q_dir = F.normalize(torch.randn((128,), device=DEVICE, dtype=torch.float32), dim=0).to(torch.bfloat16)
    # Use realistic strong logit (160 / sqrt(128) ~= 14.1 -> exp(14.1) >> 8192 noise tokens)
    k_all[0, needle_pos, 0] = q_dir * 160.0
    k_all[0, needle_pos, 1] = q_dir * 160.0
    v_all[0, needle_pos, 0] = 3.0
    v_all[0, needle_pos, 1] = -3.0

    shadow.update(0, k_all, v_all)
    dense_bf16.update(0, k_all, v_all)

    qn = q_dir.view(1, 1, 1, 128).expand(1, 1, 32, 128).contiguous()
    kn = torch.zeros((1, 1, 2, 128), device=DEVICE, dtype=torch.bfloat16)
    vn = torch.zeros((1, 1, 2, 128), device=DEVICE, dtype=torch.bfloat16)
    dense_bf16.update(total_len, kn, vn)

    sel = shadow._select_pages(qn, num_full_pages=total_len // PAGE_SIZE)
    assert 37 in sel.tolist(), f"Needle page 37 not selected: {sel.tolist()}"

    ys = shadow.update_and_attend_decode(qn, kn, vn, pos=total_len, scale=scale)
    yref = dense_bf16.attend(qn, total_len=total_len + 1, q_start_pos=total_len, scale=scale)
    rel = float((ys.float() - yref.float()).norm() / yref.float().norm().clamp_min(1e-6))
    assert rel < 0.05, rel


def test_cuda_base3_dp4a_smallb_parity():
    _require_cuda()
    if str(MODEL_DIR) not in sys.path:
        sys.path.insert(0, str(MODEL_DIR))
    from codec import rot
    from packed_ops import linear as orig_linear
    from f4puli.cuda_kernels import (
        cuda_fused_rot_d_512_q16,
        cuda_kernels_available,
        cuda_ternary_base3_dp4a_smallb,
    )

    if not cuda_kernels_available():
        pytest.skip("NVRTC CUDA kernels unavailable")
    torch.manual_seed(909)
    for M, K in ((19968, 6656), (6656, 19968), (4096, 6656)):
        q = torch.randint(0, 243, ((M * K + 4) // 5,), device=DEVICE, dtype=torch.uint8)
        s = torch.randint(100, 150, (M, K // 128), device=DEVICE, dtype=torch.uint8)
        g = torch.randint(0, 256, (M, K // 64), device=DEVICE, dtype=torch.uint8)
        r = (torch.ones((M,), device=DEVICE, dtype=torch.float32) * 0.01).half()
        d = torch.randn((K,), device=DEVICE, dtype=torch.float16)
        for B in (2, 4, 6):
            x = torch.randn((1, B, K), device=DEVICE, dtype=torch.bfloat16)
            z_ref = rot(x.float() * d.float()).to(torch.bfloat16)
            ref = orig_linear(z_ref, q, s, g, r)
            xq, xs, xsum = cuda_fused_rot_d_512_q16(x, d)
            out = cuda_ternary_base3_dp4a_smallb(xq, xs, xsum, q, s, g, r, batch_size=B, warps_per_block=8)
            rel = float((out.float() - ref.float()).norm() / ref.float().norm().clamp_min(1e-6))
            assert rel < 0.015, (M, K, B, rel)


def test_local_ring_kv_batch_dyn_before_and_after_wrap():
    _require_cuda()
    from f4puli.local_kv import LocalRingKVCache

    torch.manual_seed(1111)
    window = 64
    b_sz = 6
    scale = 1.0 / (128 ** 0.5)
    rc = LocalRingKVCache(window=window, num_kv_heads=2, head_dim=128, device=DEVICE, extra_slots=b_sz)
    pos_buf = torch.zeros((1,), dtype=torch.int32, device=DEVICE)
    out_buf = torch.empty((1, b_sz, 32, 128), dtype=torch.bfloat16, device=DEVICE)

    hist_k, hist_v = [], []
    pos = 0
    while pos < window + 24:
        kb = torch.randn((1, b_sz, 2, 128), device=DEVICE, dtype=torch.bfloat16) * 0.5
        vb = torch.randn((1, b_sz, 2, 128), device=DEVICE, dtype=torch.bfloat16) * 0.5
        qb = torch.randn((1, b_sz, 32, 128), device=DEVICE, dtype=torch.bfloat16) * 0.5
        hist_k.append(kb)
        hist_v.append(vb)
        pos_buf.fill_(pos)
        rc.write_batch_dyn(pos_buf, kb, vb)
        rc.attend_batch_dyn(qb, pos_buf, scale=scale, out=out_buf)

        if pos in (0, 6, 54, 60, 66, 78):
            k_all = torch.cat(hist_k, dim=1)
            v_all = torch.cat(hist_v, dim=1)
            for t in range(b_sz):
                p_cur = pos + t
                k_sl = k_all[:, max(0, p_cur + 1 - window) : p_cur + 1]
                v_sl = v_all[:, max(0, p_cur + 1 - window) : p_cur + 1]
                ref = F.scaled_dot_product_attention(
                    qb[:, t : t + 1].transpose(1, 2).float(),
                    k_sl.transpose(1, 2).float(),
                    v_sl.transpose(1, 2).float(),
                    enable_gqa=True,
                    scale=scale,
                ).transpose(1, 2)
                rel = float((out_buf[:, t : t + 1].float() - ref).norm() / ref.norm().clamp_min(1e-6))
                assert rel < 0.015, (pos, t, rel)
        pos += b_sz


@pytest.mark.parametrize("dtype_mode", ["fp8", "int8"])
def test_global_kv_batch_dyn_cuda_graph(dtype_mode):
    _require_cuda()
    torch.manual_seed(1212)
    b_sz = 6
    limit = 128
    scale = 1.0 / (128 ** 0.5)
    gc = GlobalKVCache(limit=limit, dtype_mode=dtype_mode, device=DEVICE, use_triton=True)
    gc.fill_synthetic(10, seed=3)

    q_buf = torch.randn((1, b_sz, 32, 128), device=DEVICE, dtype=torch.bfloat16) * 0.5
    k_buf = torch.randn((1, b_sz, 2, 128), device=DEVICE, dtype=torch.bfloat16) * 0.5
    v_buf = torch.randn((1, b_sz, 2, 128), device=DEVICE, dtype=torch.bfloat16) * 0.5
    pos_buf = torch.tensor([10], dtype=torch.int32, device=DEVICE)
    out_buf = torch.empty_like(q_buf)
    om = torch.empty((b_sz, 2, 4, 16), dtype=torch.float32, device=DEVICE)
    ol = torch.empty((b_sz, 2, 4, 16), dtype=torch.float32, device=DEVICE)
    oa = torch.empty((b_sz, 2, 4, 16, 128), dtype=torch.float32, device=DEVICE)

    side = torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side):
        gc.update_batch_dyn(pos_buf, k_buf, v_buf)
        gc.attend_batch_dyn(q_buf, pos_buf, scale=scale, num_splits=4, out_m=om, out_l=ol, out_acc=oa, out=out_buf)
    torch.cuda.current_stream().wait_stream(side)

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        gc.update_batch_dyn(pos_buf, k_buf, v_buf)
        gc.attend_batch_dyn(q_buf, pos_buf, scale=scale, num_splits=4, out_m=om, out_l=ol, out_acc=oa, out=out_buf)

    for pos in (10, 16):
        kn = torch.randn((1, b_sz, 2, 128), device=DEVICE, dtype=torch.bfloat16) * 0.5
        vn = torch.randn((1, b_sz, 2, 128), device=DEVICE, dtype=torch.bfloat16) * 0.5
        qn = torch.randn((1, b_sz, 32, 128), device=DEVICE, dtype=torch.bfloat16) * 0.5
        k_buf.copy_(kn)
        v_buf.copy_(vn)
        q_buf.copy_(qn)
        pos_buf.fill_(pos)
        graph.replay()
        ref = gc.attend(qn, total_len=pos + b_sz, q_start_pos=pos, scale=scale)
        rel = float((out_buf.float() - ref.float()).norm() / ref.float().norm().clamp_min(1e-6))
        assert rel < 0.015, (dtype_mode, pos, rel)


def test_cuda_quad_dp4a_and_multi_rot_parity():
    _require_cuda()
    if str(MODEL_DIR) not in sys.path:
        sys.path.insert(0, str(MODEL_DIR))
    from codec import rot
    from packed_ops import linear as orig_linear
    from f4puli.cuda_kernels import (
        cuda_fused_rot_d_512_q16,
        cuda_fused_rot_d_512_q16_2way,
        cuda_fused_rot_d_512_q16_4way,
        cuda_kernels_available,
        cuda_quad_dp4a_gemv,
    )

    if not cuda_kernels_available():
        pytest.skip("NVRTC CUDA kernels unavailable")
    torch.manual_seed(2027)
    K = 6656
    x = torch.randn((1, 1, K), device=DEVICE, dtype=torch.bfloat16)
    ds = [torch.randn((K,), device=DEVICE, dtype=torch.float16 if i % 2 == 0 else torch.float32) for i in range(4)]

    # 2-way and 4-way must match single-call fused_rot_d_512_q16 bit-for-bit
    singles = []
    for d in ds:
        xq, xs, xsum = cuda_fused_rot_d_512_q16(x, d)
        singles.append((xq.clone(), xs.clone(), xsum.clone()))
    r2 = cuda_fused_rot_d_512_q16_2way(x, ds[0], ds[1])
    for w in range(2):
        assert torch.equal(r2[w][0], singles[w][0])
        assert torch.equal(r2[w][1], singles[w][1])
        assert torch.equal(r2[w][2], singles[w][2])
    r4 = cuda_fused_rot_d_512_q16_4way(x, ds[0], ds[1], ds[2], ds[3])
    for w in range(4):
        assert torch.equal(r4[w][0], singles[w][0])
        assert torch.equal(r4[w][1], singles[w][1])
        assert torch.equal(r4[w][2], singles[w][2])

    # quad_dp4a_gemv parity on fp16 and bf16 scales
    for M, s_dt in ((256, torch.float16), (1000, torch.bfloat16)):
        q = torch.randint(0, 256, (M, K // 2), device=DEVICE, dtype=torch.uint8)
        s = (torch.rand((M, K // 64), device=DEVICE, dtype=torch.float32) * 0.05).to(s_dt)
        z_ref = rot(x.float() * ds[0].float()).to(torch.bfloat16)
        ref = orig_linear(z_ref, q, s, None, None)
        xq, xs, xsum = cuda_fused_rot_d_512_q16(x, ds[0])
        out = cuda_quad_dp4a_gemv(xq, xs, xsum, q, s, warps_per_block=8)
        rel = float((out.float() - ref.float()).norm() / ref.float().norm().clamp_min(1e-6))
        assert rel < 0.015, (M, s_dt, rel)


# --- C/OpenMP shadow gather & INT4 ShadowKV tests ---

def test_shadow_gather_omp_matches_index_select():
    from f4puli.shadow_gather import fast_gather_pages, omp_gather_available

    torch.manual_seed(3030)
    src = torch.randint(0, 256, (128, 64, 2, 128), dtype=torch.uint8)
    ids = torch.tensor([0, 127, 5, 64, 32, 19, 100, 7, 11, 88], dtype=torch.int64)
    out = torch.empty((len(ids), 64, 2, 128), dtype=torch.uint8)
    ref = torch.index_select(src, 0, ids)
    fast_gather_pages(src, ids, out)
    assert torch.equal(out, ref)
    assert omp_gather_available(), "gcc OpenMP gather should compile in WSL2"


def test_shadow_kv_int4_short_parity_and_needle():
    _require_cuda()
    from f4puli.shadow_kv import PAGE_SIZE, ShadowKVCache

    torch.manual_seed(4040)
    limit = 256
    scale = 1.0 / (128 ** 0.5)
    dense = GlobalKVCache(limit=limit, dtype_mode="int4", device=DEVICE, use_triton=True)
    shadow = ShadowKVCache(limit=limit, dtype_mode="int4", top_pages=8, device=DEVICE, pin_memory=True)

    k1 = torch.randn((1, 100, 2, 128), device=DEVICE, dtype=torch.bfloat16) * 0.5
    v1 = torch.randn((1, 100, 2, 128), device=DEVICE, dtype=torch.bfloat16) * 0.5
    q1 = torch.randn((1, 100, 32, 128), device=DEVICE, dtype=torch.bfloat16) * 0.5
    dense.update(0, k1, v1)
    shadow.update(0, k1, v1)
    y_ref = dense.attend(q1, total_len=100, q_start_pos=0, scale=scale)
    y_sh = shadow.attend(q1, total_len=100, q_start_pos=0, scale=scale)
    assert float((y_sh.float() - y_ref.float()).norm() / y_ref.float().norm().clamp_min(1e-6)) < 1e-3

    # Needle-in-a-Haystack in INT4 (8,192 tokens, top_pages=8)
    total_len = 8192
    needle_pos = 37 * PAGE_SIZE + 11
    sh_n = ShadowKVCache(limit=total_len + 16, dtype_mode="int4", top_pages=8, sink_pages=1, recent_pages=1, device=DEVICE)
    dn_bf16 = GlobalKVCache(limit=total_len + 16, dtype_mode="bf16", device=DEVICE, use_triton=False)
    k_all = torch.randn((1, total_len, 2, 128), device=DEVICE, dtype=torch.bfloat16) * 0.1
    v_all = torch.randn((1, total_len, 2, 128), device=DEVICE, dtype=torch.bfloat16) * 0.1
    q_dir = F.normalize(torch.randn((128,), device=DEVICE, dtype=torch.float32), dim=0).to(torch.bfloat16)
    k_all[0, needle_pos, 0] = q_dir * 160.0
    k_all[0, needle_pos, 1] = q_dir * 160.0
    v_all[0, needle_pos, 0] = 3.0
    v_all[0, needle_pos, 1] = -3.0
    sh_n.update(0, k_all, v_all)
    dn_bf16.update(0, k_all, v_all)
    qn = q_dir.view(1, 1, 1, 128).expand(1, 1, 32, 128).contiguous()
    kn = torch.zeros((1, 1, 2, 128), device=DEVICE, dtype=torch.bfloat16)
    vn = torch.zeros((1, 1, 2, 128), device=DEVICE, dtype=torch.bfloat16)
    dn_bf16.update(total_len, kn, vn)
    sel = sh_n._select_pages(qn, num_full_pages=total_len // PAGE_SIZE)
    assert 37 in sel.tolist()
    ys = sh_n.update_and_attend_decode(qn, kn, vn, pos=total_len, scale=scale)
    yref = dn_bf16.attend(qn, total_len=total_len + 1, q_start_pos=total_len, scale=scale)
    assert float((ys.float() - yref.float()).norm() / yref.float().norm().clamp_min(1e-6)) < 0.10


# --- PrefixSession & OpenAI server tests ---

def test_prefix_session_append_hit_and_reset():
    from f4puli.prefix_cache import PrefixSession

    class _MockModel:
        layers = [object()]

    class _MockStream:
        def __init__(self):
            self.end = 128
            self.at = 0
            self.device = "cpu"
            self.model = _MockModel()
            self.local_cache = [None]
            self.advanced_lens = []

        def advance(self, ids):
            self.advanced_lens.append(int(ids.shape[1]))
            self.at += int(ids.shape[1])
            return torch.tensor([[[self.at]]], dtype=torch.float32)

        def _step(self, ids):
            self.at += int(ids.shape[1])
            return torch.tensor([[[self.at]]], dtype=torch.float32)

    class _MockTok:
        def apply_chat_template(self, messages, **kwargs):
            return list(range(len(messages) * 5))

        def decode(self, ids, skip_special_tokens=False):
            return " ".join(str(x) for x in ids)

    def _mock_head(h):
        logits = torch.full((1, 1, 50), -10.0)
        logits[0, 0, int(h[0, 0, 0].item()) % 40] = 10.0
        return logits

    sess = PrefixSession(_MockStream(), _MockTok(), _mock_head, use_cuda_graph=False)
    hit0, delta0, is_hit0 = sess.prepare_prefill([1, 2, 3, 4])
    assert (hit0, delta0, is_hit0) == (0, [1, 2, 3, 4], False)
    sess.cached_ids = [1, 2, 3, 4]
    hit1, delta1, is_hit1 = sess.prepare_prefill([1, 2, 3, 4, 5, 6])
    assert (hit1, delta1, is_hit1) == (4, [5, 6], True)
    hit2, delta2, is_hit2 = sess.prepare_prefill([1, 9, 3])
    assert (hit2, delta2, is_hit2) == (0, [1, 9, 3], False)
    assert sess.cached_ids == []


def test_openai_server_health_models_and_streaming_sse():
    import json
    import threading
    import urllib.request
    from f4puli.server import create_server

    class _FakeSession:
        cached_ids = [1, 2, 3]

        def generate_stream(self, messages, max_tokens=16, reasoning_effort="low"):
            yield {"delta_text": "Hello", "token_id": 10, "finish_reason": None}
            yield {"delta_text": " world", "token_id": 11, "finish_reason": None}
            yield {
                "delta_text": "",
                "token_id": None,
                "finish_reason": "stop",
                "stats": {"prefix_hit": True, "cached_tokens": 3, "prompt_tokens": 5, "completion_tokens": 2, "ttft_ms": 1.0, "decode_tok_s": 50.0},
            }

    srv = create_server(_FakeSession(), "fast", host="127.0.0.1", port=0)
    port = srv.server_address[1]
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    try:
        health = json.loads(urllib.request.urlopen(f"http://127.0.0.1:{port}/health").read())
        assert health["status"] == "ok" and health["cached_tokens"] == 3
        models = json.loads(urllib.request.urlopen(f"http://127.0.0.1:{port}/v1/models").read())
        assert models["data"][0]["id"] == "loyal-puli-1.5-30b"

        # Non-streaming JSON
        req = urllib.request.Request(
            f"http://127.0.0.1:{port}/v1/chat/completions",
            data=json.dumps({"messages": [{"role": "user", "content": "hi"}], "stream": False}).encode(),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        res = json.loads(urllib.request.urlopen(req).read())
        assert res["choices"][0]["message"]["content"] == "Hello world"
        assert res["f4puli_stats"]["prefix_hit"] is True

        # Streaming SSE
        req_s = urllib.request.Request(
            f"http://127.0.0.1:{port}/v1/chat/completions",
            data=json.dumps({"messages": [{"role": "user", "content": "hi"}], "stream": True}).encode(),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        raw_sse = urllib.request.urlopen(req_s).read().decode("utf-8")
        assert '"content": "Hello"' in raw_sse and '"content": " world"' in raw_sse and "data: [DONE]" in raw_sse
    finally:
        srv.shutdown()
        srv.server_close()


def test_prefix_session_lcp_rollback_trims_local_cache():
    from f4puli.prefix_cache import PrefixSession

    class _Cfg:
        sliding_window = 16
        layer_types = ["sliding_attention", "full_attention"]

    class _Model:
        layers = [object(), object()]

    class _MockStream:
        def __init__(self):
            self.c = _Cfg()
            self.end = 128
            self.at = 10
            self.device = "cpu"
            self.kv_mode = "dense"
            self.model = _Model()
            self.local_cache = [
                (torch.arange(10).view(1, 10, 1, 1).float(), torch.arange(10).view(1, 10, 1, 1).float()),
                None,
            ]
            self.global_cache = [None, None]
            self._pending_tail = ("stale",)

    sess = PrefixSession(_MockStream(), None, None, use_cuda_graph=False)
    sess.cached_ids = [10, 11, 12, 13, 14, 15, 16, 17, 18, 19]

    # Diverge at index 7 (trim 3 tokens within window=15)
    lcp, delta, hit = sess.prepare_prefill([10, 11, 12, 13, 14, 15, 16, 99, 100])
    assert (lcp, delta, hit) == (7, [99, 100], True)
    assert sess.stream.at == 7
    assert sess.stream._pending_tail is None
    assert sess.cached_ids == [10, 11, 12, 13, 14, 15, 16]
    assert int(sess.stream.local_cache[0][0].shape[1]) == 7
    assert sess.stream.local_cache[0][0].flatten().tolist() == [0, 1, 2, 3, 4, 5, 6]

    # Divergence larger than sliding window forces clean reset
    sess.cached_ids = list(range(30))
    sess.stream.at = 30
    lcp2, delta2, hit2 = sess.prepare_prefill([0, 1, 2, 999])
    assert (lcp2, delta2, hit2) == (0, [0, 1, 2, 999], False)
    assert sess.stream.at == 0
    assert sess.cached_ids == []


def test_optimized_stream_advance_no_pending_tail_recompute():
    from f4puli.runner import OptimizedStream

    class _Cfg:
        sliding_window = 2048
        max_position_embeddings = 8192

    class _Model:
        config = _Cfg()
        layers = [object()]

    s = OptimizedStream(_Model(), None, None, 4096, {"apply_rotary_pos_emb": None, "fa": type("FA", (), {"Flash": type("F", (), {"apply": None})})()})
    calls = []

    def _fake_step(part, *, return_all_hidden=False):
        calls.append(int(part.shape[1]))
        s.at += int(part.shape[1])
        return torch.zeros((1, 1, 4))

    s._step = _fake_step
    inp = torch.zeros((1, 2048), dtype=torch.long)
    for x in inp.split(512, dim=1):
        s.advance(x)
    assert calls == [512, 512, 512, 512]
    assert s.at == 2048
    assert s._pending_tail is None


def test_packed_matrix_placeholder_exposes_m_and_k_dim():
    from f4puli.offload import _PackedMatrixPlaceholder

    ph = _PackedMatrixPlaceholder("self_attn.gate_proj.weight")
    ph.bind({
        "self_attn.gate_proj.weight.q": torch.zeros((32, 16), dtype=torch.uint8),
        "self_attn.gate_proj.weight.s": torch.zeros((32, 1), dtype=torch.uint8),
        "self_attn.gate_proj.weight.d": torch.zeros((512,), dtype=torch.float32),
    })
    assert ph.m == 32
    assert ph.k_dim == 512


def test_tq3_natural_layout_decode_parity_and_graph():
    _require_cuda()
    from f4puli.kv_cache import _dequantize_kv_tq3

    torch.manual_seed(2029)
    scale = 1.0 / (128 ** 0.5)
    limit = 4100
    gc = GlobalKVCache(limit=limit, num_kv_heads=2, head_dim=128, dtype_mode="tq3", device=DEVICE, use_triton=True)
    gc.fill_synthetic(4097, seed=17)

    q = torch.randn((1, 1, 32, 128), device=DEVICE, dtype=torch.bfloat16) * 0.5
    pos_buf = torch.zeros((1,), dtype=torch.int32, device=DEVICE)

    k_dq = _dequantize_kv_tq3(gc.k[:, :, :, :4097, :], gc.k_scale[:, :, :4097, :], gc.k_min[:, :, :4097, :], torch.float32)
    v_dq = _dequantize_kv_tq3(gc.v[:, :, :, :4097, :], gc.v_scale[:, :, :4097, :], gc.v_min[:, :, :4097, :], torch.float32)

    for num_splits in (16, 128):
        om = torch.empty((2, num_splits, 16), dtype=torch.float32, device=DEVICE)
        ol = torch.empty((2, num_splits, 16), dtype=torch.float32, device=DEVICE)
        oa = torch.empty((2, num_splits, 16, 128), dtype=torch.float32, device=DEVICE)
        out_g = torch.empty_like(q)

        for length in (1, 37, 513, 4097):
            pos_buf.fill_(length - 1)
            gc.attend_decode_dyn(q, pos_buf, scale=scale, num_splits=num_splits, out_m=om, out_l=ol, out_acc=oa, out=out_g)
            ref = F.scaled_dot_product_attention(
                q.transpose(1, 2).float(), k_dq[:, :length].transpose(1, 2), v_dq[:, :length].transpose(1, 2),
                enable_gqa=True, scale=scale,
            ).transpose(1, 2)
            rel = float((out_g.float() - ref).norm() / ref.norm().clamp_min(1e-6))
            assert rel < 8e-3, (num_splits, length, rel)

    # CUDA Graph capture & replay check (NS=128)
    num_splits = 128
    om = torch.empty((2, num_splits, 16), dtype=torch.float32, device=DEVICE)
    ol = torch.empty((2, num_splits, 16), dtype=torch.float32, device=DEVICE)
    oa = torch.empty((2, num_splits, 16, 128), dtype=torch.float32, device=DEVICE)
    out_g = torch.empty_like(q)
    pos_buf.fill_(512)
    side = torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side):
        gc.attend_decode_dyn(q, pos_buf, scale=scale, num_splits=num_splits, out_m=om, out_l=ol, out_acc=oa, out=out_g)
    torch.cuda.current_stream().wait_stream(side)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        gc.attend_decode_dyn(q, pos_buf, scale=scale, num_splits=num_splits, out_m=om, out_l=ol, out_acc=oa, out=out_g)
    pos_buf.fill_(4096)
    graph.replay()
    ref_4097 = F.scaled_dot_product_attention(
        q.transpose(1, 2).float(), k_dq.transpose(1, 2), v_dq.transpose(1, 2),
        enable_gqa=True, scale=scale,
    ).transpose(1, 2)
    rel_g = float((out_g.float() - ref_4097).norm() / ref_4097.norm().clamp_min(1e-6))
    assert rel_g < 8e-3, rel_g


def test_global_kv_batch_dyn_cuda_graph_tq3():
    _require_cuda()
    from f4puli.kv_cache import _dequantize_kv_tq3

    torch.manual_seed(2031)
    b_sz = 6
    limit = 128
    scale = 1.0 / (128 ** 0.5)
    gc = GlobalKVCache(limit=limit, num_kv_heads=2, head_dim=128, dtype_mode="tq3", device=DEVICE, use_triton=True)
    gc.fill_synthetic(10, seed=5)

    q_buf = torch.randn((1, b_sz, 32, 128), device=DEVICE, dtype=torch.bfloat16) * 0.5
    k_buf = torch.randn((1, b_sz, 2, 128), device=DEVICE, dtype=torch.bfloat16) * 0.5
    v_buf = torch.randn((1, b_sz, 2, 128), device=DEVICE, dtype=torch.bfloat16) * 0.5
    pos_buf = torch.tensor([10], dtype=torch.int32, device=DEVICE)
    out_buf = torch.empty_like(q_buf)
    om = torch.empty((b_sz, 2, 4, 16), dtype=torch.float32, device=DEVICE)
    ol = torch.empty((b_sz, 2, 4, 16), dtype=torch.float32, device=DEVICE)
    oa = torch.empty((b_sz, 2, 4, 16, 128), dtype=torch.float32, device=DEVICE)

    side = torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side):
        gc.update_batch_dyn(pos_buf, k_buf, v_buf)
        gc.attend_batch_dyn(q_buf, pos_buf, scale=scale, num_splits=4, out_m=om, out_l=ol, out_acc=oa, out=out_buf)
    torch.cuda.current_stream().wait_stream(side)

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        gc.update_batch_dyn(pos_buf, k_buf, v_buf)
        gc.attend_batch_dyn(q_buf, pos_buf, scale=scale, num_splits=4, out_m=om, out_l=ol, out_acc=oa, out=out_buf)

    for pos in (10, 16):
        kn = torch.randn((1, b_sz, 2, 128), device=DEVICE, dtype=torch.bfloat16) * 0.5
        vn = torch.randn((1, b_sz, 2, 128), device=DEVICE, dtype=torch.bfloat16) * 0.5
        qn = torch.randn((1, b_sz, 32, 128), device=DEVICE, dtype=torch.bfloat16) * 0.5
        k_buf.copy_(kn)
        v_buf.copy_(vn)
        q_buf.copy_(qn)
        pos_buf.fill_(pos)
        graph.replay()

        end = pos + b_sz
        k_dq = _dequantize_kv_tq3(gc.k[:, :, :, :end, :], gc.k_scale[:, :, :end, :], gc.k_min[:, :, :end, :], torch.float32)
        v_dq = _dequantize_kv_tq3(gc.v[:, :, :, :end, :], gc.v_scale[:, :, :end, :], gc.v_min[:, :, :end, :], torch.float32)
        for t in range(b_sz):
            t_len = pos + t + 1
            ref_t = F.scaled_dot_product_attention(
                qn[:, t : t + 1].transpose(1, 2).float(),
                k_dq[:, :t_len].transpose(1, 2),
                v_dq[:, :t_len].transpose(1, 2),
                enable_gqa=True,
                scale=scale,
            ).transpose(1, 2)
            rel = float((out_buf[:, t : t + 1].float() - ref_t).norm() / ref_t.norm().clamp_min(1e-6))
            assert rel < 8e-3, (pos, t, rel)


def test_choose_num_splits_boundaries():
    from f4puli.flash_kv import choose_num_splits

    assert choose_num_splits(1, "fp8") == 1
    assert choose_num_splits(128, "fp8") == 1
    assert choose_num_splits(1024, "fp8") == 4
    assert choose_num_splits(8192, "fp8") == 16
    assert choose_num_splits(65536, "fp8") == 32
    assert choose_num_splits(131072, "fp8") == 64
    assert choose_num_splits(131072, "tq3") == 128
    assert choose_num_splits(128, "tq3", min_splits=16) == 16


def test_openai_server_rejects_non_positive_max_tokens():
    import json
    import threading
    import urllib.error
    import urllib.request
    from f4puli.server import create_server

    class _DummySession:
        cached_ids = []

    srv = create_server(_DummySession(), "test", host="127.0.0.1", port=0)
    port = srv.server_address[1]
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    try:
        for bad_val in (0, -5):
            req = urllib.request.Request(
                f"http://127.0.0.1:{port}/v1/chat/completions",
                data=json.dumps({"messages": [{"role": "user", "content": "hi"}], "max_tokens": bad_val}).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with pytest.raises(urllib.error.HTTPError) as exc:
                urllib.request.urlopen(req, timeout=5)
            assert exc.value.code == 400
    finally:
        srv.shutdown()
        srv.server_close()


def test_tools_parse_single_parallel_multiline_and_schema_types():
    import json
    from f4puli.tools import parse_puli_output

    tools = [
        {
            "type": "function",
            "function": {
                "name": "get_weather",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "city": {"type": "string"},
                        "zip_code": {"type": "string"},
                        "days": {"type": "integer"},
                        "metric": {"type": "boolean"},
                        "filters": {"type": "array"},
                        "meta": {"type": "object"},
                        "extra": {"type": "null"},
                    },
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "write_note",
                "parameters": {
                    "type": "object",
                    "properties": {"body": {"type": "string"}},
                },
            },
        },
    ]

    # Single plain text without protocol tags -> preserved verbatim
    plain = parse_puli_output("Just a normal reply.", tools=tools)
    assert plain.has_protocol_tags is False
    assert plain.content == "Just a normal reply."
    assert plain.tool_calls == []

    # Reasoning + commentary + 2 parallel calls + multiline + string preservation + HTML entities
    raw = (
        "to=self<|message|>Need weather and a note.<|eom|>"
        "to=commentary<|message|>Checking both now.<|eom|>"
        "to=get_weather<|message|><atem:function_calls>\n"
        '<atem:invoke name="get_weather">\n'
        '<atem:parameter name="city"> Bogota </atem:parameter>\n'
        '<atem:parameter name="zip_code">00701</atem:parameter>\n'
        '<atem:parameter name="days">3</atem:parameter>\n'
        '<atem:parameter name="metric">true</atem:parameter>\n'
        '<atem:parameter name="filters">["wind", "rain"]</atem:parameter>\n'
        '<atem:parameter name="meta">{"src": "api"}</atem:parameter>\n'
        '<atem:parameter name="extra">null</atem:parameter>\n'
        "</atem:invoke>\n</atem:function_calls><|eom|>"
        "to=write_note<|message|><atem:function_calls>\n"
        '<atem:invoke name="write_note">\n'
        '<atem:parameter name="bo&#100;y">line 1\n"line 2"</atem:parameter>\n'
        "</atem:invoke>\n</atem:function_calls><|eot|>"
    )
    parsed = parse_puli_output(raw, tools=tools)
    assert parsed.has_protocol_tags is True
    assert parsed.reasoning_content == "Need weather and a note."
    assert parsed.content == "Checking both now."
    assert len(parsed.tool_calls) == 2

    tc0 = parsed.tool_calls[0]
    assert tc0["id"].startswith("call_") and tc0["type"] == "function"
    assert tc0["function"]["name"] == "get_weather"
    args0 = json.loads(tc0["function"]["arguments"])
    assert args0 == {
        "city": " Bogota ",
        "zip_code": "00701",
        "days": 3,
        "metric": True,
        "filters": ["wind", "rain"],
        "meta": {"src": "api"},
        "extra": None,
    }

    tc1 = parsed.tool_calls[1]
    assert tc1["function"]["name"] == "write_note"
    assert json.loads(tc1["function"]["arguments"]) == {"body": 'line 1\n"line 2"'}


def test_tools_normalize_messages_and_real_puli_chat_template():
    from pathlib import Path
    from f4puli.tools import normalize_messages_for_template

    orig_msgs = [
        {"role": "user", "content": "What is the weather in Madrid?"},
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": "call_abc123",
                    "type": "function",
                    "function": {"name": "get_weather", "arguments": '{"city": "Madrid", "days": 2}'},
                }
            ],
        },
        {"role": "tool", "tool_call_id": "call_abc123", "content": '{"temp_c": 21}'},
    ]
    norm = normalize_messages_for_template(orig_msgs)
    assert norm[1]["tool_calls"][0]["function"]["arguments"] == {"city": "Madrid", "days": 2}
    # Caller input must not be mutated
    assert isinstance(orig_msgs[1]["tool_calls"][0]["function"]["arguments"], str)

    with pytest.raises(ValueError, match="invalid JSON"):
        normalize_messages_for_template(
            [
                {
                    "role": "assistant",
                    "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "f", "arguments": "{bad"}}],
                }
            ]
        )

    model_dir = Path("models/Loyal-Puli-1.5-30B")
    if model_dir.exists():
        from transformers import AutoTokenizer

        tok = AutoTokenizer.from_pretrained(str(model_dir), local_files_only=True)
        tools = [
            {
                "type": "function",
                "function": {
                    "name": "get_weather",
                    "description": "Fetch weather forecast.",
                    "parameters": {
                        "type": "object",
                        "properties": {"city": {"type": "string"}, "days": {"type": "integer"}},
                        "required": ["city"],
                    },
                },
            }
        ]
        rendered = tok.apply_chat_template(
            norm, tools=tools, reasoning_effort="low", add_generation_prompt=True, tokenize=False
        )
        assert "<atem:function_calls>" in rendered
        assert '<tool_output name="get_weather">' in rendered
        assert rendered.endswith("<|start|>assistant")


def test_openai_server_tool_calling_json_and_sse():
    import json
    import threading
    import urllib.error
    import urllib.request
    from f4puli.server import create_server

    seen_calls = []

    class _ToolSession:
        cached_ids = []

        def generate_stream(self, messages, max_tokens=16, reasoning_effort="low", tools=None, response_format=None):
            seen_calls.append({"tools": tools, "reasoning_effort": reasoning_effort, "response_format": response_format})
            if tools:
                raw = (
                    "to=get_weather<|message|><atem:function_calls>\n"
                    '<atem:invoke name="get_weather">\n'
                    '<atem:parameter name="city">Lima</atem:parameter>\n'
                    "</atem:invoke>\n</atem:function_calls><|eot|>"
                )
            else:
                raw = "No tools used."
            yield {"delta_text": raw, "token_id": 1, "finish_reason": None}
            yield {
                "delta_text": "",
                "token_id": None,
                "finish_reason": "stop",
                "stats": {"prefix_hit": False, "cached_tokens": 0, "prompt_tokens": 12, "completion_tokens": 18},
            }

    tools = [
        {
            "type": "function",
            "function": {
                "name": "get_weather",
                "parameters": {"type": "object", "properties": {"city": {"type": "string"}}},
            },
        }
    ]
    srv = create_server(_ToolSession(), "fast", host="127.0.0.1", port=0)
    port = srv.server_address[1]
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    try:
        # 1. Non-streaming tool call JSON
        req = urllib.request.Request(
            f"http://127.0.0.1:{port}/v1/chat/completions",
            data=json.dumps(
                {
                    "messages": [{"role": "user", "content": "weather?"}],
                    "tools": tools,
                    "chat_template_kwargs": {"reasoning_effort": "medium"},
                }
            ).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        res = json.loads(urllib.request.urlopen(req, timeout=5).read())
        assert res["choices"][0]["finish_reason"] == "tool_calls"
        tcs = res["choices"][0]["message"]["tool_calls"]
        assert len(tcs) == 1 and tcs[0]["function"]["name"] == "get_weather"
        assert json.loads(tcs[0]["function"]["arguments"]) == {"city": "Lima"}
        assert seen_calls[-1]["reasoning_effort"] == "medium"

        # 2. Streaming SSE tool call
        req_sse = urllib.request.Request(
            f"http://127.0.0.1:{port}/v1/chat/completions",
            data=json.dumps({"messages": [{"role": "user", "content": "weather?"}], "tools": tools, "stream": True}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        body = urllib.request.urlopen(req_sse, timeout=5).read().decode("utf-8")
        assert '"tool_calls"' in body
        assert '"finish_reason": "tool_calls"' in body
        assert "data: [DONE]" in body

        # 3. tool_choice="none" disables tools
        req_none = urllib.request.Request(
            f"http://127.0.0.1:{port}/v1/chat/completions",
            data=json.dumps({"messages": [{"role": "user", "content": "hi"}], "tools": tools, "tool_choice": "none"}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        res_none = json.loads(urllib.request.urlopen(req_none, timeout=5).read())
        assert res_none["choices"][0]["message"]["content"] == "No tools used."
        assert seen_calls[-1]["tools"] is None

        # 4. Malformed tools -> HTTP 400
        req_bad = urllib.request.Request(
            f"http://127.0.0.1:{port}/v1/chat/completions",
            data=json.dumps({"messages": [{"role": "user", "content": "hi"}], "tools": "invalid"}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with pytest.raises(urllib.error.HTTPError) as exc:
            urllib.request.urlopen(req_bad, timeout=5)
        assert exc.value.code == 400
    finally:
        srv.shutdown()
        srv.server_close()


def test_exl3_profiles_and_validation():
    from f4puli.exl3_backend import EXL3_PROFILES, align_exl3_context, validate_exl3_kv_bits

    assert set(EXL3_PROFILES.keys()) == {"ora16k", "ora64k", "ora131k"}
    assert EXL3_PROFILES["ora131k"].max_context == 131072
    assert EXL3_PROFILES["ora131k"].kv_bits == 2
    assert align_exl3_context(1) == 256
    assert align_exl3_context(18000) == 18176
    assert align_exl3_context(131072) == 131072
    with pytest.raises(ValueError):
        align_exl3_context(0)
    assert validate_exl3_kv_bits(2) == 2
    assert validate_exl3_kv_bits(4) == 4
    with pytest.raises(ValueError):
        validate_exl3_kv_bits(7)
