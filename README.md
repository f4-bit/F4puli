# F4puli

**[English](README.md) | [Español](README.es.md)**

Open-source research lab and optimized CUDA runner for **`LoyalAI/Loyal-Puli-1.5-30B`** (the ternary rotated version of Meta Muse Glimmer 1.5 30B, ~6.98 GB packed on disk) targeting long contexts — up to **256K dense** and **1M sparse** tokens — on consumer **8 GB VRAM** GPUs.

## Highlights

- **Fast 8 GB baseline (`main`, `base-3 + dp4a` + CUDA Graphs):** **`19.78 tok/s`** decode at 4K (`9.70×` vs M2 `2.04 tok/s`), **`6.77 GB`** alloc, **`1.46 GB`** RSS, `64/64` exact parity.
- **Lossless speculative decode on `tq3` (`B=K+1`, `0 B` extra VRAM):** **`44.79 tok/s`** on code editing (`2.26×` vs `19.86`, **`93.8%`** acceptance, **`4.80 tok/step`**, **`96/96`** exact token match, `6.709 / 6.820 GB` VRAM).
- **Best-quality 131K dense (`tq3` Hadamard-128 3-bit, `N=0, head=GPU`):** **`17.79–17.84 tok/s`** decode, **`105.6 tok/s`** prefill, **`7.148 / 7.371 GB`** VRAM, **`1,647 MiB`** RSS — **`4/4` needles, `5/5` budget items, `TOTAL: 1035` exact** on real 16K evaluation.
- **256K dense in 8 GB (`tq3`, `N=4, head=GPU`):** **`11.21 tok/s`** decode, **`77.5 tok/s`** prefill (`20.4×` vs M2 `0.55`), **`7.264 / 7.502 GB`** VRAM.
- **1M native context (`1,048,576` tokens, `shadow_int4` + C/OpenMP gather):** **`14.94 tok/s`** decode, **`144.5 tok/s`** encode, **`6.942 / 7.160 GB`** VRAM, **`5.65 GB`** RSS.
- **Verified quality & tests:** **`57/57`** GPU tests passing via `pytest`.

## Target Hardware & Measured Constraints

| Component | Specification | Verified observation |
|---|---|---|
| Primary GPU | NVIDIA GeForce RTX 4060 Laptop GPU (`sm_89`, Ada Lovelace) | `8188 MiB` total, `6270 MiB` free at idle with desktop apps open (driver `616.92`). |
| Practical VRAM ceiling (Windows) | **~6.3–7.5 GB** | WDDM/desktop consume ~0.5–1.5 GB; exceeding it spills to PCIe Shared Memory. |
| System RAM | `23.69 GB` total | `13.03 GB` free at baseline measurement; `pin_memory=True` must stay bounded. |
| Interconnect | PCIe Gen4 x8 (~10–12 GB/s effective) | Limits layer/`head.st` streaming in `batch=1` decode. |
| Disk `C:` | `44.62 GB` free | Fits the ~6.98 GB packed checkpoint + venv; cannot unpack full BF16 (~55.7 GB). |
| Secondary GPU (excluded for Triton/BF16) | GTX 1060 Mobile (`sm_61`, Pascal, 6 GB VRAM, 24 GB RAM) | Lacks native BF16, FP8, FlashAttention-2, and modern Triton support. |

## Verified Benchmarks Summary

See [docs/benchmarks.md](docs/benchmarks.md) for full methodology, cold-DRAM 13-layer measurements, and archived experiment branches.

| Scenario | Profile / Mode | VRAM (`alloc / res.`) | RSS | Prefill (`tok/s`) | Decode (`tok/s`) | Quality / Parity |
|---|---|---:|---:|---:|---:|---|
| `4K` real (`advance 512`) | `N=0, head=GPU, fp8` | `6.835 GB` alloc | ~`1.5 GB` | **`322.46`** | **`19.78`** | `64/64` exact |
| `4K` code (`speculative k=5`) | `N=0, head=GPU, tq3` | `6.709 / 6.820 GB` | `1.82 GB` | — | **`44.79`** (`2.26×`) | **`96/96` exact** (`93.8%` acc.) |
| `64K` dense | `N=0, head=GPU, int4` | `7.022 GB` alloc | — | `147.8` | **`18.77`** | `64/64` vs `fp8` |
| **`131K` dense** | **`N=0, head=GPU, tq3`** (`dense131k`) | **`7.148 / 7.371 GB`** | **`1.61 GB`** | **`105.63`** | **`17.79–17.84`** | **`4/4` needles, `5/5` budget, `1035`** (16K) |
| **`256K` dense** | **`N=4, head=GPU, tq3`** | **`7.264 / 7.502 GB`** | **`2.13 GB`** | **`77.51`** | **`11.21`** (`20.4×` vs M2) | Same `tq3` kernel |
| `256K` dense (high margin) | `N=0, head_chunk=32K, tq3` (`dense256k`) | `7.005 / 7.325 GB` | `2.67 GB` | `27.11` | `8.60` | Pre-1-dot reference |
| `256K` sparse | `shadow_fp8`, `top_pages=64` | `6.781 / 6.956 GB` | `3.24 GB` | — | `13.84` | Sparse Quest/ShadowKV |
| `512K` sparse | `shadow_int4`, `top_pages=64` | `6.834 / 7.040 GB` | `3.67 GB` | — | `13.24` | Sparse Quest/ShadowKV |
| **`1M` native (`1,048,544`)** | **`shadow_int4`, `top_pages=64`** | **`6.942 / 7.160 GB`** | **`5.65 GB`** | **`144.5`** | **`14.94`** | 100% native context |

## Quickstart (WSL2 / Linux CUDA)

```bash
# 1. Dry-run memory plan (does not load model weights)
python run.py --memory-plan --max-context 262144 --offload-layers 16 --head-chunk-size 16384 --kv-dtype fp8

# 2. Fast 8 GB chat (base-3 + dp4a + CUDA Graphs)
python run.py "Answer in one sentence. Why does ice float?" --strength low --max-tokens 128 --offload-layers 0 --no-offload-head --kv-dtype fp8 --no-recover

# 3. Best 131K dense quality + speed (tq3 Hadamard-128 3-bit, N=0, head=GPU)
python run.py --benchmark-context 131072 --offload-layers 0 --no-offload-head --kv-dtype tq3 --cuda-graph

# 4. 256K dense on 8 GB VRAM (tq3, N=4, head=GPU)
python run.py --benchmark-context 262144 --offload-layers 4 --no-offload-head --kv-dtype tq3 --cuda-graph

# 5. 1M native context (1,048,576 tokens) with ShadowKV int4 + C/OpenMP gather
python run.py --benchmark-context 1048544 --benchmark-decode 32 --offload-layers 0 --no-offload-head --kv-mode shadow --kv-dtype int4 --shadow-top-pages 64 --cuda-graph

# 6. OpenAI-compatible HTTP/SSE server (profiles: fast, long64k, dense131k, dense256k, long256k, long512k, long1m)
python serve.py --profile dense131k --port 8000

# 7. Optional ExLlamaV3 backend for Ora 1.9bpw (profiles: ora16k, ora64k, ora131k; Apache 2.0)
python serve.py --backend exl3 --profile ora131k --port 8000
```

## Architecture & Repository Layout

- `run.py`: CLI entry point delegating to `f4puli.runner.main`.
- `serve.py`: Zero-dependency OpenAI-compatible HTTP/SSE server launcher.
- `f4puli/`:
  - `memory_plan.py`: VRAM/RAM dry-run estimator (`--memory-plan`).
  - `offload.py`: `CpuEmbedding`, async double-buffered `LayerStreamer`, and `ChunkedHead`.
  - `kv_cache.py`: Quantized `GlobalKVCache` (`bf16`, `int8`, `fp8`, `int4`, `tq3`) with chunked online softmax.
  - `local_kv.py`: Fixed-size sliding-window `LocalRingKVCache` with wrap-around support.
  - `flash_kv.py`: Custom Triton FlashDecoding (Split-K) and tiled FlashAttention kernels (`fp8`, `int8`, `int4`, `tq3`), plus shared `choose_num_splits` and `_reduce_splitk_batch` helpers.
  - `cuda_kernels.py`: NVRTC-compiled `sm_89` CUDA/PTX kernels (`base-3 dp4a`, `2-bit dp4a`, `quad_dp4a`, fused Hadamard-512).
  - `cuda_graph.py`: `DecodeGraphRunner`, `ShadowDecodeGraphRunner`, and `SpeculativeGraphRunner` (`B=1` / `B=K+1`).
  - `shadow_kv.py` & `shadow_gather.py`: Host-RAM paged KV cache (`ShadowKV` / Quest landmarks) with C/OpenMP parallel gather.
  - `prefix_cache.py`: Multi-turn `PrefixSession` with LCP rollback and `PROFILE_PRESETS`.
  - `speculative.py`: Lossless n-gram `PromptLookupDrafter` and CUDA-Graph verification loop.
  - `fast_ops.py`: Fast linear/attention wrappers bridging packed weights and custom kernels.
  - `exl3_backend.py`: Optional lazy-imported `ExLlamaV3Session` (`ora16k`/`ora64k`/`ora131k`) plugging `Ora 1.9bpw` (EXL3) into `serve.py --backend exl3`.
  - `server.py`: Threading HTTP/SSE handler with input validation, OpenAI Tool Calling (`tools`, `tool_choice`, `tool_calls`, `response_format`), and GPU serialization lock.
  - `tools.py`: Pure-stdlib OpenAI Tool Calling parser (`<atem:function_calls>`), parallel call support, schema-aware argument coercion, and `chat_template.jinja` message normalization.
- `docs/`: [audit.md](docs/audit.md), [benchmarks.md](docs/benchmarks.md), [optimization_techniques.md](docs/optimization_techniques.md).
- `tests/test_f4puli.py`: Comprehensive unit, parity, CUDA Graph, tool-calling, and server test suite (`57/57 PASSED`).
- `pyproject.toml` & `.gitattributes`: Packaging metadata, `pytest`/`ruff` config, and LF line-ending normalization.

## Roadmap

| Phase | Scope | Status |
|---|---|---|
| **Phase 0** | Local environment audit (Python, PyTorch, CUDA, Triton, `transformers`, WSL2). | Done ([docs/audit.md](docs/audit.md)) |
| **Phase 1** | Audit of upstream `chat.py`, `config.json`, `pack.json`, and Triton kernels. | Done ([docs/audit.md](docs/audit.md)) |
| **Phase 1B** | Strict memory controls (`--max-context`, `--prefill`, `--memory-plan`). | Done (`f4puli/memory_plan.py`) |
| **Phase 2** | Selective offloading (`embedding.st` on CPU, double-buffered `--offload-layers`, `ChunkedHead`). | Done (`f4puli/offload.py`) |
| **Phase 3** | Quantized global KV cache (`fp8`, `int8`, `int4`, `tq3` Hadamard-128) + FlashDecoding kernels. | Done (`f4puli/kv_cache.py`, `f4puli/flash_kv.py`) |
| **Phase 4** | Parity, long-context quality, 4K–1M benchmarks, speculative `tq3`, and clean-code tooling. | Done ([docs/benchmarks.md](docs/benchmarks.md)) |

## Development & Testing

```bash
# Run the full test suite (requires CUDA GPU in WSL2/Linux)
python -m pytest tests/test_f4puli.py -v

# Optional linter/formatter check configured in pyproject.toml
ruff check .
```

## Alternative Approaches Explored

1. **`llama.cpp` + `TQ1_G` (7.6 GB) + patch:** preserves rotated ternary weights for CPU/Metal (useful on laptops with 24+ GB RAM).
2. **Standard GGUF (`Q4_K_M`..`Q8_0`, 16.9–29.6 GB):** drops ternary rotation; exceeds 8 GB VRAM + 10–13 GB RAM.
3. **Archived research branches on `origin`:**
   - `exp/base3-fast-gemv` (`b2ecb6f`): cold-DRAM `base-3` audit (`uint4` ceiling `255.3 GB/s`, `dp4a` `119.4 GB/s`, L2 `T-MAC` `35.4–37.7 GB/s`).
   - `exp/adamas-hadamard-shadow` (`fcd84be`): Hadamard-128 Quest landmarks (`+11.9%` 1M prefill, `-4.7%` 1M decode).
   - `exp/self-spec-layerskip` (`cf3050a`): training-free Layer-Skip/Early-Exit acceptance curve (`skip_12_local` `84.4%` prose / `95.3%` code, `< 1.10×` net speedup).
4. **WSL2 vs native Windows:** WSL2 removes `triton-windows` friction and caps RAM cleanly via `.wslconfig`.

## Attribution & License

**Based on Loyal Puli 1.5 by Loyal.**

Open-source research repository. Model weights (`models/`, `*.st`, `*.safetensors`, `*.gguf`), local research notes (`research/`), and regression logs (`defects/`) are excluded via `.gitignore` and are **not** redistributed here.
