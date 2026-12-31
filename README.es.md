# F4puli

**[English](README.md) | [Español](README.es.md)**

Laboratorio de investigación open source y runner CUDA optimizado para **`LoyalAI/Loyal-Puli-1.5-30B`** (versión ternaria rotada de Meta Muse Glimmer 1.5 30B, ~6.98 GB empaquetados en disco) orientado a contextos largos — hasta **256K denso** y **1M sparse** — en GPUs de consumo de **8 GB VRAM**.

## Logros destacados

- **Base rápida en 8 GB (`main`, `base-3 + dp4a` + CUDA Graphs):** **`19.78 tok/s`** en decode a 4K (`9.70×` vs M2 `2.04 tok/s`), **`6.77 GB`** alloc, **`1.46 GB`** RSS, paridad exacta `64/64`.
- **Decodificación especulativa *lossless* en `tq3` (`B=K+1`, `0 B` VRAM extra):** **`44.79 tok/s`** en edición de código (`2.26×` vs `19.86`, **`93.8%`** aceptación, **`4.80 tok/step`**, **`96/96`** coincidencia exacta de tokens, `6.709 / 6.820 GB` VRAM).
- **Mejor calidad y velocidad en `131K` denso (`tq3` Hadamard-128 3-bit, `N=0, head=GPU`):** **`17.79–17.84 tok/s`** decode, **`105.6 tok/s`** prefill, **`7.148 / 7.371 GB`** VRAM, **`1,647 MiB`** RSS — **`4/4` agujas, `5/5` partidas, `TOTAL: 1035` exacto** en evaluación real a `16K`.
- **`256K` denso en 8 GB (`tq3`, `N=4, head=GPU`):** **`11.21 tok/s`** decode, **`77.5 tok/s`** prefill (`20.4×` vs M2 `0.55`), **`7.264 / 7.502 GB`** VRAM.
- **Contexto nativo `1M` (`1,048,576` tokens, `shadow_int4` + C/OpenMP gather):** **`14.94 tok/s`** decode, **`144.5 tok/s`** encode, **`6.942 / 7.160 GB`** VRAM, **`5.65 GB`** RSS.
- **Calidad y pruebas verificadas:** **`57/57`** tests GPU pasando con `pytest`.

## Hardware objetivo y restricciones reales

| Componente | Especificación | Observación verificada |
|---|---|---|
| GPU principal | NVIDIA GeForce RTX 4060 Laptop GPU (`sm_89`, Ada Lovelace) | `8188 MiB` totales, `6270 MiB` libres en reposo con apps abiertas en Windows (driver `616.92`). |
| Techo práctico de VRAM (Windows) | **~6.3–7.5 GB** | WDDM/escritorio consumen ~0.5–1.5 GB; excederlo dispara *Shared Memory* por PCIe. |
| RAM del sistema | `23.69 GB` totales | `13.03 GB` libres en la medición base; `pin_memory=True` debe acotarse. |
| Interconexión | PCIe Gen4 x8 (~10–12 GB/s efectivos) | Limita el *streaming* de capas/`head.st` en decode `batch=1`. |
| Disco `C:` | `44.62 GB` libres | Suficiente para los ~6.98 GB empaquetados y el venv; insuficiente para BF16 completo (~55.7 GB). |
| GPU secundaria (descartada para Triton/BF16) | GTX 1060 Mobile (`sm_61`, Pascal, 6 GB VRAM, 24 GB RAM) | Sin soporte nativo para BF16, FP8, FlashAttention-2 ni Triton moderno. |

## Resumen de benchmarks verificados

Consulta [docs/benchmarks.md](docs/benchmarks.md) para la metodología completa, mediciones de 13 capas en DRAM fría y ramas de investigación archivadas.

| Escenario | Perfil / Modo | VRAM (`alloc / res.`) | RSS | Prefill (`tok/s`) | Decode (`tok/s`) | Calidad / Paridad |
|---|---|---:|---:|---:|---:|---|
| `4K` real (`advance 512`) | `N=0, head=GPU, fp8` | `6.835 GB` alloc | ~`1.5 GB` | **`322.46`** | **`19.78`** | `64/64` exacta |
| `4K` código (`speculative k=5`) | `N=0, head=GPU, tq3` | `6.709 / 6.820 GB` | `1.82 GB` | — | **`44.79`** (`2.26×`) | **`96/96` exacta** (`93.8%` acep.) |
| `64K` denso | `N=0, head=GPU, int4` | `7.022 GB` alloc | — | `147.8` | **`18.77`** | `64/64` vs `fp8` |
| **`131K` denso** | **`N=0, head=GPU, tq3`** (`dense131k`) | **`7.148 / 7.371 GB`** | **`1.61 GB`** | **`105.63`** | **`17.79–17.84`** | **`4/4` agujas, `5/5` partidas, `1035`** (16K) |
| **`256K` denso** | **`N=4, head=GPU, tq3`** | **`7.264 / 7.502 GB`** | **`2.13 GB`** | **`77.51`** | **`11.21`** (`20.4×` vs M2) | Mismo kernel `tq3` |
| `256K` denso (más margen) | `N=0, head_chunk=32K, tq3` (`dense256k`) | `7.005 / 7.325 GB` | `2.67 GB` | `27.11` | `8.60` | Referencia pre-1-dot |
| `256K` sparse | `shadow_fp8`, `top_pages=64` | `6.781 / 6.956 GB` | `3.24 GB` | — | `13.84` | Sparse Quest/ShadowKV |
| `512K` sparse | `shadow_int4`, `top_pages=64` | `6.834 / 7.040 GB` | `3.67 GB` | — | `13.24` | Sparse Quest/ShadowKV |
| **`1M` nativo (`1,048,544`)** | **`shadow_int4`, `top_pages=64`** | **`6.942 / 7.160 GB`** | **`5.65 GB`** | **`144.5`** | **`14.94`** | 100% del contexto nativo |

## Uso rápido (WSL2 / Linux CUDA)

```bash
# 1. Plan de memoria en seco (no carga los pesos del modelo)
python run.py --memory-plan --max-context 262144 --offload-layers 16 --head-chunk-size 16384 --kv-dtype fp8

# 2. Chat rápido en 8 GB (base-3 + dp4a + CUDA Graphs)
python run.py "Answer in one sentence. Why does ice float?" --strength low --max-tokens 128 --offload-layers 0 --no-offload-head --kv-dtype fp8 --no-recover

# 3. Mejor calidad + velocidad en 131K denso (tq3 Hadamard-128 3-bit, N=0, head=GPU)
python run.py --benchmark-context 131072 --offload-layers 0 --no-offload-head --kv-dtype tq3 --cuda-graph

# 4. 256K denso en 8 GB VRAM (tq3, N=4, head=GPU)
python run.py --benchmark-context 262144 --offload-layers 4 --no-offload-head --kv-dtype tq3 --cuda-graph

# 5. Contexto nativo 1M (1,048,576 tokens) con ShadowKV int4 + C/OpenMP gather
python run.py --benchmark-context 1048544 --benchmark-decode 32 --offload-layers 0 --no-offload-head --kv-mode shadow --kv-dtype int4 --shadow-top-pages 64 --cuda-graph

# 6. Servidor HTTP/SSE compatible con OpenAI (perfiles: fast, long64k, dense131k, dense256k, long256k, long512k, long1m)
python serve.py --profile dense131k --port 8000

# 7. Backend opcional ExLlamaV3 para Ora 1.9bpw (perfiles: ora16k, ora64k, ora131k; Apache 2.0)
python serve.py --backend exl3 --profile ora131k --port 8000
```

## Arquitectura y estructura del repositorio

- `run.py`: Punto de entrada CLI que delega en `f4puli.runner.main`.
- `serve.py`: Lanzador del servidor HTTP/SSE compatible con OpenAI sin dependencias externas.
- `f4puli/`:
  - `memory_plan.py`: Estimador de VRAM/RAM en seco (`--memory-plan`).
  - `offload.py`: `CpuEmbedding`, `LayerStreamer` con *double buffering* asíncrono y `ChunkedHead`.
  - `kv_cache.py`: `GlobalKVCache` cuantizado (`bf16`, `int8`, `fp8`, `int4`, `tq3`) con *online softmax* por bloques.
  - `local_kv.py`: `LocalRingKVCache` de ventana deslizante fija con soporte de *wrap-around*.
  - `flash_kv.py`: Kernels Triton de FlashDecoding (Split-K) y FlashAttention por tiles (`fp8`, `int8`, `int4`, `tq3`), más los helpers compartidos `choose_num_splits` y `_reduce_splitk_batch`.
  - `cuda_kernels.py`: Kernels CUDA/PTX `sm_89` compilados vía NVRTC (`base-3 dp4a`, `2-bit dp4a`, `quad_dp4a`, Hadamard-512 fusionado).
  - `cuda_graph.py`: `DecodeGraphRunner`, `ShadowDecodeGraphRunner` y `SpeculativeGraphRunner` (`B=1` / `B=K+1`).
  - `shadow_kv.py` y `shadow_gather.py`: KV paginado en RAM (`ShadowKV` / Quest landmarks) con gather paralelo en C/OpenMP.
  - `prefix_cache.py`: `PrefixSession` multi-turno con LCP rollback y `PROFILE_PRESETS`.
  - `speculative.py`: `PromptLookupDrafter` n-gram *lossless* y bucle de verificación con CUDA Graphs.
  - `fast_ops.py`: Wrappers de operaciones lineales/atención que conectan pesos empaquetados y kernels propios.
  - `exl3_backend.py`: `ExLlamaV3Session` opcional con import *lazy* (`ora16k`/`ora64k`/`ora131k`) para servir `Ora 1.9bpw` (EXL3) vía `serve.py --backend exl3`.
  - `server.py`: Manejador HTTP/SSE con validación de entrada, OpenAI Tool Calling (`tools`, `tool_choice`, `tool_calls`, `response_format`) y lock de serialización GPU.
  - `tools.py`: Parser puro en stdlib para Tool Calling de OpenAI (`<atem:function_calls>`), llamadas paralelas, coerción por esquema JSON y normalización para `chat_template.jinja`.
- `docs/`: [audit.md](docs/audit.md), [benchmarks.md](docs/benchmarks.md), [optimization_techniques.md](docs/optimization_techniques.md).
- `tests/test_f4puli.py`: Suite de pruebas unitarias, paridad, CUDA Graphs, tool calling y servidor (`57/57 PASSED`).
- `pyproject.toml` y `.gitattributes`: Metadatos de empaquetado, configuración de `pytest`/`ruff` y normalización LF.

## Hoja de ruta

| Fase | Alcance | Estado |
|---|---|---|
| **Fase 0** | Auditoría del entorno local (Python, PyTorch, CUDA, Triton, `transformers`, WSL2). | Completada ([docs/audit.md](docs/audit.md)) |
| **Fase 1** | Auditoría de `chat.py`, `config.json`, `pack.json` y kernels Triton originales. | Completada ([docs/audit.md](docs/audit.md)) |
| **Fase 1B** | Control estricto de memoria (`--max-context`, `--prefill`, `--memory-plan`). | Completada (`f4puli/memory_plan.py`) |
| **Fase 2** | Offloading selectivo (`embedding.st` en CPU, `--offload-layers` con *double buffering*, `ChunkedHead`). | Completada (`f4puli/offload.py`) |
| **Fase 3** | KV cache global cuantizado (`fp8`, `int8`, `int4`, `tq3` Hadamard-128) + kernels FlashDecoding. | Completada (`f4puli/kv_cache.py`, `f4puli/flash_kv.py`) |
| **Fase 4** | Paridad, calidad en contexto largo, benchmarks 4K–1M, `tq3` especulativo y tooling limpio. | Completada ([docs/benchmarks.md](docs/benchmarks.md)) |

## Desarrollo y pruebas

```bash
# Ejecutar toda la suite de pruebas (requiere GPU CUDA en WSL2/Linux)
python -m pytest tests/test_f4puli.py -v

# Revisión opcional de estilo/lint configurada en pyproject.toml
ruff check .
```

## Otros enfoques explorados

1. **`llama.cpp` + `TQ1_G` (7.6 GB) + parche:** preserva pesos ternarios rotados para CPU/Metal (útil en laptops con 24+ GB RAM).
2. **GGUF estándar (`Q4_K_M`..`Q8_0`, 16.9–29.6 GB):** descarta la rotación ternaria; excede 8 GB VRAM + 10–13 GB RAM.
3. **Ramas de investigación archivadas en `origin`:**
   - `exp/base3-fast-gemv` (`b2ecb6f`): auditoría DRAM fría `base-3` (techo `uint4` `255.3 GB/s`, `dp4a` `119.4 GB/s`, `T-MAC` en L2 `35.4–37.7 GB/s`).
   - `exp/adamas-hadamard-shadow` (`fcd84be`): landmarks Hadamard-128 en Quest (`+11.9%` prefill `1M`, `-4.7%` decode `1M`).
   - `exp/self-spec-layerskip` (`cf3050a`): curva de aceptación *Layer-Skip / Early-Exit* sin entrenamiento (`skip_12_local` `84.4%` prosa / `95.3%` código, `< 1.10×` speedup neto).
4. **WSL2 vs Windows nativo:** WSL2 elimina la fricción de `triton-windows` y controla la RAM mediante `.wslconfig`.

## Atribución y licencia

**Based on Loyal Puli 1.5 by Loyal.**

Repositorio de investigación open source. Los pesos del modelo (`models/`, `*.st`, `*.safetensors`, `*.gguf`), notas locales (`research/`) y registros de regresiones (`defects/`) están excluidos en `.gitignore` y **no** se redistribuyen aquí.
