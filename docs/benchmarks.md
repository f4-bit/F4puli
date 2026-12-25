# Resultados de paridad y benchmarks — F4puli

Fecha: 2026-12-25.

## Entorno de medición
- **Hardware:** NVIDIA GeForce RTX 4060 Laptop GPU (`8188 MiB`, `sm_89`), `23.69 GB` RAM total (`10 GiB` libres en WSL2 + `3 GiB` swap).
- **Software (WSL2 Ubuntu):** Python `3.11.17`, PyTorch `2.11.0+cu128`, Triton `3.6.0`, Transformers `5.27.1`, `safetensors 0.8.0`.
- **Integridad de pesos:** `SHA256SUMS` verificado sobre los 71 archivos (`6.98 GB` en disco; `scales.st` = `210.27 MB`, `layer-XX.st` = `105.44 MB` c/u, `head.st` = `714.47 MB`, `embedding.st` = `546.35 MB`).
- **Tests unitarios/adversariales en GPU:** `pytest tests/test_f4puli.py -v` -> **7/7 PASSED** (`4.98s`), incluyendo `fa.py` self-test (error relativo máx. `0.0033`).

---

## 1. Paridad numérica (contexto corto, decoding greedy, 64 tokens)

Prompt: `"Answer in one sentence. Why does ice float?" --strength low --max-tokens 64 --max-context 512 --no-recover --raw` (162 tokens de entrada).

| Configuración | `kv_dtype` | Offload (`emb`/`head`/`layers`) | Coincidencia vs sin offload | `peak_alloc_gb` | `peak_reserved_gb` | `RSS` (MiB) | Tiempo total (`tok/s` incl. prefill) |
|---|---|---:|---:|---:|---:|---:|---:|
| Referencia sin offload | `bf16` | `off` / `off` / `0` | baseline (64/64) | 7.407 GB | 7.493 GB | 3,227.1 | 27.03s (`2.37`) |
| Optimizado BF16 | `bf16` | `on` / `on` / `8` | **64/64 exacta** | **5.590 GB** | 5.677 GB | 3,759.1 | 31.28s (`2.05`) |
| Optimizado FP8 | `fp8` | `on` / `on` / `8` | **64/64 exacta** | **5.587 GB** | 5.673 GB | 3,920.1 | 30.60s (`2.09`) |
| Optimizado INT8 | `int8` | `on` / `on` / `8` | **64/64 exacta** | **5.587 GB** | 5.673 GB | 3,934.8 | 30.33s (`2.11`) |

- El offloading (`embedding.st` en CPU + `head.st` chunked + `8` capas con double buffering) **ahorra 1.82 GB de VRAM** manteniendo **paridad token-a-token exacta** en los 64 tokens generados tanto en `bf16` como en `fp8` e `int8`.

---

## 2. Escalado de contexto (16K → 256K tokens)

**Metodología:** Para cada longitud `N`, se pre-asignan y rellenan los 13 KV caches globales con datos sintéticos (`fill_synthetic`) hasta `N - 512`, luego se ejecuta un **prefill real de 512 tokens** y un **decode real de 16 tokens** con `--offload-embedding --offload-head --head-chunk-size 16384 --offload-layers 14`.

| Contexto (`N`) | `kv_dtype` | `prefill_tok_s` (real 512) | `decode_tok_s` (real 16) | `peak_alloc_gb` | `peak_reserved_gb` | `RSS` (MiB) |
|---:|---|---:|---:|---:|---:|---:|
| **16,384** (16K) | `fp8` | **114.52** | **1.99** | **5.867 GB** | 6.455 GB | 4,602.3 |
| **65,536** (64K) | `fp8` | **64.41** | **1.34** | **6.198 GB** | 6.849 GB | 4,602.5 |
| **131,072** (131K) | `fp8` | **38.89** | **0.93** | **6.642 GB** | 7.040 GB | 4,602.5 |
| **262,144** (256K) | `fp8` | **20.42** | **0.55** | **7.550 GB** | 7.896 GB | 4,602.6 |
| **131,072** (131K) | `int8` | **39.00** | **0.92** | **6.642 GB** | 7.040 GB | 4,616.8 |
| **262,144** (256K) | `int8` | **21.75** | **0.58** | **7.550 GB** | 7.896 GB | 4,616.5 |

- **256K (`262,144` tokens) ejecutó sin OOM** en una GPU de 8 GB con `4.6 GB` de RSS del proceso.
- **Brecha frente a la estimación `--memory-plan`:** el plan estimaba `7.01 GB` para 256K/`N=14`, mientras que el pico real medido fue **`7.550 GB`** (`~0.54 GB` extra en workspace temporal de atención/CUDA). Para quedar estrictamente debajo de `7.0 GB` en Windows a 256K conviene usar `--offload-layers 18` o `20`.

---

## 3. Barrido de `--offload-layers` (`CTX=16,384`, `fp8`, `head_chunk=16384`)

| `--offload-layers` | `peak_alloc_gb` | `peak_reserved_gb` | `RSS` (MiB) | `prefill_tok_s` | `decode_tok_s` |
|---:|---:|---:|---:|---:|---:|
| **0** | 7.208 GB | 7.833 GB | 2,770.6 | **119.79** | **2.04** |
| **4** | 6.984 GB | 7.592 GB | 3,264.1 | **118.52** | **2.03** |
| **8** | 6.536 GB | 7.139 GB | 3,799.9 | **116.09** | **2.02** |
| **14** | **5.867 GB** | **6.455 GB** | 4,602.2 | **117.72** | **2.01** |

---

## 4. Hallazgo principal para la siguiente iteración (custom kernels)

Contrario a nuestra hipótesis teórica inicial (donde asumíamos que el *streaming* por PCIe Gen4 x8 limitaría el decode desde `N=8`), **descargar 14 capas ahorra `1.34 GB` de VRAM con solo ~1.5% de penalización (`2.04 → 2.01 tok/s`)**:

1. **Cuello de botella #1 (contexto corto/medio):** El kernel Triton `_mv` de `packed_ops.py` corre actualmente a **~2.04 tok/s (`~490 ms/tok`)** en la RTX 4060 Laptop GPU, por lo que el `copy_stream` asíncrono oculta por completo las transferencias PCIe de las 14 capas descargadas. Un **custom kernel CUDA/PTX o Triton GEMV/GEMM ternario vectorizado** (estilo BitBLAS/Marlin/LUT-GEMM) es la palanca de mayor impacto general.
2. **Cuello de botella #2 (64K–256K):** `decode_tok_s` cae de `1.99` (16K) a `0.55 tok/s` (256K) porque nuestra atención *chunked online-softmax* descuantiza `K/V` a FP32 en bloques desde PyTorch. Sustituirla por un **custom kernel Triton/CUDA FlashDecoding FP8/INT8** eliminaría ese coste cuadrático de memoria/cómputo.
