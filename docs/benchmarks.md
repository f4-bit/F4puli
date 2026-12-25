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

---

## 5. Milestone 3 — Custom Kernels Triton (Antes vs Después)

Se agregaron dos módulos activos por defecto (`--fast-kernels`, desactivables con `--no-fast-kernels`):
- **`f4puli/fast_ops.py`**: GEMV ternario multi-fila (`BLOCK_M=8`) con `EXP2_LUT` en L1, `Ref`/`Scale` hoist y desempaquetado base-3 en registros con multiplicadores mágicos exactos (`1.42×` sobre `_mv` en `19968×6656`) + **prefill por chunks de 2048 filas** (~27 MB pico temporal en lugar de ~265 MB).
- **`f4puli/flash_kv.py`**: **FlashDecoding Split-K GQA 16:1** y **FlashAttention causal** en Triton para KV `fp8`/`int8` (Tensor Cores BF16 `tl.dot`, acumuladores FP32). En microbenchmark de 1 capa global: **`102.73 ms → 0.715 ms` a 256K (`143.6× speedup`, `rel_err = 0.00302`)**.
- **Tests GPU:** `pytest tests/test_f4puli.py -v` -> **22/22 PASSED** (`7.52s`).

### Paridad greedy con fast kernels (`64` tokens, `offload=8`, `fp8`)
- **64/64 tokens idénticos** al baseline sin offload (`bf16`).
- `Peak alloc`: `5.587 → 5.403 GB` (`Reserved: 5.673 → 5.461 GB`), `Time: 30.60s → 28.00s` (`2.09 → 2.29 tok/s` incl. prefill).

### Comparativa A/B — Escalado de contexto (`fp8`, `head_chunk=16384`)

| Contexto | VRAM Pico M2 → **M3** | Δ VRAM | Prefill M2 → **M3** (`tok/s`) | Decode M2 → **M3** (`tok/s`) | Speedup Decode |
|---:|---:|---:|---:|---:|---:|
| **16K (`N=14`)** | 5.867 → **4.877 GB** | **−0.99 GB** | 114.52 → **136.83** | 1.99 → **2.49** | **1.25×** |
| **64K (`N=14`)** | 6.198 → **5.210 GB** | **−0.99 GB** | 64.41 → **151.77** | 1.34 → **2.50** | **1.87×** |
| **131K (`N=14`)** | 6.642 → **5.654 GB** | **−0.99 GB** | 38.89 → **140.53** | 0.93 → **2.50** | **2.69×** |
| **256K (`N=14`)** | 7.550 → **6.562 GB** | **−0.99 GB** | 20.42 → **123.62** (**6.05×**) | 0.55 → **2.47** | **4.49×** |
| **256K (`N=16`)** | — → **6.339 GB** (`6.484` res.) | — | **125.34** | **2.58** | **4.69×** |

### Barrido de `--offload-layers` con fast kernels (`CTX=16,384`, `fp8`, `head_chunk=16384`)

| `--offload-layers` | `peak_alloc_gb` | `peak_reserved_gb` | `RSS` (MiB) | `prefill_tok_s` | `decode_tok_s` |
|---:|---:|---:|---:|---:|---:|
| **0** | 6.220 GB | 6.424 GB | 2,646.8 | **179.72** | **2.93** |
| **4** | 5.997 GB | 6.170 GB | 3,140.7 | **176.21** | **2.88** |
| **8** | 5.549 GB | 5.723 GB | 3,676.7 | **172.26** | **2.79** |
| **14** | **4.877 GB** | **5.069 GB** | 4,478.5 | **173.00** | **2.67** |

### Siguiente frontera de velocidad
- El decode es ahora prácticamente **plano de 16K a 256K (`2.49 → 2.47 tok/s`)** y **256K cabe en `6.34 GB` (`N=16`)**.
- Para dar el siguiente salto real (`3 tok/s → 8–12+ tok/s`), el próximo paso es un **custom kernel CUDA C++/PTX** para las proyecciones ternarias (`packed_ops._mv`) evitando la sobrecarga de desempaquetado en Triton (donde cada proyección MLP aún toma `~1.50 ms` frente al techo físico de BW de `~0.12 ms`).
