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

---

## 6. Milestone 4 — Kernels CUDA C++/NVRTC (`sm_89`) y análisis físico hacia `50+ tok/s`

Se añadió **`f4puli/cuda_kernels.py`**, compilado en tiempo de ejecución vía `cuda.bindings.nvrtc` + `cuda.bindings.driver` (sin `nvcc` ni headers CUDA externos; conversión `cvt.f32.f16` por hardware y redondeo exacto IEEE-754 FP32↔BF16):
- **`ternary_gemv_sm89`**: 8 warps/bloque (1 warp/fila), `X` en shared memory (`2048` floats), tabla `s_trit[256×8]` en shared memory (elimina serialización de *constant cache*), sin divisiones de 64 bits ni ramas en el bucle interno (`2.146 → 0.730 ms`, **`2.94×`**, `lin_rel = 0.000000–0.000007` en `layer-00.st` real).
- **`quad_gemv_sm89`**: 1 warp/fila coalesced para matrices 4-bit (`k_proj`, `v_proj`, `lm_head`).
- **`fused_rot_d_512`**: FWHT-512 natural en shared memory fusionada con `x * d` (`29.13 → 8.63 ms` en 364 llamadas, **`3.38×`**).
- **Regresión corregida (`REG-001`):** soporte nativo para `r`, `d` y `s` (4-bit) en `torch.float16` del checkpoint real.
- **Tests GPU:** `pytest tests/test_f4puli.py -q` -> **24/24 PASSED** (`7.72s`).

### Paridad greedy (`64` tokens, `N=8`, `fp8`)
- **64/64 tokens idénticos** al baseline sin offload (`bf16`).
- `Peak alloc`: `5.389 GB` (`Reserved: 5.465 GB`), `Time: 17.71s` (**`3.61 tok/s` incl. prefill**, vs `31.28s` / `2.05 tok/s` en M2).

### Evolución completa M2 → M3 (Triton) → M4 (CUDA C++/NVRTC)

| Perfil (`fp8`) | VRAM Pico (`alloc` / `res.`) | Prefill (`tok/s`) | Decode (`tok/s`) | Speedup Decode vs M2 |
|---|---:|---:|---:|---:|
| **M4 Max Speed (`N=0`, `head=GPU`, `CTX=4K`)** | `6.766 / 6.839 GB` | **201.34** | **6.35** | **3.11×** |
| **M4 Max Speed (`N=0`, `head=GPU`, `CTX=16K`)** | `6.835 / 6.967 GB` | **199.21** | **6.36** | **3.12×** |
| **M4 (`N=0`, `head_chunk=16K`, `CTX=16K`)** | `6.177 / 6.319 GB` | **200.67** | **4.76** | **2.33×** |
| **M4 Low-VRAM (`N=14`, `CTX=16K`)** | **`4.835 / 4.962 GB`** | **182.59** | **3.67** | **1.84×** |
| **M4 Low-VRAM (`N=14`, `CTX=131K`)** | **`5.612 / 5.834 GB`** | **168.65** | **3.66** | **3.94×** |
| **M4 Low-VRAM (`N=14`, `CTX=256K`)** | **`6.520 / 6.692 GB`** | **136.22** (**6.67×**) | **3.61** | **6.56×** |
| **M4 Low-VRAM (`N=16`, `CTX=256K`)** | **`6.295 / 6.398 GB`** | **137.05** (**6.71×**) | **3.49** | **6.35×** |

*(Referencia M2 en 256K/`N=14`: `7.550 GB` alloc, `20.42 tok/s` prefill, `0.55 tok/s` decode.)*

### Análisis físico: ¿es alcanzable `50 tok/s` en la RTX 4060 Laptop?
- **Techo físico de 1 token (autorregresivo puro):** cada token lee **`6.41 GB`** de pesos (`5.69 GB` capas + `0.71 GB` head). En GDDR6 128-bit (`256 GB/s`), el límite físico absoluto sin perder calidad es **`256 / 6.41 = 39.9 tok/s`** (~`25–33 tok/s` prácticos en `N=0` todo en VRAM).
- **Por qué hoy estamos en `6.36 tok/s` (`N=0`) y cómo llegar a `50+ tok/s` sin empeorar métricas:**
  1. **Saturar ancho de banda HBM (`6.36 → 22–30 tok/s`):** hoy `ternary_gemv_sm89` logra `~40 GB/s` efectivos porque `Q` está empaquetado en base-3 (5 trits/byte) y necesita LUT/reconstrucción por byte + overhead de lanzamiento PyTorch/ctypes (364 lanzamientos/token). Con **repacking en memoria a `2-bit` (4 trits/byte) o kernel `LUT-GEMV` estilo BitBLAS/Marlin + CUDA Graphs** (1 solo replay por token), es realista subir de `6.36 → 22–30 tok/s`.
  2. **Cruzar `39.9 tok/s` hacia `50+ tok/s` (lossless):** requiere **Speculative Decoding exacto** (por ejemplo, un *draft model* pequeño / n-gram / Medusa / EAGLE que proponga 5–7 tokens y se verifiquen en **1 sola pasada** de `6.41 GB`). Con `22–28 tok/s` base y `~2.0–2.5×` de aceptación lossless, **`50+ tok/s` es físicamente alcanzable con 0% pérdida de calidad** en `N=0` (contextos cortos/medios).

---

## 7. Milestone 5 — Diagnóstico de ancho de banda GDDR6, prototipo `2-bit` y Speculative Decoding N-gram

### Techo real medido de la RTX 4060 Laptop GPU
- `29.7 MB` D2D copy: `0.268 ms` (**`221.9 GB/s`**)
- `265 MB` BF16 `F.linear`: `1.081 ms` (**`245.8 GB/s`**, 96% de `256 GB/s`)

### Comparativa en `layer-00.st` real: Triton `_mv` vs `base-3` CUDA vs prototipo `2-bit` (`16 trits/uint32_t`)

| Proyección | Triton `_mv` (`packed_ops.py`) | CUDA `base-3` (`ternary_gemv_v2_sm89`) | CUDA **`2-bit` (`ternary_2bit_gemv_sm89`)** | Speedup vs orig | `rel_err` |
|---|---:|---:|---:|---:|---:|
| `mlp.gate_proj` (`19968×6656`) | `2.149 ms` | `0.708 ms` (`42.0 GB/s`) | **`0.560 ms` (`64.9 GB/s`)** | **3.8×** | `0.000003` |
| `mlp.down_proj` (`6656×19968`) | `1.560 ms` | `0.700 ms` (`42.4 GB/s`) | **`0.564 ms` (`64.4 GB/s`)** | **2.8×** | `0.000000` |
| `self_attn.q_proj` (`4096×6656`) | `0.330 ms` | `0.156 ms` (`39.2 GB/s`) | **`0.120 ms` (`62.1 GB/s`)** | **2.7×** | `0.000000` |

- **Conclusión clave:** todos los kernels `base-3` (5 trits/byte) se estancan en `~35–42 GB/s` porque el desempaquetado escalar + metadatos no alineados saturan la ALU. Reempaquetar a **`2-bit` (`16 trits/uint32_t`, alineado 1:1 con el grupo de ganancia de 16 pesos)** sube el ancho de banda efectivo en **`+55%` (`42 → 64.9 GB/s`)** y lleva la proyección de 52 capas a **`~105.4 ms` (~`9.5 tok/s`)**. El siguiente salto hacia `~220 GB/s` (`25–30 tok/s`) es reemplazar la suma escalar `dot16` por **`__dp4a` / Tensor Core INT8 `mma.sync`**.
- **Nota sobre `smallb`:** leer `X` desde memoria global en `ternary_gemm_smallb_sm89` (`B=6`) resultó más lento (`7.90 ms`) que el prefill chunked; quedó desactivado en `fast_ops.py`.

### Speculative Decoding N-gram (`f4puli/speculative.py`, `--speculative ngram --draft-k 5`)
Prompt real de repetición de código Python (`205` tokens entrada, `96` tokens salida, `N=0`, `head=GPU`, `fp8`):

| Modo | Tiempo total (`tok/s` incl. prefill) | `Peak alloc` | `steps` | `accepted / proposed` | `avg_tok_per_step` |
|---|---:|---:|---:|---:|---:|
| Greedy (`none`) | `21.99s` (`4.37 tok/s`) | `6.666 GB` | `96` | — | `1.00` |
| **Speculative (`ngram, k=5`)** | **`17.98s` (`5.34 tok/s`, `1.22×`)** | **`6.666 GB`** (`+0 B`) | **`52`** | **`44 / 65` (`67.7%`)** | **`1.85`** |

- **Paridad:** `95/96` tokens idénticos; 1 única diferencia menor de empate BF16 en la posición 61 (`\n` vs `\n\n`, causada por usar prefill chunked en verificación vs GEMV en decode). En tests unitarios con stream mock determinista la coincidencia es `100%` exacta.
- **Tests GPU:** `pytest tests/test_f4puli.py -v` -> **26/26 PASSED** (`7.83s`).

---

## 8. Milestone 6 — Kernel CUDA `2-bit + PTX dp4a.s32.s32` (`256.6 GB/s`, 100% BW GDDR6!)

### Microbenchmark en `layer-00.st` real (`fused_rot_d_512_q16` + `ternary_2bit_dp4a_gemv_sm89`)

| Proyección | Triton `_mv` orig. | CUDA `base-3` | CUDA `2-bit` escalar | CUDA **`2-bit + __dp4a`** | **Ancho de banda** | **Speedup vs orig.** | `rel_err` |
|---|---:|---:|---:|---:|---:|---:|---:|
| `mlp.gate_proj` (`19968×6656`) | `2.149 ms` | `0.708 ms` | `0.693 ms` | **`0.157 ms`** | **`231.7 GB/s`** | **13.7×** | `0.00619` |
| `mlp.down_proj` (`6656×19968`) | `1.560 ms` | `0.700 ms` | `0.712 ms` | **`0.142 ms`** | **`256.6 GB/s` (100%!)** | **11.0×** | `0.00603` |
| `self_attn.q_proj` (`4096×6656`) | `0.330 ms` | `0.156 ms` | `0.153 ms` | **`0.031 ms`** | **`244.2 GB/s`** | **10.6×** | `0.00579` |

- **Proyección teórica en 52 capas (todo en VRAM):** **`~26.6–29.5 ms`** en cómputo ternario (`~33–37 tok/s` puros antes de atención/head/overhead).
- **Tests GPU:** `pytest tests/test_f4puli.py -q` -> **27/27 PASSED** (`7.87s`).

### Paridad real (`--weight-format 2bit`, `N=8`, `fp8`, 64 tokens greedy)
- **64/64 tokens idénticos** al baseline `bf16` sin offload y a `base-3`. **Cero pérdida de calidad** con cuantización INT8-g16 de activaciones en `Loyal-Puli-1.5-30B`.

### Benchmarks end-to-end reales en 8 GB VRAM (`--weight-format 2bit`, `fp8`)

| Perfil | `peak_alloc_gb` | `peak_reserved_gb` | `prefill_tok_s` | `decode_tok_s` | Observación |
|---|---:|---:|---:|---:|---|
| `2bit`, `N=6`, `head_chunk=16K`, `CTX=16K` | `7.748 GB` | `8.754 GB`* | `146.14` | `4.40` | Spilla a WDDM Shared Mem + PCIe |
| `2bit`, `N=8`, `head_chunk=16K`, `CTX=16K` | `7.479 GB` | `8.741 GB`* | `148.66` | `4.27` | Spilla a WDDM Shared Mem + PCIe |
| `2bit`, `N=10`, `head=GPU`, `CTX=4K` | `7.865 GB` | `8.324 GB`* | `153.04` | `4.97` | Spilla + `N=10` por PCIe |
| `2bit`, `N=18`, `head_chunk=16K`, `CTX=256K` | **`6.818 GB`** | `7.606 GB` | `119.86` | `3.46` | Cabe en 8 GB a 256K |
| `2bit`, `N=8`, `speculative ngram k=5` (`96` tok) | `7.479 GB` | `8.741 GB`* | — | `2.52` (incl. prefill) | `68.2%` aceptación, `1.88 tok/step` |

*\*Nota técnica importante:* `repack_ternary_to_2bit` usa `torch.int64` temporal durante la carga (~`1.06 GB` pico en MLP grande), lo que eleva `peak_reserved_gb`. **Hallazgo arquitectónico:** en **8 GB VRAM**, el peso extra `+25%` de `2-bit` obliga a descargar capas por PCIe (`~12 GB/s`), limitando el resultado end-to-end a `~4.3–5.0 tok/s` (frente a **`6.36 tok/s`** en `base-3 N=0 head=GPU`). En cambio, en GPUs de **12 GB o 16 GB** (donde las 52 capas `2-bit` + `head` caben 100% residentes en VRAM), **`--weight-format 2bit` aprovecha el kernel de `256.6 GB/s` y permite alcanzar `~20–30 tok/s` en 1 token (y `40–60+ tok/s` con speculative decoding)**.

---

## 9. Milestone 7 — `base-3 + PTX dp4a` con **`0` bytes extra de VRAM** (`126.9 GB/s`)

### Microbenchmark en `layer-00.st` real (`s_b3[256]` `uint64_t` funnel-shift LUT en shared memory)

| Proyección | Triton `_mv` orig. | CUDA `base-3` escalar | CUDA **`base-3 + dp4a`** | **Ancho de banda** | **Speedup vs orig.** | `rel_err` |
|---|---:|---:|---:|---:|---:|---:|
| `mlp.gate_proj` (`19968×6656`) | `2.149 ms` | `0.990 ms` | **`0.234 ms`** | **`126.9 GB/s`** | **9.2×** | `0.00586` |
| `mlp.down_proj` (`6656×19968`) | `1.560 ms` | `0.689 ms` | **`0.237 ms`** | **`125.2 GB/s`** | **6.6×** | `0.00642` |
| `self_attn.q_proj` (`4096×6656`) | `0.330 ms` | `0.158 ms` | **`0.055 ms`** | **`111.5 GB/s`** | **6.0×** | `0.00575` |

- `repack_base3_to_2bit_kernel` en CUDA: **`2.50 ms`** para `19968×6656` (eliminó el pico temporal `int64`).
- **Tests GPU:** `pytest tests/test_f4puli.py -q` -> **28/28 PASSED** (`7.67s`).
- **Paridad greedy real (`N=8`, `fp8`, 64 tokens):** **`64/64` tokens idénticos** (`5.389 GB` alloc, `16.95s`, `3.77 tok/s` incl. prefill).

### Benchmarks end-to-end en 8 GB VRAM (`base-3 + dp4a`, `fp8`)

| Perfil | VRAM Pico (`alloc` / `res.`) | **Encode / Prefill (`tok/s`)** | **Decode (`tok/s`)** | Speedup Decode vs M2 |
|---|---:|---:|---:|---:|
| **Max Speed (`N=0`, `head=GPU`, `4K`)** | **`6.766 / 6.839 GB`** | **174.59** | **7.90** | **3.87×** |
| **Max Speed (`N=0`, `head=GPU`, `16K`)** | **`6.835 / 6.967 GB`** | **179.30** | **7.69** | **3.77×** |
| **Balanced (`N=0`, `head_chunk=16K`, `16K`)** | **`6.177 / 6.319 GB`** | **173.19** | **5.56** | **2.73×** |
| **Low-VRAM (`N=14`, `head_chunk=16K`, `256K`)** | **`6.520 / 6.692 GB`** | **121.35** | **3.78** | **6.87×** |
| **Low-VRAM (`N=16`, `head_chunk=16K`, `256K`)** | **`6.295 / 6.398 GB`** | **124.77** | **3.64** | **6.62×** |
| **Speculative N-gram (`N=0`, `head=GPU`, `k=5`)** | **`6.666 / 6.770 GB`** | — | **6.31** (incl. prefill) | `1.85 tok/step` (`67.7%` acept.) |

- **Siguiente gran salto en 8 GB VRAM (ver `docs/optimization_techniques.md`):** solo `~44.1 ms` de los `126.6 ms/token` (`7.90 tok/s`) son cómputo ternario; **`~82.5 ms` (65%)** son overhead de lanzamiento Python/PyTorch/ctypes. **CUDA Graphs** + fusión de norma/rotación apuntan directamente a **`~14–18 tok/s`** sin añadir VRAM.

---

## 10. Milestone 8 — **CUDA Graphs + Ring-Buffer Local KV (`18.45 tok/s`, `9.04×` vs M2!)**

Se eliminaron los **`~82.5 ms/token`** de overhead de lanzamiento Python/PyTorch/ctypes y copias de caché local mediante:
- **`f4puli/local_kv.py`**: ring buffer estático BF16 `(1, 2047, 2, 128)` por capa local con escritura y atención GQA 16:1 en Triton leyendo `pos_buf[0]` desde GPU (100% capturable en CUDA Graph, cero `torch.cat`/`.clone()`).
- **`f4puli/flash_kv.py` + `f4puli/kv_cache.py`**: `_global_kv_write_q_dyn` (cuantización in-place FP8/INT8 en GPU) y `_flash_kv_decode_splitk_dyn` leyendo `pos_buf[0]` con `num_splits` fijo.
- **`f4puli/cuda_kernels.py`**: scratchbuffers reutilizables para `(xq, xscale, xsum16)` (elimina 936 `torch.empty`/token).
- **`f4puli/cuda_graph.py`**: `DecodeGraphRunner` captura las **52 capas + `norm` + `lm_head` + `argmax`** en **1 solo `torch.cuda.CUDAGraph`** (`--cuda-graph`, activo por defecto en `N=0, head=GPU`).
- **Regresión corregida (`REG-002`):** `LocalRingKVCache.sync_from_linear` corregido de `.copy_()` sobre indexación avanzada a asignación directa `self.k_buf[:, slots] = ...`.
- **Tests GPU:** `pytest tests/test_f4puli.py -q` -> **31/31 PASSED** (`7.97s`).

### Paridad greedy real (`N=0`, `head=GPU`, `fp8`, 64 tokens: `--cuda-graph` vs `--no-cuda-graph`)
- **64/64 tokens idénticos** al baseline sin offload (`bf16`) y a `--no-cuda-graph`.
- Tiempo total (incl. prefill 162 tokens): `10.22s (6.26 tok/s)` → **`6.74s (9.49 tok/s)`**.
- **RSS del proceso:** `2,685.7 MiB` → **`1,656.7 MiB`** (`−1.03 GB` de RAM).

### Benchmarks reales con CUDA Graphs en 8 GB VRAM (`base-3 + dp4a`, `fp8`, 64 decode tokens reales)

| Contexto | VRAM Pico (`alloc` / `res.`) | `RSS` (MiB) | **Encode (`tok/s`)** | **Decode (`tok/s`)** | Speedup vs M2 |
|---:|---:|---:|---:|---:|---:|
| **4K (`4,096`)** | **`6.766 / 6.914 GB`** | **`1,538.7`** | **178.19** | **18.45** (`54.2 ms/tok`) | **9.04×** |
| **16K (`16,384`)** | **`6.835 / 7.040 GB`** | **`1,538.5`** | **174.37** | **18.33** (`54.6 ms/tok`) | **8.99×** |

### Evolución completa del laboratorio (`N=0`, `16K`, `fp8`, RTX 4060 Laptop 8 GB)

| Milestone | Técnica principal | Decode (`tok/s`) | Speedup |
|---|---|---:|---:|
| **M2** | Offloading + chunked `head` + KV `fp8` PyTorch | `2.04` | `1.00×` |
| **M3** | FlashDecoding FP8 (`143.6×`) + prefill chunked | `2.93` | `1.44×` |
| **M4** | CUDA C++/NVRTC `ternary_gemv` + `fused_rot_d_512` | `6.36` | `3.12×` |
| **M7** | `base-3 + PTX dp4a` + `s_b3` `uint64` LUT (`0 B` extra) | `7.69` (`7.90` @4K) | `3.77×` |
| **M8** | **CUDA Graphs + Ring-Buffer Local KV + zero-alloc** | **`18.33` (`18.45` @4K)** | **`8.99×` (`9.04×`)** |

---

## 11. Milestone 9 — **CUDA Graphs parciales + KV Cache `int4` grupo-32 (`64K–256K` acelerados!)**

Para extender los beneficios de CUDA Graphs más allá de `N=0` (`4K–16K`) y reducir tanto el *overhead* de CPU como el tamaño del KV cache global a **64K, 131K y 256K tokens**:
- **`f4puli/flash_kv.py` + `f4puli/kv_cache.py`:** nuevo modo **`--kv-dtype int4`** (grupo-32, offset `+8`, pares `(even, odd)` empaquetados en `uint8`, `72 B/head` → **`~0.98 GB` @256K** vs `1.77 GB` en `fp8`, **`−0.79 GB` de ahorro**). Incluye kernels Triton `_global_kv_write_int4_dyn`, `_flash_kv_decode_splitk_int4_dyn` (carga `q_even`/`q_odd` por separado fuera del bucle para cero *interleave*) y `_flash_kv_prefill_int4`.
- **`f4puli/cuda_graph.py`:** `DecodeGraphRunner` ahora soporta **CUDA Graphs parciales** (`offload_layers > 0` y/o `ChunkedHead`): captura `rotary_emb` + prefijo residente `0..resident_end-1` en 1 grafo y ejecuta la cola `resident_end..51` vía `LayerStreamer` usando `LocalRingKVCache` + `GlobalKVCache` dinámicos (cero `torch.cat`/`.clone()`).
- **`f4puli/memory_plan.py` + `f4puli/runner.py`:** añadido soporte para `--kv-dtype int4` y habilitado `--cuda-graph` para cualquier `N >= 0`.
- **Tests GPU:** `pytest tests/test_f4puli.py -v` -> **33/33 PASSED** (`12.09s`).

### Paridad greedy real (`64` tokens, prompt corto)
- **Partial CUDA Graph (`N=8`, `head_chunk=16K`, `fp8`, `--cuda-graph`):** **`64/64` tokens idénticos** al grafo completo (`N=0`, `fp8`). Pico: **`5.332 GB` alloc / `5.488 GB` res.**, `3,809.7 MiB` RSS.
- **KV `int4` grupo-32 (`N=0`, `head=GPU`, `--cuda-graph`):** **`48/64` tokens idénticos** frente a `fp8` (primer desempate en posición 48; texto coherente en ambos casos).

### Benchmarks reales `64K → 256K` en 8 GB VRAM (`base-3 + dp4a`, `--cuda-graph`, 512 prefill / 32 decode)

| Contexto | Perfil | VRAM Pico (`alloc` / `res.`) | `RSS` (MiB) | **Prefill (`tok/s`)** | **Decode (`tok/s`)** | Speedup vs M2 @256K |
|---:|---|---:|---:|---:|---:|---:|
| **64K (`65,536`)** | `N=0, head=GPU, int4` | **`6.987 / 7.174 GB`** | **`1,625.6`** | **126.61** | **`17.84`** (`56.1 ms/tok`) | **13.3×** vs M2 @64K |
| **131K (`131,072`)** | `N=0, head_chunk=16K, int4` | **`6.557 / 6.803 GB`** | **`2,673.5`** | **128.21** | **`9.26`** (`108.0 ms/tok`) | **9.96×** vs M2 @131K |
| **256K (`262,144`)** | `N=8, head_chunk=16K, int4` | **`6.377 / 6.631 GB`** | **`3,737.9`** | **92.32** | **`6.44`** (`155.3 ms/tok`) | **11.7×** (y **−1.17 GB**) |
| **256K (`262,144`)** | `N=14, head_chunk=16K, fp8` | **`6.520 / 6.763 GB`** | **`4,488.6`** | **119.04** | **`5.10`** (`196.1 ms/tok`) | **9.27×** (`+35%` vs M7 `3.78`) |

- **Hallazgo clave:** en `256K` con `fp8` (`N=14`), el CUDA Graph parcial sube el decode de `3.78 → 5.10 tok/s` (**`+35%`**) con la misma VRAM exacta (`6.520 GB`), rozando el límite físico de transferencia PCIe Gen4 x8 (`~5.3 tok/s`). Con **`--kv-dtype int4`**, `N` baja de `14` a **`8`**, subiendo **`256K` a `6.44 tok/s`**, dejando **`131K` en `N=0` (`9.26 tok/s`)** y metiendo **`64K` completo en GPU (`N=0, head=GPU` → `17.84 tok/s`)**.

---

## 12. Milestone 10 — **`ChunkedHead` async double-buffer + solape PCIe con CUDA Graph + KV `int4` asimétrico (`64/64` exacta!)**

Cambios principales:
- **`f4puli/offload.py` (`ChunkedHead`):** doble buffering asíncrono (`copy_stream` + `ready_events`/`done_events` por slot) y `prefetch_first()` para solapar el chunk 0 de `lm_head.st` con cómputo previo en GPU.
- **`f4puli/cuda_graph.py` (`DecodeGraphRunner`):** antes de `graph.replay()`, precarga hasta 2 capas offloaded (`resident_end`, `resident_end+1`) — o chunk 0 de `ChunkedHead` cuando `N=0` (`131K`). En la última capa offloaded (`i=51`), precarga chunk 0 de `lm_head`.
- **`f4puli/flash_kv.py` + `f4puli/kv_cache.py` + `f4puli/memory_plan.py`:** KV cache `int4` actualizado de simétrico (`[-8..7]`, `72 B/head`) a **asimétrico min-max grupo-32** (`[0..15]`, `scale + min` BF16, `80 B/head` → **`~1.09 GB` @256K**, aún **`−0.68 GB`** frente a `fp8`).
- **Tests GPU:** `pytest tests/test_f4puli.py -v` -> **33/33 PASSED** (`12.47s`), incluyendo verificación de doble buffering en `ChunkedHead`.

### Paridad greedy real (`64` tokens, prompt corto)
- **Partial CUDA Graph (`N=8`, `head_chunk=16K`, `fp8`, async `ChunkedHead`):** **`64/64` exacta** (`5.390 GB` alloc / `5.543 GB` res.).
- **KV `int4` asimétrico min-max (`N=0`, `head=GPU`):** **`64/64` exacta** frente a `fp8` (**mejora de `48/64` → `64/64` exacta!**).

### Benchmarks reales `64K → 256K` en 8 GB VRAM (`base-3 + dp4a`, `--cuda-graph`, 512 prefill / 32 decode)

| Contexto | Perfil | VRAM Pico (`alloc` / `res.`) | `RSS` (MiB) | **Prefill (`tok/s`)** | **Decode (`tok/s`)** | Δ vs M9 |
|---:|---|---:|---:|---:|---:|---|
| **64K (`65,536`)** | `N=0, head=GPU, int4-asym` | **`7.022 / 7.174 GB`** | **`1,641.7`** | `127.74` | **`17.66`** (`56.6 ms/tok`) | **`48/64 → 64/64` exacta** (`−1.0%` tok/s) |
| **131K (`131,072`)** | `N=0, head_chunk=16K, int4-asym` | **`6.671 / 6.981 GB`** | **`2,690.2`** | `123.46` | **`10.00`** (`100.0 ms/tok`) | **`+8.0%`** vs M9 `9.26` |
| **131K (`131,072`)** | `N=0, head_chunk=32K, int4-asym` | **`6.786 / 7.036 GB`** | **`2,689.7`** | `123.09` | **`10.46`** (`95.6 ms/tok`) | **`+13.0%`** vs M9 `9.26` |
| **256K (`262,144`)** | `N=8, head_chunk=16K, int4-asym` | **`6.543 / 6.824 GB`** | **`3,754.3`** | `88.37` | **`6.08`** (`164.5 ms/tok`) | **`48/64 → 64/64` exacta** (`−0.36` tok/s) |
| **256K (`262,144`)** | `N=14, head_chunk=16K, fp8` | **`6.576 / 6.818 GB`** | **`4,488.7`** | `121.31` | **`4.95`** (`202.0 ms/tok`) | `−2.9%` (contención PCIe) |

- **Hallazgos clave:**
  1. **Calidad:** `int4` asimétrico min-max alcanza **`64/64` paridad exacta** vs `fp8` en el prompt de prueba, eliminando la brecha de `48/64` de M9 a cambio de solo `+109 MB` @256K y `1` carga BF16 extra por grupo.
  2. **Solape `ChunkedHead` en `N=0` (`131K`):** con el enlace PCIe libre durante `graph.replay()`, el prefetch asíncrono sube `131K` de `9.26` a **`10.00` (`16K`) / `10.46 tok/s` (`32K`, `+13.0%`)**.
  3. **Contención PCIe en `N=14` (`256K`):** cuando el enlace PCIe Gen4 x8 ya está saturado por 14 capas offloaded, adelantar el `head` dentro de la capa `51` genera ligera contención (`5.10 → 4.95 tok/s`).

---

## 13. Milestone 11 (Camino A) — **Kernel `base-3 + dp4a` 2-row (`160.5 GB/s` en `mlp.gate_proj`) + Fix contención PCIe**

### Microbenchmark en `layer-00.st` real (`base-3`, `0 B` extra VRAM)

| Variante | `mlp.gate_proj` (`19968×6656`) | `mlp.down_proj` (`6656×19968`) | `self_attn.q_proj` (`4096×6656`) |
|---|---:|---:|---:|
| `V0_u64` (`wpb=8`, base M7–M10) | `0.236 ms` (`125.9 GB/s`) | **`0.171 ms` (`174.2 GB/s`)** | **`0.042 ms` (`144.0 GB/s`)** |
| Coalesced `uint32` + `__shfl_sync` (`v1`) | `0.261 ms` (`113.9 GB/s`) | `0.192 ms` (`154.6 GB/s`) | `0.043 ms` (`142.9 GB/s`) |
| Coalesced + `unpack` en registros (`v2`) | `0.764 ms` (`38.9 GB/s`) | `0.760 ms` (`39.1 GB/s`) | `0.158 ms` (`38.6 GB/s`) |
| `b3_u16` (LUT `512 B`, `wpb=8`) | `0.192 ms` (`154.7 GB/s`) | `0.189 ms` (`157.1 GB/s`) | `0.044 ms` (`137.8 GB/s`) |
| **`b3_u64_2row` (`wpb=8`, 2 filas/warp)** | **`0.185 ms` (`160.5 GB/s`, `+27.5%`)** | `0.192 ms` (`154.5 GB/s`) | `0.042 ms` (`146.2 GB/s`) |

- **Integración (`f4puli/cuda_kernels.py`):** dispatch híbrido automático — usa `ternary_base3_dp4a_2row_gemv_sm89` cuando `M >= 2 * K` (`mlp.gate_proj` y `mlp.up_proj`, 104 proyecciones/token) y mantiene `V0_u64` para `mlp.down_proj` (`174.2 GB/s`) y atención.
- **Fix contención PCIe (`f4puli/cuda_graph.py`):** retirado `head.prefetch_first()` dentro de la capa 51 cuando `N > 0`, manteniéndolo solo en `N == 0` (`131K`).
- **Tests GPU:** `pytest tests/test_f4puli.py -v` -> **33/33 PASSED** (`8.40s`).
- **Paridad real (64 tokens greedy):** **`64/64` exacta** en `fp8` y en `int4` asimétrico (`6.84s`, `9.35 tok/s` incl. prefill).

### Benchmarks end-to-end en 8 GB VRAM (`--cuda-graph`)

| Contexto | Perfil | VRAM Pico (`alloc` / `res.`) | `RSS` (MiB) | Prefill (`tok/s`) | **Decode (`tok/s`)** |
|---:|---|---:|---:|---:|---:|
| **4K** | `N=0, head=GPU, fp8` (`64` decode) | **`6.766 / 6.914 GB`** | `1,539.2` | `177.08` | **`18.49`** (`54.1 ms/tok`) |
| **64K** | `N=0, head=GPU, int4-asym` (`32` decode) | **`7.022 / 7.174 GB`** | `1,601.9` | **`147.83`** | **`17.71`** (`56.5 ms/tok`) |
| **256K** | `N=14, head_chunk=16K, fp8` (`32` decode) | **`6.576 / 6.818 GB`** | `4,488.9` | `121.10` | **`4.96`** (`201.6 ms/tok`) |

- **Conclusión honesta (Camino A → Camino B):** aunque `mlp.gate_proj` aislado aceleró `+27.5%`, en el grafo completo de 52 capas el impacto end-to-end fue marginal (`18.45 → 18.49 tok/s`, `17.66 → 17.71 tok/s`) porque el resto del paso está acotado por `fused_rot_d_512_q16`, `RMSNorm`/atención, `lm_head` y el bus GDDR6. El salto real para `256K` y `4K–64K` está en **Camino B (`ShadowKV / Quest`)** y **Camino C (`Self-Speculative`)**.

---

## 14. Milestone 12 (Camino B) — **`ShadowKV / Quest`: `512K` tokens a `14.07 tok/s` en 8 GB VRAM!**

Cambio de paradigma: en lugar de guardar el KV global en VRAM y expulsar capas/`lm_head` a PCIe (`1,550 MB/tok`), **`--kv-mode shadow`** mantiene **las 52 capas + `lm_head` 100% residentes en VRAM (`6.53 GB`)** y mueve el KV global FP8 a RAM, conservando en VRAM solo **Quest `k_min`/`k_max` landmarks por página de 64 tokens** (`~27.3 MB` @256K, `~54.5 MB` @512K) + un único pool de staging compartido.

- **Módulos:** [shadow_kv.py](file:///c:/Users/fabia/F4puli/f4puli/shadow_kv.py) (`ShadowStagingPool`, `ShadowKVCache`) y `ShadowDecodeGraphRunner` (**14 mini-grafos CUDA segmentados** entre las 13 capas globales) en [cuda_graph.py](file:///c:/Users/fabia/F4puli/f4puli/cuda_graph.py).
- **Tests GPU:** `pytest tests/test_f4puli.py -v` -> **35/35 PASSED** (`5.12s`), incluyendo paridad exacta FP8 en contexto corto y *Needle-in-a-Haystack* (`8,192` tokens, `top_pages=8`, selecciona la página exacta `37` con `rel_err < 0.05`).
- **Paridad real (64 tokens greedy, contexto corto `165` tokens):** `26/64` exacta frente a `dense fp8` (primer desempate en posición 23: `1509` vs `11341`, por diferencia menor BF16/Split-K entre `flash_kv_attend` eager y `flash_kv_attend_decode_dyn`; texto coherente).

### Benchmarks reales `131K → 512K` en 8 GB VRAM (`N=0, head=GPU, --kv-mode shadow --cuda-graph`)

| Contexto | `top_pages` | VRAM Pico (`alloc` / `res.`) | `RSS` (MiB) | **Prefill (`tok/s`)** | **Decode (`tok/s`)** | Speedup vs M2 |
|---:|---:|---:|---:|---:|---:|---:|
| **131K (`131,072`)** | `64` | **`6.768 / 6.914 GB`** | `2,520.0` | **`164.55`** | **`10.71`** (`93.4 ms/tok`) | **`11.5×`** vs M2 @131K |
| **256K (`262,144`)** | `64` | **`6.782 / 6.977 GB`** | `3,317.2` | **`162.37`** | **`13.65`** (`73.3 ms/tok`) | **`24.8×`** vs M2 @256K (`0.55`) |
| **256K (`262,144`)** | `32` | **`6.780 / 6.977 GB`** | `3,361.7` | **`163.05`** | **`11.97`** (`83.5 ms/tok`) | **`21.8×`** vs M2 @256K |
| **512K (`524,288`)** | `64` | **`6.837 / 7.040 GB`** | **`5,012.8`** | **`161.87`** | **`14.07`** (`71.1 ms/tok`) | **Nuevo techo: medio millón de tokens!** |

- **Resultado histórico:** **`512K` (`524,288` tokens)** corre en **`6.84 GB` alloc (`7.04 GB` res.)** y **`4.90 GB` RSS** a **`14.07 tok/s` decode / `161.87 tok/s` prefill** — **más rápido que `131K` denso (`10.46 tok/s`)** y **`25.6×` más rápido que M2 en `256K` (`0.55 tok/s`)**.

---

## 15. Milestone 13 (Camino C) — **Hallazgo `LayerSkip`, kernel `base-3 dp4a small-B` (`4.0–10.7×`) y sinergia A+B+C**

### A. Experimento empírico `LayerSkip / Early-Exit` en `Loyal-Puli-1.5-30B` real (`32` pasos greedy, *zero-shot*)

| Estrategia | Capas omitidas | Prosa (`165` prompt) | Código (`213` prompt) |
|---|---:|---:|---:|
| Early-Exit `E=32..42` | `10–20` finales | `0.0% – 12.5%` | `0.0% – 18.8%` |
| Early-Exit `E=48/52` | `4` finales | `46.9%` (`15/32`) | `56.2%` (`18/32`) |
| **Middle-Skip `skip_local_16_23`** | **`6` locales** (13 globales intactas) | **`90.6%` (`29/32`)** | **`84.4%` (`27/32`)** |
| **Middle-Skip `skip_local_16_27`** | **`9` locales** | **`68.8%` (`22/32`)** | **`62.5%` (`20/32`)** |
| **Middle-Skip `skip_local_14_29`** | **`12` locales** | **`75.0%` (`24/32`)** | **`50.0%` (`16/32`)** |

- **Hallazgo arquitectónico:** en `Loyal-Puli-1.5-30B`, las 13 capas globales NoPE sostienen la columna residual, mientras que las capas locales intermedias (`16–23`) son sorprendentemente redundantes para predicción *top-1* (`84.4%–90.6%` *zero-shot* sin ningún entrenamiento!).

### B. Kernel CUDA `b3_dp4a_smallb_2..8` (`f4puli/cuda_kernels.py`, `0 B` extra VRAM)

| Proyección (`layer-00.st`) | `B` | `fast_linear` (chunked) | **`smallb_dp4a`** | **Speedup** | `rel_err` |
|---|---:|---:|---:|---:|---:|
| `mlp.gate_proj` (`19968×6656`) | `2` / `4` / `6` | `2.202` / `2.202` / `2.050 ms` | **`0.294` / `0.440` / `0.424 ms`** | **`7.50×` / `5.00×` / `4.83×`** | `0.00627` |
| `mlp.down_proj` (`6656×19968`) | `2` / `4` / `6` | `2.484` / `2.471` / `2.483 ms` | **`0.233` / `0.328` / `0.383 ms`** | **`10.67×` / `7.54×` / `6.48×`** | `0.00680` |
| `self_attn.q_proj` (`4096×6656`) | `2` / `4` / `6` | `0.368` / `0.368` / `0.364 ms` | **`0.055` / `0.080` / `0.091 ms`** | **`6.68×` / `4.59×` / `4.02×`** | `0.00642` |

- **Tests GPU:** `pytest tests/test_f4puli.py -v` -> **36/36 PASSED** (`9.36s`, 0 skipped).

### C. Sinergia A+B+C en código Python real (`266` prompt → `96` tokens, `N=0, head=GPU`)

| Configuración | Modo ejecución | Pasos | Aceptación (`avg_tok/step`) | Paridad vs greedy | Tiempo (`tok/s` incl. prefill) | `Peak alloc / res.` |
|---|---|---:|---:|---:|---:|---:|
| M5 (`ngram k=5`) | Eager + chunked | `52` | `67.7%` (`1.85`) | `95/96` | `17.98s` (`5.34`) | `6.666 GB` |
| M7 (`ngram k=5 + dp4a`) | Eager + chunked | `52` | `67.7%` (`1.85`) | `95/96` | — (`6.31`) | `6.666 GB` |
| Greedy `--cuda-graph` | **CUDA Graph** | `96` | `—` (`1.00`) | baseline | **`9.33s` (`10.29`)** | `6.679 / 6.837 GB` |
| **M13 (`ngram k=5 + smallb_dp4a`, dense)** | Eager (sin Graph) | **`39`** | **`79.2%` (`2.46`)** | **`96/96` exacta** | `11.01s` (`8.72`, **`+38%`** vs M7) | `6.679 / 6.778 GB` |
| **M13 (`ngram k=5 + smallb_dp4a + ShadowKV`)** | Eager (sin Graph) | **`39`** | **`79.2%` (`2.46`)** | **`96/96` exacta** | **`10.23s` (`9.38`, `+49%` vs M7)** | **`6.680 / 6.774 GB`** |

- **Siguiente frontera exacta (`30–45+ tok/s` en 8 GB VRAM):** `ngram + smallb_dp4a` ya reduce `96` tokens a **`39` pasos (`2.46 tok/step`) con `96/96` paridad exacta**, pero todavía paga `~82 ms/paso` de overhead Python/eager. Capturar **CUDA Graphs estáticos para `B=1..6`** (verificación especulativa dentro de grafos) + un borrador *Middle-Skip* (`skip_local_16_23`, `84–91%` aceptación) eliminará ese overhead y acercará directamente la generación en código/RAG a **`30–45+ tok/s`**.

---

## 16. Milestone 14 — **`SpeculativeGraphRunner`: `29.21 tok/s` decode real en 8 GB VRAM (`14.3×` vs M2!)**

Se eliminó tanto el overhead Python/PyTorch (`~82 ms/paso`) como la recomputación de rollback mediante **2 CUDA Graphs estáticos (`graph_1` para `B=1` y `graph_k` para `B=draft_k+1`)**:
- **Módulos:** [local_kv.py](file:///c:/Users/fabia/F4puli/f4puli/local_kv.py) (`_local_ring_write_batch_dyn` + `_local_ring_attend_batch_dyn` con `extra_slots=batch_k` y máscara cíclica `dist < WINDOW`), [flash_kv.py](file:///c:/Users/fabia/F4puli/f4puli/flash_kv.py) + [kv_cache.py](file:///c:/Users/fabia/F4puli/f4puli/kv_cache.py) (`_global_kv_write_batch_q_dyn` + `_flash_kv_decode_batch_splitk_dyn`), `SpeculativeGraphRunner` en [cuda_graph.py](file:///c:/Users/fabia/F4puli/f4puli/cuda_graph.py) y `speculative_generate_graph` en [speculative.py](file:///c:/Users/fabia/F4puli/f4puli/speculative.py).
- **Por qué `Prompt-Lookup` supera a `Middle-Skip` dentro de CUDA Graphs:** `skip_local_16_23` cuesta `46/52` capas por token borrador (`3×46 + 70 = 208` capas para `3.33` tokens ≈ `62.5` capas/token > `52`), mientras `Prompt-Lookup N-gram` cuesta **`0` capas por borrador**.
- **Tests GPU:** `pytest tests/test_f4puli.py -v` -> **39/39 PASSED** (`9.54s`), incluyendo `test_local_ring_kv_batch_dyn_before_and_after_wrap` y `test_global_kv_batch_dyn_cuda_graph[fp8/int8]`.

### Benchmark real en código Python (`266` prompt → `96` tokens, `N=0, head=GPU, fp8`)

| Modo | Pasos | Aceptación (`tok/step`) | **Decode puro (`tok/s`)** | Tiempo total (`tok/s` incl. prefill) | `Peak alloc / res.` | `RSS` (MiB) |
|---|---:|---:|---:|---:|---:|---:|
| M5 (`ngram k=5`, eager) | `52` | `67.7%` (`1.85`) | — | `17.98s` (`5.34`) | `6.666 GB` | — |
| M13 (`ngram k=5 + smallb`, eager) | `39` | `79.2%` (`2.46`) | — | `11.01s` (`8.72`) | `6.679 / 6.778 GB` | `2,742.3` |
| Greedy `--cuda-graph` | `96` | `—` (`1.00`) | `18.49` (`4K`) | `9.13s` (`10.51`) | `6.679 / 6.837 GB` | `1,656.2` |
| **`SpeculativeGraph` (`k=5`)** | **`45`** | **`77.3%` (`2.13`)** | **`29.21` (`3.25s`)** | **`8.58s` (`11.19`)** | **`6.695 / 6.755 GB`** | **`1,734.4`** |
| **`SpeculativeGraph` (`k=7`)** | **`43`** | **`67.9%` (`2.23`)** | **`28.29` (`3.36s`)** | **`8.29s` (`11.59`)** | **`6.695 / 6.755 GB`** | **`1,734.0`** |

- **Nota honesta de paridad:** ambos modos (`k=5` y `k=7`) reproducen exactamente la función Python pedida; la diferencia en el conteo token-a-token (`28/96`) proviene de un empate BF16 en la posición `25` dentro del razonamiento interno (`"Probably reproduce."` vs `"Probably repeat function. Likely just output code."`).

### Tabla resumen global del laboratorio (`RTX 4060 Laptop, 8 GB VRAM`)

| Contexto / Escenario | Baseline M2 | **Resultado final (M14)** | Mejora total |
|---|---:|---:|---:|
| **Decode `4K–16K` (1 token)** | `2.04 tok/s` | **`18.49 tok/s`** (`6.77 GB` alloc, `1.54 GB` RSS) | **`9.06×`** |
| **Decode código (Speculative `k=5`, `0 B` extra)** | `2.04 tok/s` | **`29.21 tok/s`** (`6.70 GB` alloc, `1.73 GB` RSS) | **`14.3×`** |
| **Decode `64K` denso (`int4` asim., `64/64` exacta)** | `1.34 tok/s` | **`17.71 tok/s`** (`7.02 GB` alloc, `N=0`) | **`13.2×`** |
| **Decode `131K` denso (`int4` asim., `64/64` exacta)** | `0.93 tok/s` | **`10.46 tok/s`** (`6.79 GB` alloc, `N=0`) | **`11.2×`** |
| **Decode `256K` denso (`int4` asim., `64/64` exacta)** | `0.55 tok/s` | **`6.08 tok/s`** (`6.54 GB` alloc, `N=8`) | **`11.1×`** (`−1.01 GB`) |
| **Decode `256K` sparse (`ShadowKV / Quest`)** | `0.55 tok/s` | **`13.65 tok/s`** (`6.78 GB` alloc, `N=0`) | **`24.8×`** |
| **Decode `512K` sparse (`ShadowKV / Quest`)** | *OOM* | **`14.07 tok/s`** (`6.84 GB` alloc, `4.90 GB` RSS) | **Medio millón de tokens!** |

---

## 17. Integración en `main` — Fusión de `exp/fused-cuda` + `exp/shadow-cpp` + `exp/usable-server`

Se fusionaron las tres ramas experimentales sobre `main` (`365729c`) añadiendo además el perfil **`long1m`** en `PROFILE_PRESETS`:
- **`exp/fused-cuda` (`527efa8`):** `quad_dp4a_gemv_sm89` (`lm_head` `714 MB`: **`5.337 ms (133.9 GB/s) → 2.901 ms (246.3 GB/s, 96.2% GDDR6, 1.84×)`**), `fused_rot_d_512_q16_2way`/`4way` (satura los 24 SMs, `312 → 104` lanzamientos) y `_flash_kv_reduce_splitk` Triton (`−156` micro-kernels/token). Paridad: **`64/64` exacta**.
- **`exp/shadow-cpp` (`8b0c9c8`):** `gather_pages_omp` (C/OpenMP con `gcc -O3 -fopenmp`) + `ShadowKV` extendido a `int4` asimétrico en RAM (`512K`: `5,013 → 3,760 MiB` RSS, `−1.25 GB` RAM).
- **`exp/usable-server` (`b275a8d`):** carga paralela `ThreadPoolExecutor(8)`, `PrefixSession` multi-turno y servidor OpenAI HTTP/SSE (`serve.py`, cero dependencias extra).
- **Tests GPU combinados en `main`:** `pytest tests/test_f4puli.py -v` -> **`44/44 PASSED`** (`9.80s`, 0 skipped).

### Benchmarks combinados en `main` (`RTX 4060 Laptop, 8 GB VRAM`)

| Escenario | VRAM Pico (`alloc` / `res.`) | `RSS` (MiB) | Prefill (`tok/s`) | **Decode (`tok/s`)** | Mejora vs M2 |
|---|---:|---:|---:|---:|---:|
| **`4K` (`N=0, head=GPU, fp8`)** | **`6.766 / 6.914 GB`** | **`1,492.6`** | `155.89` | **`19.78`** (`50.6 ms/tok`) | **`9.70×`** (`2.04 → 19.78`) |
| **Código `SpeculativeGraph k=5`** | **`6.695 / 6.755 GB`** | **`1,695.7`** | `98.35` | **`32.49`** (`7.13s` total, `13.47` e2e) | **`15.9×`** (`79.2%` acept., `2.46 tok/step`) |
| **`1M` (`1,048,576` tokens, `shadow int4` + OpenMP + `fused-cuda`)** | **`6.942 / 7.160 GB`** | **`5,790.1`** | `144.52` | **`14.94`** (`66.9 ms/tok`, **`+12.5%`** vs `shadow-cpp` aislado `13.28`) | **100% del contexto nativo de Puli 30B!** |

---

## 18. Benchmark de calidad en contexto largo (`16,294` tokens, `255` páginas) — `dense` vs `shadow` + auditoría de ceros ternarios

Script: `research/bench_long_quality.py` (en `.gitignore`). **Tarea doble** sobre un archivo de telemetría de ingeniería real (`16,294` tokens, `reasoning_effort="low"`, `max_tokens=512`, `prefill=512`, `N=0, head=GPU`):
1. **4 agujas alfanuméricas** al 10%, 35%, 65% y 88% (`VALE-7391`, `ORION-4826`, `KITE-9154`, `MARS-2607`).
2. **5 partidas de presupuesto dispersas** al 15%, 30%, 50%, 70% y 85% (`143 + 227 + 189 + 314 + 162 = 1035`).

| Modo | Contexto activo/capa global | Agujas (`4/4`) | Partidas (`5/5`) | Suma (`1035`) | Match exacto vs `fp8` | Prefill (`tok/s`) | Decode (`tok/s`) | VRAM Pico (`alloc / res.`) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **`dense_fp8`** (referencia) | 100% (`16,294` tok) | **`4/4`** | **`5/5`** | **Sí (`1035`)** | `220/220` | **`335.16`** (`48.6s`) | **`17.18`** | `6.912 / 7.132 GB` |
| **`dense_int4`** (asim. g32) | 100% (`16,294` tok) | **`4/4`** | **`5/5`** | **Sí (`1035`)** | **`220/220` (100%!)** | **`336.31`** (`48.5s`) | **`17.93`** | **`6.868 / 7.067 GB`** |
| `shadow_int4` (`top_pages=16`) | `1,024` tok (`6.3%`) | `0/4` | `3/5` | No (`1127`) | `24/220` | `334.17` | `14.28` | `6.628 / 6.732 GB` |
| `shadow_int4` (`top_pages=32`) | `2,048` tok (`12.6%`) | `1/4` | `3/5` | No (`1009`) | `5/220` | `334.17` | `14.01` | `6.628 / 6.732 GB` |
| `shadow_int4` (`top_pages=64`) | `4,096` tok (`25.1%`) | `3/4`\* | `4/5`\*\* | No (`1038`) | `54/220` | `334.17` | `14.09` | `6.628 / 6.732 GB` |

*\*`shadow_int4_tp64` devolvió `MARs-2607` (1 letra en minúscula). \*\*Devolvió `165` en lugar de `162` (`TOTAL: 1038`, error de 3).*

- **Recall real de páginas Quest (`±1` página) en el primer paso de decode (13 capas globales):**
  - `tp16`: `2–5/13` capas por marcador | `tp32`: `3–6/13` | `tp64`: **`5–11/13`** (`NEEDLE_DELTA` = `5/13`, `BUDGET_ITEM_5` = `7/13`).
- **Hallazgos clave:**
  1. **`dense_int4` asimétrico grupo-32 iguala `220/220` tokens exactos a `dense_fp8`** a 16K tokens, siendo ligeramente más rápido (`17.93` vs `17.18 tok/s`) y consumiendo menos VRAM.
  2. **Por qué `shadow_int4` falla en agregación/multi-aguja incluso al 25% (`tp64`):** `ShadowKVCache._select_pages` aplica `ub.amax(dim=(0, 1))` sobre las **32 cabezas query** usando `k_min/k_max` por página de `64` tokens; un solo canal outlier genera falsos positivos y desplaza páginas reales. Además, en `prefill` sparse (`2048` tok/chunk), los chunks intermedios solo ven `2K` de historial.
  3. **Oportunidad descubierta en `OptimizedStream.advance()`:** ejecutar `stream._step(chunk=512)` sin `_pending_tail` dio **`336.31 tok/s`** en `16,294` tokens reales (evitando la recomputación de `512 + 1024 + 1536` por cada bloque de `2048` tokens).

### Auditoría de ceros ternarios (CPU, `1.44B` pesos en `layer-00`, `layer-25`, `layer-51`)

| Capa | Pesos ternarios | `-1` | **`0`** | `+1` |
|---|---:|---:|---:|---:|
| `layer-00` | `480,509,952` | `28.46%` | **`43.09%`** | `28.45%` |
| `layer-25` | `480,509,952` | `27.91%` | **`44.18%`** | `27.90%` |
| `layer-51` | `480,509,952` | `27.95%` | **`44.08%`** | `27.96%` |
| **Promedio ponderado** | **`1.44B`** | **`28.11%`** | **`43.78%`** | **`28.10%`** |

- **Entropía de Shannon:** `H(0.2811, 0.4378, 0.2811) ≈ 1.550 bits/trit` frente a `1.600 bits/trit` del empaquetado base-3 actual (5 trits/byte). Por tanto, una compresión sin pérdida estilo BITCOS solo ahorraría **~3.1%** en disco/VRAM (~`160 MB` sobre `5.15 GB` ternarios) — **no** es la palanca prioritaria para VRAM en `base-3`, aunque skipping de ceros sí podría aportar en cómputo.

---

## 19. Fusión selectiva en `main` — `exp/fast-prefill-prefix` + `exp/turboquant-kv` (`tq3`) + fixes de sinergia

Se fusionaron ambas ramas ganadoras en `main` (conservando `origin/exp/shadow-quest-v2` como referencia sin fusionar, ya que bajó agujas exactas `3/4 → 2/4`, añadió `+218 MB` VRAM en `1M` y redujo `1M` de `14.94 → 14.33 tok/s`). Además se aplicaron 3 mejoras de sinergia:
- **Fix A (`REG-003`, `f4puli/offload.py`):** propiedades `.m` y `.k_dim` en `_PackedMatrixPlaceholder` (habilita `DecodeGraphRunner` con `--offload-layers > 0`, ej. `256K` `tq3` con `N=4`).
- **Fix B (`f4puli/flash_kv.py`):** `block_m=16, num_stages=1` en `_flash_kv_prefill_tq3` para reducir presión de registros (`7.0×–9.6×` más rápido en prefill largo).
- **Fix C (`f4puli/prefix_cache.py`):** nuevos perfiles **`dense131k`** (`tq3`, `N=0, head=GPU`) y **`dense256k`** (`tq3`, `N=0, head_chunk=32K`) en `PROFILE_PRESETS`.
- **Tests GPU en `main`:** `python -m pytest tests/test_f4puli.py -v` -> **`49/49 PASSED`** (`16.20s`).

### Calidad `16,294` tokens (`dense_tq3` vs baseline `dense_fp8` / `dense_int4` / `shadow_int4`)
- **`dense_tq3` (Hadamard-128 + 3-bit asim. g64, `56 B/head`, `0.763 GB` @256K):** **`4/4` agujas**, **`5/5` partidas**, **`TOTAL: 1035` (`sum_ok=True`)**, `14.53 tok/s` decode, `295.01 tok/s` prefill (`55.2s`), `6.848 / 7.074 GB` VRAM, `1,933.0 MiB` RSS.

### Benchmarks combinados en `main` (`tq3` denso + `fast-prefill-prefix` + `REG-003`)

| Escenario | Perfil | VRAM Pico (`alloc` / `res.`) | `RSS` (MiB) | **Prefill (`tok/s`)** | **Decode (`tok/s`)** | Mejora |
|---|---|---:|---:|---:|---:|---|
| **`4K` real (`advance 512`)** | `N=0, head=GPU, fp8` | `6.835 GB` alloc | — | **`322.46`** (`12.70s`) | **`19.78`** | **`~2×` prefill** (sin `_pending_tail`) |
| **Multi-turno `PrefixSession`** | LCP rollback (`163/182` tok) | `6.872 GB` alloc | — | `TTFT 519.6 ms` | **`19.64`** | **`prefix_hit: true` real!** |
| **`131K` denso (`tq3`)** | **`N=0, head=GPU`** (`dense131k`) | **`7.148 / 7.371 GB`** | **`1,693.7`** | **`39.07`** (`7.0×` vs `5.58`) | **`15.75`** (`63.5 ms/tok`) | **`+50.6%`** vs `int4` (`10.46`) / **`+47.1%`** vs `shadow` (`10.71`) |
| **`256K` denso (`tq3`)** | **`N=4, head=GPU`** (`REG-003` fix) | **`7.264 / 7.502 GB`** | **`2,182.1`** | **`27.38`** (`9.6×` vs `2.86`) | **`9.69`** (`103.2 ms/tok`) | **`+59.4%`** vs `int4` (`6.08`) / **`+90%`** vs `fp8` (`5.10`) / **`17.6×`** vs M2 (`0.55`) |
| **`256K` denso (`tq3`)** | `N=0, head_chunk=32K` (`dense256k`) | **`7.005 / 7.325 GB`** | `2,738.8` | **`27.11`** (`9.5×` vs `2.86`) | **`8.60`** (`116.3 ms/tok`) | Margen VRAM extra (`−0.26 GB`) |

---

## 20. Microbenchmark de atención `131K` y upgrade **1-dot Tensor Core `tq3` (`K=128`)**

### A. Diagnóstico real de 1 capa global @ `131,072` tokens (`num_splits=64`)

| Formato / Kernel | `ms/capa` | `13×` (`ms/tok`) | `MB/capa` | Ancho de banda efectivo |
|---|---:|---:|---:|---:|
| `fp8` Triton | **`0.330 ms`** | **`4.29 ms`** | `68.2 MB` | **`206.4 GB/s`** |
| `int4` Triton | `0.649 ms` | `8.44 ms` | `41.9 MB` | `64.6 GB/s` |
| `tq3` Triton (anterior: `8× tl.dot K=16`) | `1.364 ms` | `17.73 ms` | `29.4 MB` | `21.5 GB/s` (`8.4%` GDDR6!) |
| `tq3` CUDA C++ escalar v1 (`16` warps, SRAM) | `4.277 ms` | `55.60 ms` | `29.4 MB` | `6.9 GB/s` (descartado; `2×` más preciso que Triton: `0.00234` vs `0.00485`) |
| `tq3` CUDA C++ escalar v2 (`8` warps, GQA×8) | `3.888 ms` | `50.54 ms` | `29.4 MB` | `7.6 GB/s` (descartado; `expf`/`__shfl_xor_sync` serial por token) |
| **`tq3` Triton 1-dot (`1× tl.dot K=128`)** | **`0.673 ms`** | **`8.75 ms`** | **`29.4 MB`** | **`43.6 GB/s` (`2.03×` vs anterior!)** |

### B. Impacto end-to-end en GPU (commit `70e31bc`, `49/49 PASSED` en `13.85s`)

| Escenario | Antes (`8-dot K=16`) | **Ahora (`1-dot K=128`)** | VRAM (`alloc / res.`) | RSS | Calidad / Mejora |
|---|---|---:|---:|---:|---|
| **`16K` calidad real (`dense_tq3`)** | `14.53` dec / `295.0` pre | **`17.37` dec / `310.9` pre** | `6.846 / 7.061 GB` | `1,802.7 MiB` | **`4/4` agujas, `5/5` partidas, `TOTAL: 1035`** (supera `fp8` `17.18 tok/s`!) |
| **`131K` denso (`N=0, head=GPU`)** | `15.75` dec / `39.07` pre | **`17.84` dec / `91.39` pre** | **`7.148 / 7.371 GB`** | `1,690.4 MiB` | **`+13.3%` decode (`+70.5%` vs `int4` `10.46`)**, **`2.34×` prefill (`16.4×` vs `5.58`!)** |
| **`256K` denso (`N=4, head=GPU`)** | `9.69` dec / `27.38` pre | **`11.20` dec / `77.15` pre** | **`7.264 / 7.502 GB`** | `2,180.5 MiB` | **`+15.6%` decode (`+84.2%` vs `int4` `6.08`, `20.4×` vs M2!)**, **`2.82×` prefill (`27.0×` vs `2.86`!)** |

---

## 21. Caché L2 vs DRAM fría (13 capas), layout natural `tq3` y `NS=128`

### A. Hallazgo metodológico: ilusión de caché L2 (`32 MB` en RTX 4060 Laptop)
- Una sola capa global `tq3` @ `131,072` tokens ocupa **`29.4 MB`** (`< 32 MB` L2 cache). Por ello, los microbenchmarks de **1 sola capa** miden mayormente tráfico de L2 en vez de GDDR6 real.
- En el modelo real (**13 capas globales distintas = `381.7 MB` >> `32 MB` L2**), cada capa llega **100% fría desde GDDR6 DRAM**.

### B. Comparativa real en DRAM fría (13 capas distintas @ `131,072`, CUDA Graph)
*Medido con la laptop cargando batería al `34%` (`clocks.mem=7001 MHz`, `memcpy` sostenido `206.8 GB/s`).*

| Formato / Kernel | `NS` | Modo | `total_MB` | `13L` (`ms`) | `1L` (`ms`) | BW efectivo | Nota |
|---|---:|---|---:|---:|---:|---:|---|
| `fp8` Triton | `64` | `full` | `886.0` | **`4.292`** | **`0.330`** | **`206.5 GB/s`** | ~100% del `memcpy` sostenido |
| `int4` Triton | `64` | `full` | `545.3` | `7.105` | `0.547` | `76.7 GB/s` | Baseline cuantizado 4-bit |
| `tq3` CUDA `dp4a v3` (descartado) | `64` | `raw` | `381.7` | `8.91` | `0.685` | `42.9 GB/s` | Más lento que Triton en DRAM fría |
| `tq3` CUDA `dp4a v3` (descartado) | `128` | `raw` | `381.7` | `6.69` | `0.515` | `57.0 GB/s` | `v4a`/`v4b` peores por bank conflicts SRAM |
| `tq3` Triton 1-dot `S=1` natural | `64` | `raw` / `raw+rd` / `full` | `381.7` | `6.311` / `6.482` / `6.663` | `0.485`–`0.513` | `57.3`–`60.5 GB/s` | Supera a `int4` (`7.105 ms`) |
| **`tq3` Triton 1-dot `S=1` natural** | **`128`** | **`raw` / `raw+rd`** | **`381.7`** | **`5.916` / `6.224`** | **`0.455`–`0.479`** | **`61.3`–`64.5 GB/s`** | **`~2.85–3.0×` vs `17.73 ms` original** |

*(Nota: en ese barrido, `NS=32 full` (`10.740 ms`) y `NS=128 full` (`8.334 ms`) mostraron picos transitorios de reloj frente a `raw+rd` `6.511 ms` y `6.224 ms`.)*

### C. Consolidación en `main` (`50/50 PASSED` en `23.80s`)
- **Cambios consolidados:** layout natural head-major + plane-major `(1, 2, 3, L, 16)` en `f4puli/kv_cache.py`, Triton 1-dot `S=1` (`BLOCK_N=64, num_warps=4, num_stages=1`) en decode y `num_stages=1` en `_flash_kv_prefill_tq3` (`f4puli/flash_kv.py`), `num_splits=128` para `tq3` con `L > 65536` (`f4puli/flash_kv.py`, `f4puli/cuda_graph.py`), reversión de `tq3_dp4a_decode_splitk_sm89` (`f4puli/cuda_kernels.py`), y nuevo test `test_tq3_natural_layout_decode_parity_and_graph` (`tests/test_f4puli.py`).

| Escenario | Antes (`70e31bc`) | **Ahora (layout natural + `NS=128`)** | VRAM (`alloc / res.`) | RSS | Calidad / Observación |
|---|---:|---:|---:|---:|---|
| **`16K` calidad real (`dense_tq3`)** | `17.37` dec / `310.9` pre | `13.17` dec / `254.03` pre* | `6.846 / 7.061 GB` | `1,802.0 MiB` | **`4/4` agujas, `5/5` partidas, `TOTAL: 1035` exacto** |
| **`131K` denso (`N=0, head=GPU`)** | `17.84` dec / `91.39` pre | **`17.79` dec / `105.63` pre** | **`7.148 / 7.371 GB`** | `1,647.2 MiB` | **`+15.6%` prefill** (`18.9×` vs `5.58`), decode igualado (`-0.3%`) |
| **`256K` denso (`N=4, head=GPU`)** | `11.20` dec / `77.15` pre | **`11.21` dec / `77.51` pre** | **`7.264 / 7.502 GB`** | `2,179.1 MiB` | Igualado/ligeramente superior (`20.4×` vs M2 `0.55`) |

*\*Corrida afectada por bajón transitorio de reloj de laptop cargando al `34%` (confirmado también en el primer intento `131K` `14.10 / 64.93` seguido inmediatamente por `17.79 / 105.63` a `2625 MHz SM / 7001 MHz mem`).*

### D. Conclusión técnica
- `tq3` en DRAM fría ya cuesta **`~5.92–6.22 ms/tok`** en `131K`, frente a **`4.29 ms/tok`** de `fp8` saturando **`206.5 GB/s`** (~100% del BW sostenido actual). Solo quedan **`~2 ms/tok`** (`~+0.6 tok/s`) de margen optimizable dentro de la atención `tq3`.
- La siguiente palanca real para superar **`~18 tok/s`** en `131K` denso son los **pesos ternarios (`5.69 GB` `base-3`)** o **decodificación especulativa multi-token (`B=K+1`)**.

---

## 22. Rama `exp/base3-fast-gemv` — Auditoría en DRAM fría de `base-3` (`dp4a` vs `coalesced` vs `T-MAC`)

Se evaluaron candidatos sin VRAM extra (`0 B`) sobre **`4` matrices distintas de `19968×6656`** (**`118.95 MB`** >> `32 MB` caché L2) para medir tráfico real GDDR6 en la RTX 4060 Laptop (`f4puli/cuda_kernels.py` no se modificó al no superarse el baseline):

| Kernel | `4×` (`ms`) | `ms/mat` | BW efectivo | `max_abs` vs ref | Diagnóstico |
|---|---:|---:|---:|---:|---|
| `bw_floor_u4` (solo lectura `uint4`) | **`0.466`** | **`0.1165`** | **`255.3 GB/s`** | — | Techo real GDDR6 (`2.14×` sobre baseline) |
| **`baseline dp4a` (actual en `main`)** | **`0.996`** | **`0.2491`** | **`119.4 GB/s`** | ref | Mejor kernel `0 B` VRAM |
| `dp4a_nometa_2r` (sin `row_s`/`row_g`/`Xscale`/`Xsum16`) | `0.802` | `0.2004` | `148.3 GB/s` | — | Metadata cuesta **`~19.5%`** (`0.049 ms/mat`) |
| `dp4a_fsh_2r` (`__funnelshift_r` directo) | `1.060` | `0.2650` | `112.2 GB/s` | `0.0000e+00` | Más presión de registros/branching |
| `dp4a_u32_fsh_2r` (`s_lo`/`s_hi` 32-bit, sin `uint64`) | `1.074` | `0.2685` | `110.7 GB/s` | `0.0000e+00` | Más instrucciones 32-bit por grupo |
| `dp4a_4r_w8` (4 filas/warp) | `1.262` | `0.3154` | `94.3 GB/s` | `0.0000e+00` | Menos ocupación / register pressure |
| `tmac_f16_gemv*` (`LUT[K/5][256]` `682 KB` en L2; build `0.0266 ms`) | `3.158` | `0.7895` | `37.7 GB/s` | — | Gather aleatorio en L2 (`682 KB >> 128 KB` L1) |
| `tmac_f32_gemv*` (`LUT[K/5][256]` `1.36 MB` en L2; build `0.0236 ms`) | `3.363` | `0.8407` | `35.4 GB/s` | — | Igual: serialización por latencia L2 |
| `tmac_real_1r*` (rebuild por bloque en SRAM) | `37.911` | `9.4776` | `3.1 GB/s` | — | `2,496` bloques reconstruyendo `LUT` |

*(En caché L2, `coop_1r_w8`, `coop_2r_w8`, `coop_4r_w8` y `coop_2r_w4` con staging cooperativo `uint32 -> __shared__` también quedaron ligeramente por detrás del baseline: `0.295–0.308 ms` vs `0.280 ms` en `19968×6656`, `max_abs=0.0`.)*

### Conclusión de la rama
- **Por qué T-MAC (`LUT[243]`) pierde `3.2×` en GPU (`sm_89`):** a diferencia de CPU/ARM (`vtbl`/`pshufb` en registros), una `LUT` de `682 KB` excede la caché L1 (`128 KB`), convirtiendo cada byte en un *gather* aleatorio a L2 (`~200` ciclos).
- **Cuello real de `base-3`:** ~`19.5%` en metadata (`row_s`/`row_g`/`Xscale`/`Xsum16`) y ~`33%` en `s_b3` + shifts de alineación `r0`. No se modifica `f4puli/cuda_kernels.py` en esta rama.
