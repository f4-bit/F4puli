# F4puli

Laboratorio de investigación open source para ejecutar **`LoyalAI/Loyal-Puli-1.5-30B`** (versión ternaria de Meta Muse Glimmer 1.5 30B, ~6.98 GB empaquetados) con contextos largos (objetivo: hasta **256K tokens**) en GPUs de consumo de **8 GB VRAM**.

## Hardware objetivo y restricciones reales

| Componente | Especificación | Observación verificada |
|---|---|---|
| GPU principal | NVIDIA GeForce RTX 4060 Laptop GPU (`sm_89`, Ada Lovelace) | `8188 MiB` totales, `6270 MiB` libres en reposo con apps abiertas en Windows (driver `616.92`). |
| Techo práctico de VRAM (Windows) | **~6.3–7.0 GB** | WDDM y el escritorio consumen ~0.5–1.5 GB; excederlo dispara *Shared Memory* por PCIe. |
| RAM del sistema | `23.69 GB` totales | `13.03 GB` libres al momento de la medición base; `pin_memory=True` debe acotarse para no presionar Windows. |
| Interconexión PCIe | PCIe Gen4 x8 (~10–12 GB/s efectivos) | Limita el *streaming* de capas/`head.st` en *decode* (batch=1). |
| Disco `C:` | `44.62 GB` libres | Suficiente para los ~6.98 GB empaquetados y entorno virtual; insuficiente para desempaquetar a BF16 (~55.7 GB). |
| GPU secundaria (descartada para Triton/BF16) | GTX 1060 Mobile (`sm_61`, Pascal, 6 GB VRAM, 24 GB RAM) | Sin soporte nativo para BF16, FP8, FlashAttention-2 ni Triton moderno. |

## Hoja de ruta

| Fase | Alcance | Estado |
|---|---|---|
| **Fase 0** | Auditoría del entorno local (Python, PyTorch, CUDA, Triton, `transformers`, WSL2). | Completada (`docs/audit.md`) |
| **Fase 1** | Descarga ligera de código/configs y auditoría de `chat.py`, `config.json`, `pack.json` y kernels Triton (`docs/audit.md`). | Completada (`docs/audit.md`) |
| **Fase 1B** | Control de memoria (`--max-context`, `--prefill`, `--memory-plan` dry-run con techo Windows). | Completada (`f4puli/memory_plan.py`) |
| **Fase 2** | Offloading selectivo (`embedding.st` en CPU, `--offload-layers N` con double buffering, `head.st` en streaming por chunks de vocabulario). | Completada (`f4puli/offload.py`) |
| **Fase 3** | Cuantización del KV cache en las **13 capas globales** (39 locales permanecen en BF16), con atención chunked + *online softmax* (INT8/FP8). | Completada (`f4puli/kv_cache.py`) |
| **Fase 4** | Pruebas de paridad numérica (token a token vs original) y benchmarks a 16K, 64K, 131K y 256K tokens. | Completada (`docs/benchmarks.md`) |

## Otros enfoques y factibilidad de custom kernels

1. **`llama.cpp` + formato `TQ1_G` (7.6 GB) + `llama.cpp-puli-tq1g.patch`**
   - Alternativa existente que preserva los pesos ternarios rotados con parches para CPU y Apple Metal.
   - Permite ejecutar el modelo en CPU/RAM (útil en la laptop con GTX 1060 + 24 GB RAM) y abre la puerta a portar un kernel CUDA `TQ1_G` aprovechando el *layer offloading* y el KV cache `q8_0`/`q4_0` nativo de `llama.cpp`.
2. **GGUF estándar (`Q4_K_M`..`Q8_0`, 16.9–29.6 GB)**
   - Descarta la compresión ternaria rotada para ser compatible con `llama.cpp` sin parches.
   - Demasiado grande para 8 GB VRAM + 10–13 GB RAM; solo viable parcialmente en máquinas con 24+ GB RAM en CPU lento.
3. **Custom kernels CUDA/Triton (alta factibilidad y alto impacto)**
   - **Fused Hadamard-512 + dequant ternario + GEMV** (CUDA/PTX o Triton, estilo BitBLAS/Marlin/LUT-GEMM) para reducir tráfico de memoria en *decode*.
   - **Kernel CUDA `TQ1_G` para `llama.cpp`**: podría incluso correr en Pascal `sm_61` (GTX 1060) usando FP32/INT32 sin depender de Triton ni BF16.
   - **Chunked Online-Softmax / FlashDecoding FP8-INT8** para las 13 capas globales: validar primero en PyTorch/Triton por bloques antes de invertir en un kernel monolítico.
   - **Streaming por chunks de vocabulario para `head.st`**: evita reservar un buffer completo de ~714 MB en VRAM al hacer offload.
4. **WSL2 vs Windows nativo**
   - WSL2 elimina la fricción de `triton-windows` y FlashAttention-2 en Windows nativo, controlando el límite de RAM mediante `.wslconfig`.

## Estructura pública del repositorio

- `README.md`: Contexto, restricciones medidas, hoja de ruta y análisis de alternativas.
- `docs/audit.md`: Auditoría verificada (`archivo:linea`) del runner y configuración de `LoyalAI/Loyal-Puli-1.5-30B`.
- `docs/benchmarks.md`: Resultados verificados de paridad, escalado 4K–1M y evolución **M2 → `main` integrado (`2.04 → 19.78 tok/s` @4K, `32.49 tok/s` código, `14.94 tok/s` @1M)**.
- `docs/optimization_techniques.md`: Análisis técnico y hoja de ruta lossless (CUDA Graphs, fusión, Self-Speculative, Prefix Caching, KIVI, ShadowKV/Quest/InfLLM, async head prefetch).
- `f4puli/`, `run.py` y `serve.py`: Runner CUDA optimizado + servidor OpenAI HTTP/SSE (`--memory-plan`, offloading asíncrono, `ChunkedHead`, `GlobalKVCache` FP8/INT8/INT4/BF16, `LocalRingKVCache`, `ShadowKVCache` + OpenMP gather, `PrefixSession`, `flash_kv.py`, `cuda_kernels.py` con `quad_dp4a` `246.3 GB/s`, `cuda_graph.py` completo/parcial/14-segmentos/speculative y `speculative.py`).
- `tests/test_f4puli.py`: Suite de pruebas unitarias/adversariales en GPU (`51/51 PASSED`).

## Uso rápido (WSL2 / Linux CUDA)

```bash
# Plan de memoria (dry-run, sin cargar pesos)
python run.py --memory-plan --max-context 262144 --offload-layers 16 --head-chunk-size 16384 --kv-dtype fp8

# Máxima velocidad en 8 GB VRAM (base-3 + dp4a + CUDA Graphs -> 18.45 tok/s decode, 6.77 GB alloc)
python run.py "Answer in one sentence. Why does ice float?" --strength low --max-tokens 128 --offload-layers 0 --no-offload-head --kv-dtype fp8 --no-recover

# Recomendado en 12–16 GB VRAM (2-bit + PTX dp4a, 256.6 GB/s efectivos, 64/64 paridad exacta)
python run.py "Answer in one sentence. Why does ice float?" --strength low --max-tokens 128 --offload-layers 0 --no-offload-head --weight-format 2bit --kv-dtype fp8

# 64K completo en 8 GB VRAM (N=0, head=GPU, KV int4 -> 17.84 tok/s decode, 6.99 GB alloc)
python run.py --benchmark-context 65536 --offload-layers 0 --no-offload-head --kv-dtype int4 --cuda-graph

# Servidor OpenAI-compatible HTTP/SSE (perfiles: fast, long64k, dense131k, dense256k, long256k, long512k, long1m)
python serve.py --profile fast --port 8000

# 131K denso en 8 GB VRAM (tq3 Hadamard-128 3-bit, N=0, head=GPU -> 17.79-17.84 tok/s decode, 105.6 tok/s prefill, 4/4 agujas + 5/5 partidas)
python run.py --benchmark-context 131072 --offload-layers 0 --no-offload-head --kv-dtype tq3 --cuda-graph

# 256K denso rápido en 8 GB VRAM (tq3, N=4, head=GPU -> 11.21 tok/s decode, 77.5 tok/s prefill, 7.26 GB alloc, 20.4x vs M2!)
python run.py --benchmark-context 262144 --offload-layers 4 --no-offload-head --kv-dtype tq3 --cuda-graph

# 1M (1,048,576 tokens — 100% del contexto nativo!) en 8 GB VRAM + 5.65 GB RAM -> 14.94 tok/s decode
python run.py --benchmark-context 1048544 --benchmark-decode 32 --offload-layers 0 --no-offload-head --kv-mode shadow --kv-dtype int4 --shadow-top-pages 64 --cuda-graph

# 512K en 8 GB VRAM (ShadowKV/Quest int4 + OpenMP -> 13.24 tok/s decode, 3.67 GB RAM)
python run.py --benchmark-context 524288 --offload-layers 0 --no-offload-head --kv-mode shadow --kv-dtype int4 --shadow-top-pages 64 --cuda-graph

# 256K en 8 GB VRAM denso (N=8, head chunked, KV int4 -> 6.08 tok/s decode, 6.54 GB alloc, 64/64 exacta)
python run.py "Answer in one sentence. Why does ice float?" --strength low --max-tokens 128 --max-context 262144 --offload-layers 8 --head-chunk-size 16384 --kv-dtype int4 --no-recover

# 256K alta fidelidad en 8 GB VRAM (N=14, head chunked, KV fp8 -> 5.10 tok/s decode, 6.52 GB alloc)
python run.py "Answer in one sentence. Why does ice float?" --strength low --max-tokens 128 --max-context 262144 --offload-layers 14 --head-chunk-size 16384 --kv-dtype fp8 --no-recover
```

## Hallazgos destacados (`docs/benchmarks.md`)

- **Máxima velocidad en 8 GB VRAM (`main` integrado: `fused-cuda` + `shadow-cpp` + `usable-server`):** **`6.77 GB` alloc**, **`1.46 GB` RSS**, **`19.78 tok/s` decode (`4K`)** (**`9.70×`** vs M2 `2.04 tok/s`), `lm_head` 4-bit a **`246.3 GB/s` (`96.2%` GDDR6)**, **`64/64` paridad exacta**.
- **Contexto largo en 8 GB (`M10–M19`, `tq3` Hadamard-128 3-bit + `int4` asim. g32 + `ChunkedHead` async + prefill sin `_pending_tail`):**
  - **`4K` real (`advance 512`):** **`322.46 tok/s` prefill** (`~2×` sin recomputación `_pending_tail`), **`19.78 tok/s` decode**; `PrefixSession` con **LCP rollback** real (`prefix_hit: true`, `163/182` tok, `19.64 tok/s`).
  - **`64K` (`N=0, head=GPU, int4`):** **`7.022 GB` alloc**, **`147.8 tok/s` encode**, **`18.77 tok/s` decode** (`64/64` exacta vs `fp8`).
  - **`131K` denso (`N=0, head=GPU, tq3`):** **`7.148 / 7.371 GB`**, **`105.6 tok/s` prefill**, **`17.79–17.84 tok/s` decode** (**`+70.5%`** vs `int4` `10.46`, **`4/4` agujas + `5/5` partidas + suma exacta `1035`** en `16K` real).
  - **`256K` denso (`N=4, head=GPU, tq3`):** **`7.264 / 7.502 GB`**, **`2.13 GB` RSS**, **`77.5 tok/s` prefill**, **`11.21 tok/s` decode** (**`+84.2%`** vs `int4` `6.08`, **`+120%`** vs `fp8` `5.10`, **`20.4×`** vs M2 `0.55`).
  - **`256K` denso (`N=0, head_chunk=32K, tq3`):** **`7.005 / 7.325 GB`**, **`8.60 tok/s` decode** (preset `dense256k`).
  - **`256K` (`N=8, head_chunk=16K, int4`):** **`6.543 GB` alloc**, **`88.4 tok/s` encode**, **`6.08 tok/s` decode** (**`11.1×`** vs M2 `0.55 tok/s`, **`−1.01 GB`**, `64/64` exacta vs `fp8`).
  - **`256K` (`N=14, head_chunk=16K, fp8`):** **`6.576 GB` alloc**, **`121.1 tok/s` encode**, **`4.96 tok/s` decode** (`64/64` exacta).
- **Contexto ultra-largo sparse (`ShadowKV / Quest` + OpenMP + `fused-cuda` — 52 capas + `lm_head` 100% en VRAM):**
  - **`256K` (`shadow fp8`):** **`6.781 / 6.956 GB`**, **`3.24 GB` RSS**, **`13.84 tok/s` decode** (**`25.2×`** vs M2 `0.55 tok/s`).
  - **`512K` (`shadow int4`):** **`6.834 / 7.040 GB`**, **`3.67 GB` RSS**, **`13.24 tok/s` decode**.
  - **`1M` (`1,048,576` tokens, `shadow int4`):** **`6.942 / 7.160 GB`**, **`5.65 GB` RSS**, **`144.5 tok/s` encode**, **`14.94 tok/s` decode** (**100% del contexto nativo de Puli 30B!**).
- **Speculative Decoding + CUDA Graphs (`SpeculativeGraphRunner` `B=1` y `B=K+1`, `0 B` extra VRAM):**
  - **`tq3` (`CODE_PROMPT`, `k=5`):** **`44.79 tok/s` decode** (**`2.26×`** vs `19.86`, **`93.8%` aceptación**, **`4.80 tok/step`**, **`96/96` exacto**, `6.709 / 6.820 GB` VRAM).
  - **`fp8`/`int8` (`k=5`):** **`32.49 tok/s` decode puro** (**`79.2%` aceptación**, **`2.46 tok/step`**, **`15.9×`** vs M2 `2.04 tok/s`, `7.13s` total / `13.47 tok/s` incl. prefill) en `6.695 / 6.755 GB` y `1.66 GB` RSS.
- **`base-3 + dp4a` (`0 B` extra VRAM):** `s_b3[256]` `uint64_t` funnel-shift LUT en SRAM lleva `mlp.gate_proj` a **`0.234 ms` (`126.9 GB/s`, `9.2×` vs Triton orig.)**.
- **`2-bit + dp4a` (12–16 GB VRAM):** `mlp.down_proj` alcanza **`0.142 ms` (`256.6 GB/s`, `100%` BW GDDR6, `11.0×` vs Triton orig.)** con **`64/64` paridad exacta**.

> **Nota:** Los pesos del modelo (`models/`, `*.st`, `*.safetensors`, `*.gguf`), notas locales de investigación (`research/`) y el registro de regresiones (`defects/`) están excluidos en `.gitignore`.

## Licencia

Investigación open source. Este repositorio no redistribuye pesos de `LoyalAI/Loyal-Puli-1.5-30B`.
