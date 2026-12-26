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
- `docs/benchmarks.md`: Resultados verificados de paridad, escalado 16K–256K y evolución **M2 → M3 (Triton) → M4 (CUDA C++) → M5 (`2-bit` + Speculative) → M6 (`2-bit + __dp4a` 256.6 GB/s)**.
- `f4puli/` y `run.py`: Runner CUDA optimizado (`--memory-plan`, offloading asíncrono con double buffering, `ChunkedHead`, `GlobalKVCache` FP8/INT8/BF16, `fast_ops.py`, `flash_kv.py`, `cuda_kernels.py` y `speculative.py`).
- `tests/test_f4puli.py`: Suite de pruebas unitarias/adversariales en GPU (`27/27 PASSED`).

## Uso rápido (WSL2 / Linux CUDA)

```bash
# Plan de memoria (dry-run, sin cargar pesos)
python run.py --memory-plan --max-context 262144 --offload-layers 16 --head-chunk-size 16384 --kv-dtype fp8

# Recomendado en 8 GB VRAM (base-3, head en GPU, hasta 16K -> 6.36 tok/s decode)
python run.py "Answer in one sentence. Why does ice float?" --strength low --max-tokens 128 --offload-layers 0 --no-offload-head --kv-dtype fp8

# Recomendado en 12–16 GB VRAM (2-bit + PTX dp4a, 256.6 GB/s efectivos, 64/64 paridad exacta)
python run.py "Answer in one sentence. Why does ice float?" --strength low --max-tokens 128 --offload-layers 0 --no-offload-head --weight-format 2bit --kv-dtype fp8

# Bajo VRAM 256K en 8 GB (N=16, head chunked, 6.295 GB alloc -> 3.49 tok/s decode)
python run.py "Answer in one sentence. Why does ice float?" --strength low --max-tokens 128 --max-context 262144 --offload-layers 16 --head-chunk-size 16384 --kv-dtype fp8
```

## Hallazgos destacados (`docs/benchmarks.md`)

- **Saturación 100% GDDR6 (`2-bit + PTX dp4a.s32.s32`):** en `layer-00.st` real, **`mlp.down_proj` alcanza `0.142 ms` (`256.6 GB/s`, `11.0×` vs Triton orig.)** y **`mlp.gate_proj` `0.157 ms` (`231.7 GB/s`, `13.7×`)** con **paridad `64/64` exacta** en el modelo 30B real.
- **Mejor perfil en 8 GB VRAM (`base-3`, `N=0`, `head=GPU`, `CTX=16K`):** **`6.835 GB` alloc**, **`199.21 tok/s` prefill**, **`6.36 tok/s` decode** (**3.12×** vs M2).
- **Contexto 256K en 8 GB (`base-3`, `N=16`):** **`6.295 GB` alloc (`6.398 GB` reserved)**, **`137.05 tok/s` prefill** (**6.71×**), **`3.49 tok/s` decode** (**6.35×** vs M2 `0.55 tok/s`).
- **Compromiso `2-bit` en 8 GB vs 12–16 GB:** en 8 GB el `+25%` de VRAM fuerza offload por PCIe (`~4.3–5.0 tok/s`). En **12–16 GB VRAM** (todo residente), `--weight-format 2bit` desbloquea el kernel de **`256.6 GB/s`** (`~26.6–29.5 ms` para las 52 capas ternarias, base ideal para **`20–30 tok/s`** en 1 token y **`40–60+ tok/s`** con speculative decoding).

> **Nota:** Los pesos del modelo (`models/`, `*.st`, `*.safetensors`, `*.gguf`), notas locales de investigación (`research/`) y el registro de regresiones (`defects/`) están excluidos en `.gitignore`.

## Licencia

Investigación open source. Este repositorio no redistribuye pesos de `LoyalAI/Loyal-Puli-1.5-30B`.
