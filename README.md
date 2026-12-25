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
| **Fase 1B** | Control de memoria (`--max-context`, `--prefill`, `--memory-plan` dry-run con techo Windows). | Pendiente |
| **Fase 2** | Offloading selectivo (`embedding.st` en CPU, `--offload-layers N` con double buffering, `head.st` en streaming por chunks de vocabulario). | Pendiente |
| **Fase 3** | Cuantización del KV cache en las **13 capas globales** (39 locales permanecen en BF16), iniciando con atención chunked + *online softmax* (INT8/FP8). | Pendiente |
| **Fase 4** | Pruebas de paridad numérica (token a token vs original) y benchmarks a 16K, 64K, 131K y 256K tokens. | Pendiente |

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

> **Nota:** Los pesos del modelo (`models/`, `*.st`, `*.safetensors`, `*.gguf`), notas locales de investigación (`research/`) y el registro de regresiones (`defects/`) están excluidos en `.gitignore`.

## Licencia

Investigación open source. Este repositorio no redistribuye pesos de `LoyalAI/Loyal-Puli-1.5-30B`.
