# Técnicas de optimización sin pérdida de calidad — F4puli

Guía técnica de las optimizaciones implementadas y evaluadas en **`LoyalAI/Loyal-Puli-1.5-30B`** sobre una **RTX 4060 Laptop GPU (8 GB VRAM, `sm_89`, `256 GB/s` GDDR6)**, junto con la hoja de ruta exacta para seguir escalando hacia **`15–50+ tok/s`**.

---

## 1. Desglose actual de latencia (perfil `N=0`, `head=GPU`, `CTX=4K`, `base-3 + dp4a`)

- **Tiempo real medido por token:** `126.6 ms` (**`7.90 tok/s`**) en `6.766 GB` de VRAM.
- **Cómputo real de las 52 capas ternarias (`base-3 + dp4a`):** **`~44.1 ms`** (`35%` del total).
- **Overhead restante (`~82.5 ms`, `65%` del total):**
  - ~**780 lanzamientos de kernels/token** desde Python/PyTorch/ctypes (`52` capas × RMSNorm, `q/k/v/gate/o/up/gate/down`, RoPE, atención, residuales, `fused_rot_d_512_q16`, `lm_head`).
  - Asignaciones temporales `torch.empty` en cada `forward`.
  - Atención local/global (`~5–10 ms`), `lm_head` 4-bit (`~5 ms`) y `fused_rot_d_512_q16` (`~10 ms`).

---

## 2. Técnicas implementadas y verificadas (sin degradar calidad)

| Técnica | Módulo | Ahorro VRAM | Impacto en velocidad | Paridad verificada |
|---|---|---:|---:|---|
| Offload `embedding.st` a CPU | `f4puli/offload.py` | `−546 MB` | `< 1%` | **64/64 exacta** |
| Streaming `head.st` por chunks (async double buffer) | `f4puli/offload.py` | `−600 MB` | **`+13.0%` @131K** (`9.26 → 10.46 tok/s`) | **64/64 exacta** |
| Streaming asíncrono de últimas `N` capas (double buffer) | `f4puli/offload.py` | `−109 MB / capa` | `< 2%` hasta `N=14` (sin `dp4a`) | **64/64 exacta** |
| **FlashDecoding Split-K FP8/INT8 (GQA 16:1)** | `f4puli/flash_kv.py` | `−1.6 GB` KV @256K + `−512 MB` workspace | **143.6×** en atención global @256K | **64/64 exacta** |
| **Prefill chunked (2048 filas)** | `f4puli/fast_ops.py` | `−238 MB` pico temporal | `+1.5–2×` en prefill largo | **64/64 exacta** |
| **Fused FWHT-512 + `x*d` + INT8-g16** | `f4puli/cuda_kernels.py` | `0 B` | **3.38×** vs `codec.rot` | **64/64 exacta** |
| **`base-3 + PTX dp4a` + LUT `uint64` funnel-shift** | `f4puli/cuda_kernels.py` | **`0 B` extra** | **9.2×** vs Triton orig. (`126.9 GB/s`) | **64/64 exacta** |
| **`2-bit + PTX dp4a`** (ideal para 12–16 GB VRAM) | `f4puli/cuda_kernels.py` | `+1.4 GB` | **13.7×** vs Triton orig. (**`256.6 GB/s`**) | **64/64 exacta** |
| **Speculative Decoding N-gram (Prompt Lookup)** | `f4puli/speculative.py` | **`0 B` extra** | **`1.85 tok/step`** (`67.7%` acept.) en código | `95/96` (tie-break BF16) |
| **CUDA Graphs completos y parciales** | `f4puli/cuda_graph.py` | **`0 B` extra** | **`18.45 tok/s` @4K** (`N=0`), **`5.10 tok/s` @256K** (`N=14, fp8`) | **64/64 exacta** |
| **Ring-Buffer Local KV (`LocalRingKVCache`)** | `f4puli/local_kv.py` | **`0 B` extra** | Cero `torch.cat`/`.clone()` en decode | **64/64 exacta** |
| **Global KV Cache `int4` asimétrico min-max g32** | `f4puli/flash_kv.py`, `f4puli/kv_cache.py` | **`−0.68 GB` @256K** (`1.77 → 1.09 GB`) | **`17.71` @64K**, **`10.46` @131K**, **`6.08` @256K** | **64/64 exacta** vs `fp8` |
| **`ShadowKV / Quest` (KV en RAM + landmarks VRAM)** | `f4puli/shadow_kv.py`, `f4puli/cuda_graph.py` | **`−1.74 GB` @256K** (todo `N=0` en VRAM) | **`13.65` @256K**, **`14.07 tok/s` @512K** | *Needle* OK (`rel < 0.05`); `26/64` vs `dense` |
| **Kernel `base-3 dp4a small-B` (`B=2..8`)** | `f4puli/cuda_kernels.py` | **`0 B` extra** | **`4.0×–10.7×`** vs prefill chunked; **`9.38 tok/s`** incl. prefill (eager) | **`96/96` exacta** (`79.2%` acept., `2.46 tok/step`) |
| **`SpeculativeGraphRunner` (`B=1` y `B=K+1`)** | `f4puli/cuda_graph.py`, `f4puli/speculative.py` | **`0 B` extra** | **`29.21 tok/s` decode** (`k=5`, `+58%` vs `18.49`) | Lossless (empate BF16 en pos 25) |

---

## 3. Próximas técnicas de mayor ROI (sin pérdida de calidad)

### A. **CUDA Graphs para decode estático** *(ROI #1 en 8 GB VRAM: `7.9 → ~14–18 tok/s`)*
- Capturar el grafo de 1 token (52 capas + `norm` + `head`) con buffers fijos (`static_x`, `static_xq`, `static_pos`, `static_cos/sin`) y ejecutar **`graph.replay()`** una vez por token.
- Elimina casi todo el overhead de **`~82.5 ms/token`** de Python/PyTorch/ctypes, acercando `base-3 + dp4a` al techo de sus `44.1 ms` ternarios + `head`/atención (**`~14–18 tok/s` en `6.8 GB` VRAM**).

### B. **Fusión agresiva de kernels por bloque**
- Fusionar **`input_layernorm` + `x*d` + `FWHT-512` + `INT8-g16`** en un solo kernel CUDA (y reutilizar la misma activación `xq/xs/xsum` entre **`q_proj`, `gate_proj`, `k_proj`, `v_proj`** y entre **`mlp.gate_proj` y `mlp.up_proj`**!).
- Hoy se llama `fused_rot_d_512_q16` **312 veces/token**; compartir la rotación donde `d` coincide o fusionar la norma reduce drásticamente memoria y lanzamientos.

### C. **Speculative Decoding avanzado (`2×–3×` sobre el decode base -> `35–50+ tok/s`)**
1. **Prompt-Lookup N-gram (ya implementado):** excelente en edición de código, RAG y resúmenes literales (`+0 B` VRAM).
2. **Self-Speculative Decoding (layer skipping / early exit):** generar un borrador saltando p.ej. 16 capas intermedias y verificar en 1 pasada completa de 52 capas (**100% lossless**, sin cargar un segundo modelo).
3. **Cabeza draft estilo EAGLE / Medusa o draft model 0.5B–1B:** en GPUs de **12–16 GB VRAM** junto con `--weight-format 2bit` (`256.6 GB/s`), permite cruzar cómodamente **`50+ tok/s` sin perder calidad**.

### D. **Prefix Caching multi-turno y compresión/sparsity de KV (`KIVI`, `ShadowKV`, `Quest`, `InfLLM`)**
- **Prefix Caching:** en chats multi-turno, conservar el prefijo del KV cache de las 13 capas globales (NoPE) evita recalcular el *system prompt* y documentos largos.
- **KIVI (asimétrico: K por canal / V por token en INT4):** a diferencia de nuestro `int4` simétrico grupo-32 actual (que ya baja 256K de `1.77 → 0.98 GB`), cuantizar `K` por canal (donde viven los *outliers*) mejora la fidelidad en contextos muy largos (256K–1M tokens).
- **Sparsity de atención (ShadowKV / Quest / InfLLM):** en `full_attention` de 13 capas globales a 256K–1M tokens, leer solo los bloques top-k más relevantes en decode (o mantener *landmarks* + ventana) reduce drásticamente el ancho de banda y permite mantener el KV completo en RAM/GPU sin perder recuperación de *needle-in-a-haystack*.

### E. **Superar el cuello PCIe en `131K–256K` (`head` + capas offloaded)**
- **Prefetch asíncrono de `lm_head` (`ChunkedHead`):** *implementado en M10* (`+13.0%` @131K). En `N=14`, limitar el prefetch al caso `N=0` evita contención en el único enlace PCIe Gen4 x8.
- **Offload híbrido de `lm_head` en CPU DDR5 / OpenMP:** para lotes de 1 token con `head_chunk` pequeño, evaluar si el GEMV 4-bit en CPU AVX2/AVX-512 en paralelo con la GPU ahorra tráfico PCIe.
- **Pool persistente de memoria fijada (*pinned memory pool*):** evitar `pin_memory()` repetido entre recargas y reducir la presión sobre el working set de WSL2/Windows.
