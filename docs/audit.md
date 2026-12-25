# Auditoría técnica — Fase 0 (Entorno) y Fase 1 (`LoyalAI/Loyal-Puli-1.5-30B`)

Fecha: 2026-12-25.

> Todas las referencias de línea corresponden a los archivos descargados de `LoyalAI/Loyal-Puli-1.5-30B` (sin pesos `.st`) en `models/Loyal-Puli-1.5-30B/` (excluidos por `.gitignore`).

---

## 1. Fase 0 — Estado del entorno local (Windows)

| Intérprete | `torch` | `cuda` | `triton` / `triton-windows` | `safetensors` | `transformers` | `flash_attn` |
|---|---|---|---|---|---|---|
| `C:\edb\languagepack\v4\Python-3.11\python.exe` (3.11.14) | `2.14.1+cpu` | `False` (`None`) | NO instalado | `0.8.0` | `5.15.0` (`MuseGlimmerConfig` presente) | NO instalado |
| `Python 3.12.9` | NO instalado | — | NO instalado | NO instalado | NO instalado | NO instalado |
| `Python 3.13.6` | NO instalado | — | NO instalado | NO instalado | NO instalado | NO instalado |

- **Hardware base verificado:**
  - GPU: `NVIDIA GeForce RTX 4060 Laptop GPU` (`8188 MiB` totales, `6270 MiB` libres en reposo, driver `616.92`).
  - RAM: `23.69 GB` totales, `13.03 GB` libres.
  - Disco `C:`: `44.62 GB` libres.
  - WSL2: distro `Ubuntu` disponible (actualmente detenida).
- **Versión de referencia del autor (`models/Loyal-Puli-1.5-30B/README.md:145`):** PyTorch `2.14`, Transformers `5.25.1`, Triton `3.8` en una H200.
- **Conclusión Fase 0:** Para ejecutar el runner CUDA/Triton será necesario crear un entorno aislado con PyTorch CUDA + Triton (preferiblemente en **WSL2** para evitar la fragilidad de `triton-windows` y asegurar disponibilidad de `aten._flash_attention_forward`).

---

## 2. Fase 1 — Arquitectura y formato (`config.json`, `pack.json`)

### `config.json` (`text_config`)
- `model_type`: `muse_glimmer` (`text_config.model_type`: `muse_glimmer_text`), `dtype`: `bfloat16`.
- `num_hidden_layers`: **52**.
- `hidden_size`: **6656**, `intermediate_size`: **19968**, `vocab_size`: **202048**.
- `num_attention_heads`: **32**, `num_key_value_heads`: **2** (GQA **16:1**), `head_dim`: **128**.
- `sliding_window`: **2048**.
- `max_position_embeddings`: **1,048,576** (`config.json:145`) — *nota: el README oficial menciona contexto de 131K tokens, pero `config.json` permite hasta 1M.*
- **Atención híbrida (39 locales + 13 globales):**
  - **13 capas `full_attention`** (índices `3, 7, 11, 15, 19, 23, 27, 31, 35, 39, 43, 47, 51`): `layer_rope_theta[i] = 0` (**NoPE**, sin RoPE aplicado en capas globales).
  - **39 capas `sliding_attention`**: `layer_rope_theta[i] = 500000.0` (RoPE estándar).

### `pack.json`
- `format`: `glimmer-ternary-v1`, `stage`: `sustain_0006`, `layers`: `52`, `weights_bytes`: `6,953,901,944` (~6.95 GB decimal / ~6.48 GiB).
- Base: `meta-models/Muse-Glimmer-1.5-30B` (revisión `4bc2b4050e6e7ea0d989131dbe55d7eb5b1a72aa`).
- `SHA256SUMS` verifica 71 archivos (`unpack.py:11-18`).

### Licencia del modelo (nota de cumplimiento)
- `README.md:204-217` especifica **No Anthropic License v1.0 (NAL)** para las modificaciones de Loyal AI. Las versiones modificadas deben mostrar atribución *"Based on Loyal Puli 1.5 by Loyal"* e identificar los cambios (Sección 10).

---

## 3. Auditoría de carga de pesos (`chat.py`, `unpack.py`, `codec.py`)

| Componente | Archivo y líneas | Dispositivo actual | Notas para offloading |
|---|---|---|---|
| `MuseGlimmerTextModel` | `chat.py:29-31` | `meta` | `_attn_implementation='sdpa'`; luego se reemplazan `embed_tokens`, `norm` y capas. |
| `rotary_emb` | `chat.py:32` | `cuda` | Tamaño mínimo (buffers RoPE). |
| `embedding.st` (3-bit, ~546 MB) | `chat.py:33`, `Embedding.forward` `chat.py:23-26` | `cuda` | **Muy fácil de mover a CPU:** ya indexa solo filas `v[ids.flatten()]`, desempaqueta en FP32, aplica RMSNorm y devuelve BF16. |
| `head.st` (4-bit, ~714 MB) + `norm` | `chat.py:34-36` | `cuda` | `head` (`lm_head.weight`, `[202048, 6656]`) solo se ejecuta sobre el último token `x[:, -1:]` (`streaming.py:72`). Puede hacerse *streaming* por chunks de vocabulario sin reservar 714 MB en VRAM. |
| `scales.st` | `chat.py:37` | `cpu` | Luego `layer(i, scales, dev)` (`unpack.py:19-22`) mueve los scales de la capa `i` a `dev`. |
| `layer-00.st` .. `layer-51.st` | `chat.py:38-42` | `cuda` | Cada `nn.Linear` se reemplaza por `Matrix(d, k+'.weight')` (`chat.py:11-19`) con tensores `q, s, d` y opcionales `g, r` (ternario). |

### Hallazgo importante en `packed_ops.py`
- **Decode (`x.numel() == k`, batch=1, seq=1)** (`packed_ops.py:41-43`): ejecuta el kernel Triton `_mv` (`packed_ops.py:24-32`), que desempaqueta al vuelo (5 trits/byte en ternario o 4-bit en Q/K/V/head) y acumula en FP32 sin materializar la matriz.
- **Prefill (`x.numel() != k`)** (`packed_ops.py:45-47`): ejecuta `_expand` (`packed_ops.py:33-37`), que **materializa la matriz completa `(m, k)` en BF16** en VRAM y llama a `F.linear(x, w)`. En la capa MLP más grande (`19968 × 6656` BF16), ese temporal pico es de **~265 MB** por proyección.
- En `Matrix.forward` (`chat.py:16-19`), la rotación de entrada usa una matriz Hadamard 512×512 en caché (`codec.py:6-10`): `rot(x.float() * self.d.float())`.

---

## 4. Auditoría del KV cache y operador de atención (`streaming.py`, `fa.py`)

### Reserva del límite de contexto (bug confirmado)
- `chat.py:60-63`:
  ```python
  free = m.config.max_position_embeddings - ids.shape[1]
  count = min(a.max_tokens, free) if a.max_tokens is not None else free
  stream = Stream(m, head, ids.shape[1] + count)
  ```
- Si se omite `--max-tokens`, `self.end` se fija en `1,048,576` tokens, lo que reserva **~13 GiB** solo en KV cache BF16 global.

### Capas locales vs globales
- **39 capas locales (`sliding_attention`)** (`streaming.py:55-59`):
  - `win = self.c.sliding_window - 1` (`2047`).
  - Almacena tupla inmutable `(k[:, -win:].clone(), v[:, -win:].clone())` — reemplazada en cada paso.
  - Consumo BF16: `39 × 2 × 2047 × 2 × 128 × 2 B` ≈ **77.96 MiB** fijos.
- **13 capas globales (`full_attention`)** (`streaming.py:60-66`):
  - `win = -1`.
  - Reserva perezosa `[x.new_empty((1, self.end, 2, 128)) for _ in range(2)]` en BF16 (`streaming.py:62-63`).
  - Escritura in-place `past[0][:, self.at:self.at+size].copy_(k)` y slice `a0[:, :self.at+size]` (`streaming.py:64-65`).
  - Consumo BF16 exacto: **13 MiB por cada 1,024 tokens**:
    - 16K tokens: `208 MiB`
    - 64K tokens: `832 MiB`
    - 128K (131,072): `1,664 MiB` (~1.625 GiB)
    - 256K (262,144): `3,328 MiB` (~3.25 GiB)

### Operador exacto de atención
- **Primer bloque (`self.at == 0` y `size <= 2048`)** (`streaming.py:67-71`): `F.scaled_dot_product_attention(..., is_causal=size>1, enable_gqa=True, scale=a.scaling)`.
- **Todos los bloques posteriores y todo el *decode*** (`streaming.py:72`): `Flash.apply(q, k, v, win)`, que invoca **`torch.ops.aten._flash_attention_forward`** (`fa.py:8`) con `window_size_left=window, window_size_right=0`.
  - **Riesgo Windows:** este operador interno de PyTorch suele no estar compilado o fallar en builds de Windows; en WSL2/Linux tiene soporte estándar.

### Flags de CLI y mecanismos existentes (`chat.py:45-53`, `streaming.py:76-241`)
- CLI actual: `prompt`, `--file`, `--prefill` (default `1024`), `--max-tokens` (default `None`), `--strength` (`low|medium|high|xhigh`, default `low`), `--raw`.
- Detección/reparación de bucles: `Cycles` (`streaming.py:132-164`), `Recovery` (`streaming.py:169-207`) y `copies`/`fulfilled`/`literal_completed` (`streaming.py:210-241`).
- Verificación de integridad: `check()` en `unpack.py:11-18`.

---

## 5. Implicaciones clave para las siguientes fases
1. **Entorno:** Instalar/usar un entorno con PyTorch CUDA + Triton (WSL2 recomendado) antes de ejecutar el smoke test con pesos reales.
2. **VRAM real de Windows (≤ 6.3–7.0 GB):** A 256K con KV BF16 (3.25 GiB) + pesos (6.95 GB) + temporal `_expand` (~265 MB), es indispensable combinar `--max-context`, offloading de `embedding.st` + `head.st` (por chunks) + `N` capas, y cuantización del KV cache de las 13 capas globales.
3. **Oportunidad extra en prefill:** `_expand` temporaliza ~265 MB en MLP grandes; conviene mantener `--prefill` bajo (256–512) y considerar a futuro un kernel GEMM ternario con tiling.
4. **NoPE en capas globales:** Como `layer_rope_theta[i] = 0` en las 13 capas `full_attention`, el almacenamiento KV cache cuantizado no tiene que preocuparse por re-rotación RoPE en atención chunked.
