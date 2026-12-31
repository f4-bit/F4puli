"""Launch an OpenAI-compatible HTTP/SSE server for Loyal-Puli-1.5-30B (F4puli)."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
import time

import torch

from f4puli.exl3_backend import DEFAULT_EXL3_MODEL_DIR, EXL3_PROFILES, ExLlamaV3Session
from f4puli.prefix_cache import PROFILE_PRESETS, PrefixSession
from f4puli.runner import OptimizedStream, _import_model_modules, _rss_mb, load_model
from f4puli.server import create_server


def main() -> int:
    ap = argparse.ArgumentParser(description="OpenAI-compatible SSE server for F4puli")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--backend", choices=["puli", "exl3"], default="puli")
    ap.add_argument("--profile", default=None, help="Preset name (puli: fast/dense131k/long1m/...; exl3: ora16k/ora64k/ora131k)")
    ap.add_argument("--model-dir", type=Path, default=None)
    ap.add_argument("--kv-bits", type=int, default=None, help="EXL3 quantized KV cache bits (2/3/4/5/6/8)")
    ap.add_argument("--max-context", type=int, default=None, help="Override preset max context length")
    ap.add_argument("--ngram-draft", type=int, default=0, help="EXL3 native n-gram draft tokens (0 = disabled)")
    ap.add_argument("--skip-checksum", action="store_true")
    ap.add_argument("--no-cuda-graph", action="store_true")
    args = ap.parse_args()

    t0 = time.perf_counter()
    if args.backend == "exl3":
        profile_name = args.profile or "ora131k"
        if profile_name not in EXL3_PROFILES:
            ap.error(f"Invalid profile '{profile_name}' for --backend exl3 (choices: {sorted(EXL3_PROFILES)})")
        preset = EXL3_PROFILES[profile_name]
        model_dir = args.model_dir or DEFAULT_EXL3_MODEL_DIR
        session = ExLlamaV3Session(
            model_dir,
            max_context=args.max_context or preset.max_context,
            kv_bits=args.kv_bits if args.kv_bits is not None else preset.kv_bits,
            max_chunk_size=preset.max_chunk_size,
            ngram_draft=args.ngram_draft,
        )
        load_s = time.perf_counter() - t0
    else:
        profile_name = args.profile or "fast"
        if profile_name not in PROFILE_PRESETS:
            ap.error(f"Invalid profile '{profile_name}' for --backend puli (choices: {sorted(PROFILE_PRESETS)})")
        preset = PROFILE_PRESETS[profile_name]
        model_dir = args.model_dir or Path("models/Loyal-Puli-1.5-30B")
        mods = _import_model_modules(model_dir)
        if not args.skip_checksum:
            mods["unpack"].check()

        model, head, streamer = load_model(
            model_dir,
            mods,
            offload_embedding=preset.offload_embedding,
            offload_head=preset.offload_head,
            head_chunk_size=preset.head_chunk_size,
            offload_layers=preset.offload_layers,
            pin_memory=True,
            fast_kernels=True,
            weight_format="base3",
            use_dp4a=True,
            device="cuda",
        )
        load_s = time.perf_counter() - t0
        tokenizer = mods["AutoTokenizer"].from_pretrained(str(model_dir), local_files_only=True)
        stream = OptimizedStream(
            model,
            head,
            streamer,
            args.max_context or preset.max_context,
            mods,
            kv_dtype=preset.kv_dtype,
            kv_mode=preset.kv_mode,
            shadow_top_pages=preset.shadow_top_pages,
            fast_kernels=True,
        )
        session = PrefixSession(
            stream,
            tokenizer,
            head,
            use_cuda_graph=(preset.cuda_graph and not args.no_cuda_graph),
        )

    srv = create_server(session, profile_name, host=args.host, port=args.port)
    print(
        f"F4puli server ready on http://{args.host}:{args.port} | backend={args.backend} | profile={profile_name} "
        f"| load={load_s:.2f}s | alloc={torch.cuda.memory_allocated()/1e9:.3f} GB | RSS={_rss_mb():.1f} MiB",
        file=sys.stderr,
        flush=True,
    )
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        srv.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
