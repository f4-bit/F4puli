"""Launch an OpenAI-compatible HTTP/SSE server for Loyal-Puli-1.5-30B (F4puli)."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
import time

import torch

from f4puli.prefix_cache import PROFILE_PRESETS, PrefixSession
from f4puli.runner import OptimizedStream, _import_model_modules, _rss_mb, load_model
from f4puli.server import create_server


def main() -> int:
    ap = argparse.ArgumentParser(description="OpenAI-compatible SSE server for F4puli")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--profile", choices=sorted(PROFILE_PRESETS.keys()), default="fast")
    ap.add_argument("--model-dir", type=Path, default=Path("models/Loyal-Puli-1.5-30B"))
    ap.add_argument("--skip-checksum", action="store_true")
    ap.add_argument("--no-cuda-graph", action="store_true")
    args = ap.parse_args()

    preset = PROFILE_PRESETS[args.profile]
    mods = _import_model_modules(args.model_dir)
    if not args.skip_checksum:
        mods["unpack"].check()

    t0 = time.perf_counter()
    model, head, streamer = load_model(
        args.model_dir,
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
    tokenizer = mods["AutoTokenizer"].from_pretrained(str(args.model_dir), local_files_only=True)
    stream = OptimizedStream(
        model,
        head,
        streamer,
        preset.max_context,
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
    srv = create_server(session, preset.name, host=args.host, port=args.port)
    print(
        f"F4puli server ready on http://{args.host}:{args.port} | profile={preset.name} "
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
