"""VRAM and RAM budget estimator (--memory-plan) for Loyal-Puli-1.5-30B."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Dict, List


# Verified fallback sizes (bytes) from LoyalAI/Loyal-Puli-1.5-30B README/pack.json
DEFAULT_EMBEDDING_BYTES = 546_000_000
DEFAULT_HEAD_BYTES = 714_000_000
DEFAULT_SCALES_BYTES = 26_000_000
DEFAULT_LAYER_BYTES = 109_000_000  # ~109 MB decimal per layer including scales
DEFAULT_PREFILL_EXPAND_PEAK_BYTES = 19968 * 6656 * 2  # ~265.8 MB BF16 MLP matrix
DEFAULT_CUDA_OVERHEAD_BYTES = 450_000_000  # CUDA context + allocator fragmentation + activations


@dataclass(frozen=True)
class MemoryPlan:
    model_dir: str
    max_context: int
    prefill_chunk: int
    num_layers: int
    num_local_layers: int
    num_global_layers: int
    kv_dtype: str
    offload_embedding: bool
    offload_head: bool
    head_chunk_size: int
    offload_layers: int
    pin_memory: bool
    vram_budget_gb: float
    # VRAM breakdown (bytes)
    vram_weights_resident: int
    vram_layer_buffers: int
    vram_head_buffer: int
    vram_kv_local: int
    vram_kv_global: int
    vram_prefill_expand_peak: int
    vram_cuda_overhead: int
    # RAM breakdown (bytes)
    ram_normal: int
    ram_pinned: int
    warnings: List[str]

    @property
    def vram_total_bytes(self) -> int:
        return (
            self.vram_weights_resident
            + self.vram_layer_buffers
            + self.vram_head_buffer
            + self.vram_kv_local
            + self.vram_kv_global
            + self.vram_prefill_expand_peak
            + self.vram_cuda_overhead
        )

    @property
    def vram_total_gb(self) -> float:
        return self.vram_total_bytes / 1e9

    @property
    def vram_total_gib(self) -> float:
        return self.vram_total_bytes / (1024 ** 3)

    @property
    def ram_total_gb(self) -> float:
        return (self.ram_normal + self.ram_pinned) / 1e9

    @property
    def ram_pinned_gb(self) -> float:
        return self.ram_pinned / 1e9

    @property
    def fits_budget(self) -> bool:
        return self.vram_total_gb <= self.vram_budget_gb


def _file_size_or(path: Path, fallback: int) -> int:
    if path.is_file():
        return path.stat().st_size
    return fallback


def compute_memory_plan(
    model_dir: str | Path,
    max_context: int,
    prefill_chunk: int = 512,
    offload_embedding: bool = True,
    offload_head: bool = True,
    head_chunk_size: int = 32768,
    offload_layers: int = 8,
    kv_dtype: str = "fp8",
    pin_memory: bool = True,
    vram_budget_gb: float = 7.0,
    fast_kernels: bool = True,
    weight_format: str = "base3",
) -> MemoryPlan:
    model_path = Path(model_dir)
    cfg_path = model_path / "config.json"
    if not cfg_path.is_file():
        raise FileNotFoundError(f"config.json not found in {model_path}")

    raw_cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    tc = raw_cfg["text_config"]

    num_layers = int(tc["num_hidden_layers"])
    max_pos = int(tc["max_position_embeddings"])
    layer_types = tc["layer_types"]
    num_global = sum(1 for t in layer_types if t == "full_attention")
    num_local = num_layers - num_global
    num_kv_heads = int(tc["num_key_value_heads"])
    head_dim = int(tc["head_dim"])
    sliding_window = int(tc["sliding_window"])
    vocab_size = int(tc["vocab_size"])
    hidden_size = int(tc["hidden_size"])
    intermediate_size = int(tc["intermediate_size"])

    if not (1 <= max_context <= max_pos):
        raise ValueError(f"max_context must be in [1, {max_pos}], got {max_context}")
    if prefill_chunk < 1:
        raise ValueError(f"prefill_chunk must be >= 1, got {prefill_chunk}")
    if not (0 <= offload_layers <= num_layers):
        raise ValueError(f"offload_layers must be in [0, {num_layers}], got {offload_layers}")
    if head_chunk_size < 1 or head_chunk_size > vocab_size:
        raise ValueError(f"head_chunk_size must be in [1, {vocab_size}], got {head_chunk_size}")
    if kv_dtype not in ("bf16", "int8", "fp8", "int4", "tq3"):
        raise ValueError(f"Unsupported kv_dtype: {kv_dtype}")

    emb_bytes = _file_size_or(model_path / "embedding.st", DEFAULT_EMBEDDING_BYTES)
    head_bytes = _file_size_or(model_path / "head.st", DEFAULT_HEAD_BYTES)
    scales_bytes = _file_size_or(model_path / "scales.st", DEFAULT_SCALES_BYTES)
    per_layer_scale = scales_bytes // num_layers

    layer_sizes: List[int] = []
    for i in range(num_layers):
        layer_sizes.append(
            _file_size_or(model_path / f"layer-{i:02d}.st", DEFAULT_LAYER_BYTES - per_layer_scale)
            + per_layer_scale
        )

    avg_layer_bytes = max(layer_sizes) if layer_sizes else DEFAULT_LAYER_BYTES
    offload_start = num_layers - offload_layers
    resident_layers_bytes = sum(layer_sizes[:offload_start])
    if weight_format == "2bit":
        # 5 trits/byte -> 4 trits/byte (~1.25x on ternary Q bytes, ~1.22x total layer bytes)
        resident_layers_bytes = int(resident_layers_bytes * 1.22)
    offloaded_layers_bytes = sum(layer_sizes[offload_start:])

    vram_weights_resident = resident_layers_bytes
    if not offload_embedding:
        vram_weights_resident += emb_bytes
    if not offload_head:
        vram_weights_resident += head_bytes

    n_slots = min(2, offload_layers)
    vram_layer_buffers = n_slots * avg_layer_bytes if offload_layers > 0 else 0

    if offload_head:
        vram_head_buffer = int(head_bytes * (head_chunk_size / vocab_size))
    else:
        vram_head_buffer = 0

    # Local sliding window KV cache is always BF16
    local_tokens = min(max_context, sliding_window - 1)
    vram_kv_local = num_local * 2 * local_tokens * num_kv_heads * head_dim * 2

    # Global KV cache: 2 tensors (K, V) per layer
    elems_per_layer = max_context * num_kv_heads * head_dim
    if kv_dtype == "bf16":
        vram_kv_global = num_global * 2 * elems_per_layer * 2
    elif kv_dtype == "tq3":
        # Hadamard-128 + asymmetric group-64 3-bit: 48 B data + 2 * 4 B meta = 56 B/head/tensor
        data_bytes = (elems_per_layer * 3) // 8
        meta_per_layer = max_context * num_kv_heads * (head_dim // 64) * 4
        vram_kv_global = num_global * 2 * (data_bytes + meta_per_layer)
    elif kv_dtype == "int4":
        # int4 asymmetric min-max group-32: 0.5 B/elem + 2 BF16 (scale + min = 4 B) per 32 elements
        data_bytes = elems_per_layer // 2
        meta_per_layer = max_context * num_kv_heads * (head_dim // 32) * 4
        vram_kv_global = num_global * 2 * (data_bytes + meta_per_layer)
    else:
        # int8/fp8: 1 byte/element + 1 BF16 (2 byte) scale per (token, head)
        scales_per_layer = max_context * num_kv_heads * 2
        vram_kv_global = num_global * 2 * (elems_per_layer + scales_per_layer)

    # _expand temp matrix in packed_ops.py during prefill (when prefill_chunk > 1)
    if prefill_chunk > 1:
        eff_rows = min(intermediate_size, 2048) if fast_kernels else intermediate_size
        vram_prefill_expand_peak = eff_rows * hidden_size * 2
    else:
        vram_prefill_expand_peak = 0

    # RAM accounting
    ram_normal = 0
    ram_pinned = 0
    if offload_embedding:
        # Embeddings stay in pageable RAM to spare Windows/WSL2 locked pages
        ram_normal += emb_bytes
    if offload_head:
        if pin_memory:
            ram_pinned += head_bytes
        else:
            ram_normal += head_bytes
    if offload_layers > 0:
        if pin_memory:
            ram_pinned += offloaded_layers_bytes
        else:
            ram_normal += offloaded_layers_bytes
    # Account for Python/PyTorch/scales baseline (~1.2 GB)
    ram_normal += 1_200_000_000

    warnings: List[str] = []
    plan_total_gb = (
        vram_weights_resident
        + vram_layer_buffers
        + vram_head_buffer
        + vram_kv_local
        + vram_kv_global
        + vram_prefill_expand_peak
        + DEFAULT_CUDA_OVERHEAD_BYTES
    ) / 1e9
    if plan_total_gb > vram_budget_gb:
        warnings.append(
            f"Estimated peak VRAM ({plan_total_gb:.2f} GB) exceeds budget ({vram_budget_gb:.2f} GB). "
            f"Consider increasing --offload-layers, lowering --max-context, or using --kv-dtype fp8/int8."
        )
    if ram_pinned / 1e9 > 3.5:
        warnings.append(
            f"Pinned RAM ({ram_pinned / 1e9:.2f} GB) is high for ~10 GB free RAM. "
            f"Consider --no-pin-memory or fewer --offload-layers."
        )
    if kv_dtype == "bf16" and max_context >= 131072:
        warnings.append(
            f"BF16 global KV cache at {max_context} tokens uses {vram_kv_global / (1024**3):.2f} GiB."
        )

    return MemoryPlan(
        model_dir=str(model_path),
        max_context=max_context,
        prefill_chunk=prefill_chunk,
        num_layers=num_layers,
        num_local_layers=num_local,
        num_global_layers=num_global,
        kv_dtype=kv_dtype,
        offload_embedding=offload_embedding,
        offload_head=offload_head,
        head_chunk_size=head_chunk_size,
        offload_layers=offload_layers,
        pin_memory=pin_memory,
        vram_budget_gb=vram_budget_gb,
        vram_weights_resident=vram_weights_resident,
        vram_layer_buffers=vram_layer_buffers,
        vram_head_buffer=vram_head_buffer,
        vram_kv_local=vram_kv_local,
        vram_kv_global=vram_kv_global,
        vram_prefill_expand_peak=vram_prefill_expand_peak,
        vram_cuda_overhead=DEFAULT_CUDA_OVERHEAD_BYTES,
        ram_normal=ram_normal,
        ram_pinned=ram_pinned,
        warnings=warnings,
    )


def format_memory_plan(plan: MemoryPlan) -> str:
    def _mb(b: int) -> str:
        return f"{b / (1024 ** 2):8.1f} MiB"

    def _gb(b: int) -> str:
        return f"{b / 1e9:6.2f} GB"

    lines = [
        "=== F4puli Memory Plan (dry-run) ===",
        f"Model dir         : {plan.model_dir}",
        f"Context cap       : {plan.max_context:,} tokens (prefill chunk={plan.prefill_chunk})",
        f"Layers            : {plan.num_layers} ({plan.num_local_layers} local BF16, {plan.num_global_layers} global {plan.kv_dtype})",
        f"Offload           : embedding={plan.offload_embedding}, head={plan.offload_head} (chunk={plan.head_chunk_size}), layers={plan.offload_layers} (pin={plan.pin_memory})",
        "",
        "VRAM Breakdown:",
        f"  Resident weights     : {_mb(plan.vram_weights_resident)} ({_gb(plan.vram_weights_resident)})",
        f"  Layer stream buffers : {_mb(plan.vram_layer_buffers)} ({_gb(plan.vram_layer_buffers)})",
        f"  Head chunk buffer    : {_mb(plan.vram_head_buffer)} ({_gb(plan.vram_head_buffer)})",
        f"  KV local (BF16)      : {_mb(plan.vram_kv_local)} ({_gb(plan.vram_kv_local)})",
        f"  KV global ({plan.kv_dtype:<4})     : {_mb(plan.vram_kv_global)} ({_gb(plan.vram_kv_global)})",
        f"  Prefill _expand peak : {_mb(plan.vram_prefill_expand_peak)} ({_gb(plan.vram_prefill_expand_peak)})",
        f"  CUDA/act overhead    : {_mb(plan.vram_cuda_overhead)} ({_gb(plan.vram_cuda_overhead)})",
        "  -----------------------------------------------",
        f"  TOTAL EST. PEAK VRAM : {_mb(plan.vram_total_bytes)} ({plan.vram_total_gb:.2f} GB / {plan.vram_total_gib:.2f} GiB)  [budget: {plan.vram_budget_gb:.2f} GB]",
        "",
        "RAM Breakdown (host):",
        f"  Normal (pageable)    : {_mb(plan.ram_normal)} ({_gb(plan.ram_normal)})",
        f"  Pinned (page-locked) : {_mb(plan.ram_pinned)} ({_gb(plan.ram_pinned)})",
        f"  TOTAL EST. HOST RAM  : {plan.ram_total_gb:.2f} GB",
    ]
    if plan.warnings:
        lines.append("")
        lines.append("Warnings:")
        for w in plan.warnings:
            lines.append(f"  [!] {w}")
    return "\n".join(lines)
