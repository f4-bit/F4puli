"""Optional ExLlamaV3 backend session for serving Ora 1.9bpw (EXL3) via F4puli's OpenAI server.

Imports `exllamav3` lazily so environments without ExLlamaV3 keep working normally.
Implements the same `cached_ids` + `generate_stream(...)` contract as `PrefixSession`.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import time
from typing import Any, Dict, Iterator, List, Optional, Tuple

import torch

from f4puli.tools import normalize_messages_for_template

EXL3_CACHE_PAGE_SIZE = 256
VALID_EXL3_KV_BITS = (2, 3, 4, 5, 6, 8)
DEFAULT_EXL3_MODEL_DIR = Path("models/Muse-Glimmer-1.5-30B-Ora-1.9bpw-OR/exllamav3")


@dataclass(frozen=True)
class Exl3Profile:
    """Hardware-tuned ExLlamaV3 preset for 8 GB VRAM GPUs."""

    name: str
    max_context: int
    kv_bits: int
    max_chunk_size: int = 512


EXL3_PROFILES: Dict[str, Exl3Profile] = {
    "ora16k": Exl3Profile(name="ora16k", max_context=18176, kv_bits=4),
    "ora64k": Exl3Profile(name="ora64k", max_context=65536, kv_bits=4),
    "ora131k": Exl3Profile(name="ora131k", max_context=131072, kv_bits=2),
}


def align_exl3_context(max_context: int) -> int:
    """Round context length up to a multiple of ExLlamaV3's 256-token KV page size."""
    ctx = int(max_context)
    if ctx <= 0:
        raise ValueError(f"max_context must be positive, got {ctx}")
    return ((ctx + EXL3_CACHE_PAGE_SIZE - 1) // EXL3_CACHE_PAGE_SIZE) * EXL3_CACHE_PAGE_SIZE


def validate_exl3_kv_bits(kv_bits: int) -> int:
    """Validate EXL3 quantized KV cache bit-width."""
    bits = int(kv_bits)
    if bits not in VALID_EXL3_KV_BITS:
        raise ValueError(f"kv_bits must be one of {VALID_EXL3_KV_BITS}, got {bits}")
    return bits


class ExLlamaV3Session:
    """OpenAI-compatible streaming session backed by ExLlamaV3 (`CacheLayer_quant`)."""

    def __init__(
        self,
        model_dir: Path | str = DEFAULT_EXL3_MODEL_DIR,
        *,
        max_context: int = 131072,
        kv_bits: int = 2,
        max_chunk_size: int = 512,
        ngram_draft: int = 0,
        stop_tokens: Tuple[int, ...] = (200001, 200008),
    ):
        from exllamav3 import Cache, CacheLayer_quant, Config, Generator, Job, Model, Tokenizer, GreedySampler
        from transformers import AutoTokenizer

        self.model_dir = Path(model_dir)
        self.max_context = align_exl3_context(max_context)
        self.kv_bits = validate_exl3_kv_bits(kv_bits)
        self.max_chunk_size = int(max_chunk_size)
        self.ngram_draft = max(0, int(ngram_draft))
        self.stop_tokens = stop_tokens
        self.cached_ids: List[int] = []
        self._Job = Job
        self._GreedySampler = GreedySampler

        config = Config.from_directory(str(self.model_dir))
        self.model = Model.from_config(config)
        self.exl_tokenizer = Tokenizer.from_config(config)
        self.hf_tokenizer = AutoTokenizer.from_pretrained(str(self.model_dir), local_files_only=True)

        # ExLlamaV3 requires constructing Cache BEFORE calling model.load().
        self.cache = Cache(
            self.model,
            max_num_tokens=self.max_context,
            max_batch_size=1,
            max_history=self.ngram_draft,
            layer_type=CacheLayer_quant,
            k_bits=self.kv_bits,
            v_bits=self.kv_bits,
        )
        self.model.load(progressbar=False, max_chunk_size=self.max_chunk_size)
        torch.cuda.synchronize()

        gen_opts: Dict[str, Any] = {}
        if self.ngram_draft > 0:
            gen_opts["ngram_match_min"] = 2
            gen_opts["num_draft_tokens"] = self.ngram_draft
        self.generator = Generator(
            model=self.model,
            cache=self.cache,
            tokenizer=self.exl_tokenizer,
            max_batch_size=1,
            max_chunk_size=self.max_chunk_size,
            **gen_opts,
        )

    @torch.inference_mode()
    def generate_stream(
        self,
        messages: List[Dict[str, Any]],
        max_tokens: int = 256,
        reasoning_effort: str = "low",
        tools: Optional[List[Dict[str, Any]]] = None,
        response_format: Optional[Dict[str, Any]] = None,
    ) -> Iterator[Dict[str, Any]]:
        norm_messages = normalize_messages_for_template(messages)
        template_kwargs: Dict[str, Any] = {
            "tokenize": True,
            "return_dict": False,
            "reasoning_effort": reasoning_effort,
            "add_generation_prompt": True,
        }
        if tools is not None:
            template_kwargs["tools"] = tools
        if response_format is not None:
            template_kwargs["response_format"] = response_format

        prompt_ids = self.hf_tokenizer.apply_chat_template(norm_messages, **template_kwargs)
        if len(prompt_ids) >= self.max_context:
            raise ValueError(f"Prompt ({len(prompt_ids)} tokens) exceeds max_context ({self.max_context})")
        count = min(int(max_tokens), self.max_context - len(prompt_ids))

        job = self._Job(
            input_ids=torch.tensor([prompt_ids], dtype=torch.long),
            max_new_tokens=count,
            sampler=self._GreedySampler(),
            stop_conditions=list(self.stop_tokens),
            decode_special_tokens=True,
        )

        t_start = time.perf_counter()
        t_first: Optional[float] = None
        gen_ids: List[int] = []
        eos_reason: Optional[str] = None

        self.generator.enqueue(job)
        while self.generator.num_remaining_jobs():
            for res in self.generator.iterate():
                stage = res.get("stage")
                if stage == "streaming":
                    if t_first is None:
                        t_first = time.perf_counter()
                    tok_t = res.get("token_ids")
                    tok_id: Optional[int] = None
                    if tok_t is not None and tok_t.numel() > 0:
                        tok_id = int(tok_t.flatten()[-1].item())
                        gen_ids.append(tok_id)
                    if res.get("eos"):
                        eos_reason = str(res.get("eos_reason") or "stop")
                    delta_text = res.get("text", "")
                    if delta_text:
                        yield {
                            "delta_text": delta_text,
                            "token_id": tok_id,
                            "finish_reason": None,
                        }

        torch.cuda.synchronize()
        t_end = time.perf_counter()
        ttft_ms = ((t_first or t_end) - t_start) * 1000.0
        dec_s = max(t_end - (t_first or t_end), 1e-6)
        n_gen = len(gen_ids)
        finish_reason = "stop" if (eos_reason == "stop_token" or n_gen < count) else "length"
        self.cached_ids = list(prompt_ids) + gen_ids

        stats = {
            "prefix_hit": False,
            "cached_tokens": 0,
            "prompt_tokens": len(prompt_ids),
            "prefill_tokens": len(prompt_ids),
            "completion_tokens": n_gen,
            "ttft_ms": round(ttft_ms, 2),
            "decode_tok_s": round(max(0, n_gen - 1) / dec_s, 2),
            "peak_alloc_gb": round(torch.cuda.max_memory_allocated() / 1e9, 3) if torch.cuda.is_available() else 0.0,
        }
        yield {
            "delta_text": "",
            "token_id": None,
            "finish_reason": finish_reason,
            "stats": stats,
        }
