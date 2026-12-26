"""Lossless Prompt-Lookup (N-gram) Speculative Decoding for greedy generation.

Zero extra VRAM overhead: proposes draft continuations by matching recent n-grams
in the prompt + generated history, then verifies all (draft_k + 1) tokens in a single
forward pass. Guarantees exact token-for-token parity with standard greedy decoding.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Tuple

import torch


@dataclass
class SpeculativeStats:
    total_tokens: int = 0
    steps: int = 0
    proposed_draft_tokens: int = 0
    accepted_draft_tokens: int = 0
    prefill_s: float = 0.0
    decode_s: float = 0.0

    @property
    def acceptance_rate(self) -> float:
        if self.proposed_draft_tokens == 0:
            return 0.0
        return self.accepted_draft_tokens / self.proposed_draft_tokens

    @property
    def avg_tokens_per_step(self) -> float:
        if self.steps == 0:
            return 0.0
        return self.total_tokens / self.steps


class PromptLookupDrafter:
    """Find the most recent exact suffix match in history and propose the next draft_k tokens."""

    def __init__(self, ngram_max: int = 4, ngram_min: int = 2, draft_k: int = 5, max_search: int = 4096):
        self.ngram_max = int(ngram_max)
        self.ngram_min = int(ngram_min)
        self.draft_k = int(draft_k)
        self.max_search = int(max_search)

    def propose(self, history: List[int]) -> List[int]:
        n = len(history)
        if n < self.ngram_min + 1 or self.draft_k <= 0:
            return []
        search_start = max(0, n - self.max_search)
        for ng in range(min(self.ngram_max, n - 1), self.ngram_min - 1, -1):
            needle = history[n - ng : n]
            # Search backwards from n - ng - 1 so we find the most recent occurrence
            for pos in range(n - ng - 1, search_start - 1, -1):
                if history[pos : pos + ng] == needle:
                    cand_start = pos + ng
                    cand_end = min(cand_start + self.draft_k, n - 1)
                    if cand_end > cand_start:
                        return history[cand_start:cand_end]
        return []


@torch.inference_mode()
def speculative_generate(
    stream,
    ids: torch.Tensor,
    count: int,
    chunk: int = 512,
    *,
    draft_k: int = 5,
    ngram_max: int = 4,
    stop_tokens: Tuple[int, ...] = (200001, 200008),
) -> Tuple[List[int], SpeculativeStats]:
    """Run exact greedy speculative decoding using PromptLookupDrafter.

    Requires `stream._step(token_ids, return_all_hidden=True)` to return shape [1, seq, hidden].
    """
    if count <= 0:
        return [], SpeculativeStats()

    drafter = PromptLookupDrafter(ngram_max=ngram_max, draft_k=draft_k)
    stats = SpeculativeStats()

    # Standard prefill
    h = None
    for x in ids.split(chunk, dim=1):
        h = stream.advance(x)
    assert h is not None

    history: List[int] = ids[0].tolist()
    generated: List[int] = []

    # First token directly from prefill hidden state
    first_tok = int(stream.head(h)[0, 0].argmax())
    if first_tok in stop_tokens:
        return generated, stats
    generated.append(first_tok)
    history.append(first_tok)
    stats.total_tokens = 1
    stats.steps = 1

    while len(generated) < count:
        remaining = count - len(generated)
        draft = drafter.propose(history)
        if draft:
            # Cap draft so we don't exceed budget or stream.end
            max_draft = min(len(draft), remaining - 1, stream.end - stream.at - 1)
            draft = draft[:max(0, max_draft)]

        last_tok = generated[-1]
        if not draft:
            # Single-token fallback
            h = stream._step(ids.new_tensor([[last_tok]]))
            next_tok = int(stream.head(h)[0, 0].argmax())
            stats.steps += 1
            if next_tok in stop_tokens:
                break
            generated.append(next_tok)
            history.append(next_tok)
            stats.total_tokens = len(generated)
            continue

        # Multi-token verification pass: [last_tok, d_0, ..., d_{k-1}]
        k = len(draft)
        anchor_at = stream.at
        anchor_local = stream._snapshot_local()
        anchor_pending = getattr(stream, "_pending_tail", None)

        verify_ids = ids.new_tensor([[last_tok] + draft])
        h_all = stream._step(verify_ids, return_all_hidden=True)  # [1, k+1, hidden]
        logits = stream.head(h_all)[0]  # [k+1, vocab]
        preds = logits.argmax(dim=-1).tolist()

        stats.steps += 1
        stats.proposed_draft_tokens += k

        accepted = 0
        stopped = False
        for j in range(k):
            if preds[j] == draft[j]:
                accepted += 1
                if draft[j] in stop_tokens:
                    stopped = True
                    break
                generated.append(draft[j])
                history.append(draft[j])
                if len(generated) >= count:
                    stopped = True
                    break
            else:
                # First mismatch: emit true greedy token and rewind cache to accepted prefix
                corr = preds[j]
                if corr in stop_tokens:
                    stopped = True
                    break
                generated.append(corr)
                history.append(corr)
                break
        else:
            # All k draft tokens matched! Also emit bonus token preds[k]
            bonus = preds[k]
            if bonus in stop_tokens or len(generated) >= count:
                stopped = True
            else:
                generated.append(bonus)
                history.append(bonus)

        stats.accepted_draft_tokens += accepted
        stats.total_tokens = len(generated)

        if stopped:
            break

        # Rewind stream to consume exactly (1 + accepted) tokens if we didn't accept all k
        # Note: if all k matched, stream.at is already at anchor_at + k + 1 and last emitted
        # token is bonus (which has not yet been fed into the model — next loop feeds it!).
        if accepted < k:
            stream.at = anchor_at
            stream.local_cache = list(anchor_local)
            if hasattr(stream, "_pending_tail"):
                stream._pending_tail = anchor_pending
            # Rebuild sliding-window local cache + commit global KV for [last_tok] + draft[:accepted]
            commit = [last_tok] + draft[:accepted]
            _ = stream._step(ids.new_tensor([commit]))

    return generated, stats


@torch.inference_mode()
def speculative_generate_graph(
    stream,
    ids: torch.Tensor,
    count: int,
    chunk: int = 512,
    *,
    draft_k: int = 5,
    ngram_max: int = 4,
    stop_tokens: Tuple[int, ...] = (200001, 200008),
) -> Tuple[List[int], SpeculativeStats]:
    """Lossless Prompt-Lookup speculative decode using dual static CUDA Graphs (B=1 & B=draft_k+1)."""
    import time
    from f4puli.cuda_graph import SpeculativeGraphRunner

    if count <= 0:
        return [], SpeculativeStats()

    drafter = PromptLookupDrafter(ngram_max=ngram_max, draft_k=draft_k)
    stats = SpeculativeStats()

    torch.cuda.synchronize()
    tp = time.perf_counter()
    h = None
    for x in ids.split(chunk, dim=1):
        h = stream.advance(x)
    assert h is not None
    torch.cuda.synchronize()
    stats.prefill_s = time.perf_counter() - tp

    history: List[int] = ids[0].tolist()
    generated: List[int] = []

    first_tok = int(stream.head(h)[0, 0].argmax())
    if first_tok in stop_tokens:
        return generated, stats
    generated.append(first_tok)
    history.append(first_tok)
    stats.total_tokens = 1
    stats.steps = 1

    if len(generated) >= count:
        return generated, stats

    runner = SpeculativeGraphRunner(stream, draft_k=draft_k, device="cuda")
    torch.cuda.synchronize()
    td = time.perf_counter()

    while len(generated) < count:
        remaining = count - len(generated)
        draft = drafter.propose(history)
        if draft:
            max_draft = min(len(draft), draft_k, remaining - 1, stream.end - stream.at - runner.batch_k)
            draft = draft[: max(0, max_draft)]

        last_tok = generated[-1]
        if not draft:
            next_tok = runner.step_1(last_tok, stream.at)
            stats.steps += 1
            if next_tok in stop_tokens:
                break
            generated.append(next_tok)
            history.append(next_tok)
            stats.total_tokens = len(generated)
            continue

        k = len(draft)
        anchor_at = stream.at
        preds = runner.step_k([last_tok] + draft, pos=anchor_at)

        stats.steps += 1
        stats.proposed_draft_tokens += k

        accepted = 0
        stopped = False
        for j in range(k):
            if preds[j] == draft[j]:
                accepted += 1
                if draft[j] in stop_tokens:
                    stopped = True
                    break
                generated.append(draft[j])
                history.append(draft[j])
                if len(generated) >= count:
                    stopped = True
                    break
            else:
                corr = preds[j]
                if corr in stop_tokens:
                    stopped = True
                    break
                generated.append(corr)
                history.append(corr)
                break
        else:
            bonus = preds[k]
            if bonus in stop_tokens or len(generated) >= count:
                stopped = True
            else:
                generated.append(bonus)
                history.append(bonus)

        stats.accepted_draft_tokens += accepted
        stats.total_tokens = len(generated)
        if stopped:
            break

        # Zero-recompute rollback: just restore ring slots if wrapped and rewind stream.at!
        runner.rollback_to(anchor_at + 1 + accepted, anchor_at)

    torch.cuda.synchronize()
    stats.decode_s = time.perf_counter() - td
    return generated, stats
