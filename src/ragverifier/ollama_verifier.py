"""Bespoke-MiniCheck-7B served by a local Ollama server (quantized, CPU-friendly).

Follows the MiniCheck reference inference for Bespoke-MiniCheck-7B
(github.com/Liyan06/MiniCheck, minicheck/inference.py): the system prompt below, a
"Document: ...\\nClaim: ..." user turn, one generated token, and support =
P(Yes) / (P(Yes) + P(No)) from the first token's top log-probabilities. Every sampled
context fits in one 8k-token window, so no chunking is needed.

The same protocol scores any Ollama chat model (`llm_judge_logprob` runs Llama-3.1-8B with it,
adding only a one-word-answer line), so a general LLM and the fact-checking fine-tune are
compared on the same prompt and scoring.
"""

import json
import math
import time
import urllib.error
import urllib.request
from collections.abc import Sequence
from typing import Any

from .schema import Example
from .verifiers import ScoreCache, cache_identity

SYSTEM_PROMPT = (
    "Determine whether the provided claim is consistent with the corresponding document. "
    "Consistency in this context implies that all information presented in the claim is "
    "substantiated by the document. If not, it should be considered inconsistent. Please "
    "assess the claim's consistency with the document by responding with either \"Yes\" or \"No\"."
)


def support_from_top_logprobs(top: Sequence[dict[str, Any]]) -> float:
    """P(Yes) normalised over Yes/No; a token missing from the top list counts as zero."""
    mass = {"Yes": 0.0, "No": 0.0}
    for entry in top:
        token = str(entry.get("token", "")).strip()
        if token in mass:
            mass[token] += math.exp(float(entry["logprob"]))
    total = mass["Yes"] + mass["No"]
    if total == 0:
        raise RuntimeError(f"Neither Yes nor No among the top tokens: {[e.get('token') for e in top]}")
    return mass["Yes"] / total


def _support(settings: dict[str, Any], context: str, sentence: str) -> float:
    body = json.dumps({
        "model": settings["model"],
        "temperature": 0,
        "max_tokens": 1,
        "logprobs": True,
        "top_logprobs": int(settings.get("top_logprobs", 5)),
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            # A general chat model may open with "I"/"Since" on meta sentences ("Here is a summary
            # in 89 words:"); `prompt_suffix` asks it for one word. Bespoke uses neither setting.
            {"role": "user", "content": f"Document: {context}\nClaim: {sentence}{settings.get('prompt_suffix', '')}"},
        ],
    }).encode("utf-8")
    request = urllib.request.Request(
        f"{settings.get('base_url', 'http://localhost:11434/v1').rstrip('/')}/chat/completions",
        data=body, headers={"Content-Type": "application/json"}, method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=float(settings.get("timeout_seconds", 600))) as response:
            answer = json.loads(response.read().decode("utf-8"))
    except (urllib.error.URLError, TimeoutError) as error:
        raise RuntimeError(f"Ollama request failed ({settings['model']}): {error}") from error
    try:
        top = answer["choices"][0]["logprobs"]["content"][0]["top_logprobs"]
    except (KeyError, IndexError, TypeError) as error:
        raise RuntimeError("Ollama returned no log-probabilities; it needs logprobs support.") from error
    return support_from_top_logprobs(top)


def score_ollama_minicheck(
    name: str,
    settings: dict[str, Any],
    examples: Sequence[Example],
    cache: ScoreCache,
    label: str = "",
) -> tuple[list[float], dict[str, Any]]:
    """Unsupported scores (1 - support), cached one by one so an interrupted run resumes."""
    identity = cache_identity(settings)
    keys = [ScoreCache.item_key(example) for example in examples]
    cached = cache.get(identity, keys)
    todo = [(key, example) for key, example in zip(keys, examples, strict=True) if key not in cached]
    # Sentences sharing a document run back to back, so Ollama reuses the cached document prefix
    # instead of re-reading it (temperature 0, so the order does not change the scores).
    todo.sort(key=lambda pair: pair[1].context)
    started = last = time.perf_counter()
    for done, (key, example) in enumerate(todo, start=1):
        if key in cached:  # duplicate sentence within this set
            continue
        cached[key] = 1.0 - _support(settings, example.context, example.sentence)
        cache.put(identity, {key: cached[key]})
        now = time.perf_counter()
        if now - last >= 60 or done == len(todo):
            rate = done / max(now - started, 1e-9)
            print(f"  [{name}] {label} {done:,}/{len(todo):,} sentences, {rate:.2f}/s, "
                  f"~{(len(todo) - done) / max(rate, 1e-9) / 60:.0f} min left", flush=True)
            last = now
    elapsed = time.perf_counter() - started
    if todo and elapsed:
        cache.put_speed(identity, label, len(todo) / elapsed, len(todo))
    speed = cache.get_speed(identity, label)
    return [cached[key] for key in keys], {
        "computed_sentences": len(todo),
        "elapsed_seconds": elapsed,
        "sentences_per_second": speed[0] if speed else None,
    }
