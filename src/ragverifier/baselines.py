import time
from typing import Any

from .llm import CachedChatClient
from .schema import Example
from .verifiers import LOCAL_KINDS, ScoreCache, cache_identity, score_local


def score_examples(
    name: str,
    settings: dict[str, Any],
    examples: list[Example],
    llm: CachedChatClient | None,
    cache: ScoreCache,
    label: str = "",
) -> tuple[list[float], dict[str, Any]]:
    """Unsupported score per example (higher = more likely hallucinated) plus timing."""
    kind = settings["kind"]
    if kind in LOCAL_KINDS:
        return score_local(name, settings, examples, cache, label)
    if kind == "ollama_minicheck":
        from .ollama_verifier import score_ollama_minicheck

        return score_ollama_minicheck(name, settings, examples, cache, label)
    if kind == "incompatible":
        raise RuntimeError(settings.get("reason", f"{name} is not applicable to this task."))
    if kind != "api_judge":
        raise ValueError(f"Unknown verifier kind for {name}: {kind}")
    if llm is None:
        raise RuntimeError("LLM judge client was not configured.")
    started = time.perf_counter()
    fresh_before = llm.fresh_calls
    scores = []
    for item in examples:
        answer, _ = llm.complete_json(
            "Judge whether the sentence is supported by the passages. Return JSON "
            "with `unsupported_probability`, a number from 0 to 1. Do not use "
            "outside knowledge.",
            f"Passages:\n{item.context}\n\nSentence:\n{item.sentence}",
        )
        value = answer.get("unsupported_probability")
        if not isinstance(value, (int, float)) or not 0 <= value <= 1:
            raise RuntimeError(f"LLM judge returned invalid probability: {value!r}")
        scores.append(float(value))
    elapsed = time.perf_counter() - started
    # Speed counts only answers the server computed (cached answers return instantly) and is
    # kept in the score cache like the local verifiers', so a run rebuilt from cache reports it.
    fresh = llm.fresh_calls - fresh_before
    identity = cache_identity(settings)
    if fresh and elapsed:
        cache.put_speed(identity, label, fresh / elapsed, fresh)
    speed = cache.get_speed(identity, label)
    return scores, {
        "computed_sentences": fresh,
        "elapsed_seconds": elapsed,
        "sentences_per_second": speed[0] if speed else None,
    }
