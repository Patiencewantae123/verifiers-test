import time
from typing import Any

from .llm import CachedChatClient
from .schema import Example
from .verifiers import LOCAL_KINDS, ScoreCache, score_local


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
    return scores, {
        "computed_sentences": len(examples),
        "elapsed_seconds": elapsed,
        "sentences_per_second": len(examples) / elapsed if examples and elapsed else None,
    }
