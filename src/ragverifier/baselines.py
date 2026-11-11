import time
from typing import Any

from .llm import CachedChatClient
from .schema import Example


# Loaded scorers, reused across validation and every test set within a run.
_SCORERS: dict[str, Any] = {}


def _device(value: str) -> str:
    if value != "auto":
        return value
    import torch

    return "cuda:0" if torch.cuda.is_available() else "cpu"


def score_examples(
    name: str,
    examples: list[Example],
    config: dict[str, Any],
    llm: CachedChatClient | None,
) -> tuple[list[float], dict[str, Any]]:
    started = time.perf_counter()
    if name == "alignscore":
        from alignscore import AlignScore

        model_config = config["baselines"][name]
        checkpoint = model_config.get("checkpoint")
        if not checkpoint:
            raise RuntimeError(
                "AlignScore requires the checkpoint path published by its repository; "
                "set baselines.alignscore.checkpoint in the experiment config."
            )
        if name not in _SCORERS:
            _SCORERS[name] = AlignScore(
                model=model_config["backbone"],
                batch_size=8,
                device=_device(model_config["device"]),
                ckpt_path=checkpoint,
                evaluation_mode=model_config["evaluation_mode"],
            )
        scorer = _SCORERS[name]
        support_scores = scorer.score(
            contexts=[item.context for item in examples],
            claims=[item.sentence for item in examples],
        )
        scores = [1.0 - float(value) for value in support_scores]
    elif name == "minicheck":
        from minicheck.minicheck import MiniCheck

        model_config = config["baselines"][name]
        if name not in _SCORERS:
            _SCORERS[name] = MiniCheck(
                model_name=model_config["model_name"],
                cache_dir=model_config["cache_dir"],
            )
        scorer = _SCORERS[name]
        _, support_scores, _, _ = scorer.score(
            docs=[item.context for item in examples],
            claims=[item.sentence for item in examples],
        )
        scores = [1.0 - float(value) for value in support_scores]
    elif name == "selfcheckgpt":
        raise RuntimeError(
            "SelfCheckGPT expects multiple independently sampled generations for the "
            "same answer (passage plus sampled_passages); this benchmark supplies "
            "retrieved evidence, not sampled generations. Applying it would change "
            "the task, so no comparable grounding score is reported."
        )
    elif name == "llm_judge":
        if llm is None:
            raise RuntimeError("LLM judge client was not configured.")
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
    else:
        raise ValueError(f"Unknown verifier: {name}")
    return scores, {
        "elapsed_seconds": time.perf_counter() - started,
        "sentences_per_second": len(examples) / max(time.perf_counter() - started, 1e-12),
    }
