import math
from collections.abc import Sequence
from typing import Any

from sklearn.metrics import balanced_accuracy_score, roc_auc_score

from .schema import REPORT_TYPES, Example


def choose_threshold(labels: Sequence[bool], scores: Sequence[float], candidates: int) -> float:
    if not labels or len(labels) != len(scores):
        raise ValueError("Threshold tuning requires equally sized, non-empty labels and scores.")
    if len(set(labels)) < 2:
        raise ValueError("Threshold tuning requires both supported and unsupported validation examples.")
    low, high = min(scores), max(scores)
    if math.isclose(low, high):
        return low
    thresholds = [low + (high - low) * index / max(1, candidates - 1) for index in range(candidates)]
    return max(
        thresholds,
        key=lambda threshold: balanced_accuracy_score(
            labels, [score >= threshold for score in scores]
        ),
    )


def compute_metrics(
    examples: Sequence[Example],
    scores: Sequence[float],
    threshold: float,
) -> dict[str, Any]:
    if len(examples) != len(scores) or not examples:
        raise ValueError("Metrics require one score per non-empty example list.")
    gold = [not item.supported for item in examples]
    predicted = [score >= threshold for score in scores]
    metrics: dict[str, Any] = {
        "balanced_accuracy": float(balanced_accuracy_score(gold, predicted)),
        # Threshold-free: separates "cannot rank" from "threshold did not transfer".
        "auroc": float(roc_auc_score(gold, scores)) if len(set(gold)) == 2 else None,
        "threshold": threshold,
        "n_examples": len(examples),
        "error_type_recall": {},
        "error_type_counts": {},
    }
    for error_type in REPORT_TYPES:
        indices = [
            index for index, item in enumerate(examples)
            if not item.supported and item.error_type == error_type
        ]
        metrics["error_type_counts"][error_type] = len(indices)
        metrics["error_type_recall"][error_type] = (
            sum(predicted[index] for index in indices) / len(indices) if indices else None
        )
    return metrics
