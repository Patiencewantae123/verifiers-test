import math
from bisect import bisect_left
from collections.abc import Sequence
from typing import Any

from sklearn.metrics import balanced_accuracy_score, roc_auc_score

from .schema import REPORT_TYPES, Example


def choose_threshold(labels: Sequence[bool], scores: Sequence[float], candidates: int | None = None) -> float:
    """The threshold with the highest balanced accuracy (flag if score >= threshold).

    By default every distinct boundary between scores is tried, so no useful threshold can be
    missed. `candidates` restores the evenly spaced grid of the published runs (101).
    """
    if not labels or len(labels) != len(scores):
        raise ValueError("Threshold tuning requires equally sized, non-empty labels and scores.")
    if len(set(labels)) < 2:
        raise ValueError("Threshold tuning requires both supported and unsupported validation examples.")
    low, high = min(scores), max(scores)
    if math.isclose(low, high):
        return low
    if candidates is None:
        distinct = sorted(set(scores))
        thresholds = [low, *((a + b) / 2 for a, b in zip(distinct, distinct[1:], strict=False)), math.nextafter(high, math.inf)]
    else:
        thresholds = [low + (high - low) * index / max(1, candidates - 1) for index in range(candidates)]
    order = sorted(zip(scores, labels, strict=True))
    values = [score for score, _ in order]
    positives = [0]
    for _, label in order:
        positives.append(positives[-1] + bool(label))
    total_positive, total_negative = positives[-1], len(order) - positives[-1]

    def balanced(threshold: float) -> float:
        below = bisect_left(values, threshold)
        return (1 - positives[below] / total_positive + (below - positives[below]) / total_negative) / 2

    return max(thresholds, key=balanced)


def threshold_candidates(config: dict[str, Any]) -> int | None:
    """`validation.threshold_candidates`: null tries every score boundary, a number an even grid."""
    value = config["validation"].get("threshold_candidates")
    return None if value is None else int(value)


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
