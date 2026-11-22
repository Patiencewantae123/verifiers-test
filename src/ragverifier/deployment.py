"""What the balanced-sample results mean for a deployed detector.

1. Natural prevalence. Every evaluation sample is class-balanced, but unsupported sentences are
   7.7% of RAGTruth test and 21.7% of FaithBench. Each class is a uniform random draw from its
   class, so weighting every supported sentence by ((1 - pi) / pi) * (n_unsupported / n_supported)
   gives precision and the precision-recall curve at the set's natural rate pi.
2. Threshold transfer. Balanced accuracy uses one threshold, tuned on RAGTruth validation. A
   threshold tuned inside each test set by two-fold cross-fitting (never on the sentences it is
   scored on) shows how much of a balanced-accuracy drop is the threshold rather than the ranking.
3. Rank transfer. Whether the in-domain leaderboard predicts the leaderboard elsewhere: Kendall's
   tau between fair verifiers' AUROC on RAGTruth and on each other set. Its interval (bias-corrected)
   comes from the sentence bootstrap draws behind the AUROC intervals; the noise ceiling is the tau
   between two bootstrap replicates of the target set, i.e. the agreement expected between two
   independent samples of that set, where nothing but sampling differs.
"""
from typing import Any

import numpy as np

SOURCE = "ragtruth_test"
PREVALENCE_SETS = ("ragtruth_test", "faithbench")  # HaluEval is ~50% unsupported by construction
CROSS_FIT_REPEATS = 25


def supported_weight(prevalence: float, positives: int, negatives: int) -> float:
    """Weight of one supported sentence so that the weighted sample has the natural prevalence."""
    return (1 - prevalence) / prevalence * positives / negatives


def weighted_average_precision(scores: np.ndarray, unsupported: np.ndarray, weight: float) -> float:
    """Average precision (step-wise, as scikit-learn computes it) with supported sentences weighted."""
    order = np.argsort(-scores, kind="mergesort")
    scores, unsupported = scores[order], unsupported[order]
    tp = np.cumsum(unsupported.astype(float))
    fp = np.cumsum((~unsupported).astype(float)) * weight
    last = np.r_[np.flatnonzero(np.diff(scores)), len(scores) - 1]  # end of each run of tied scores
    tp, fp = tp[last], fp[last]
    precision = tp / (tp + fp)
    recall = tp / tp[-1]
    return float(np.sum(np.diff(np.r_[0.0, recall]) * precision))


def precision_at(tpr: np.ndarray, fpr: np.ndarray, prevalence: float) -> np.ndarray:
    flagged = prevalence * tpr + (1 - prevalence) * fpr
    return np.divide(prevalence * tpr, flagged, out=np.full_like(flagged, np.nan, dtype=float), where=flagged > 0)


def _interval(values: np.ndarray) -> list[float]:
    values = values[~np.isnan(values)]
    return [float(v) for v in np.percentile(values, [2.5, 97.5])] if len(values) else [None, None]


def natural_prevalence(entries: dict[str, dict[str, np.ndarray]], prevalence: float, index: np.ndarray,
                       positives: int) -> dict[str, dict[str, Any]]:
    """Per verifier: AUPRC, precision, recall and F1 at the natural rate, with bootstrap intervals."""
    unsupported = next(iter(entries.values()))["unsupported"]
    negatives = len(unsupported) - positives
    weight = supported_weight(prevalence, positives, negatives)
    drawn_labels = np.zeros(index.shape[1], dtype=bool)
    drawn_labels[:positives] = True  # stratified draws put the unsupported columns first
    out = {}
    for name, entry in entries.items():
        score, predicted = entry["score"], entry["predicted"]
        tpr, fpr = predicted[unsupported].mean(), predicted[~unsupported].mean()
        picked = predicted[index]
        tpr_draws, fpr_draws = picked[:, :positives].mean(axis=1), picked[:, positives:].mean(axis=1)
        precision = float(precision_at(np.array([tpr]), np.array([fpr]), prevalence)[0])
        precision_draws = precision_at(tpr_draws, fpr_draws, prevalence)
        ap_draws = np.array([weighted_average_precision(score[row], drawn_labels, weight) for row in index])
        f1 = 2 * precision * tpr / (precision + tpr) if precision + tpr > 0 else 0.0
        out[name] = {
            "auprc": weighted_average_precision(score, unsupported, weight), "auprc_ci": _interval(ap_draws),
            "precision": precision, "precision_ci": _interval(precision_draws),
            "recall": float(tpr), "false_positive_rate": float(fpr), "f1": float(f1),
            # Flags raised per 100 sentences, and how many of them are false alarms.
            "flagged_per_100": float(100 * (prevalence * tpr + (1 - prevalence) * fpr)),
            "false_alarms_per_100": float(100 * (1 - prevalence) * fpr),
        }
    return out


def _grid_balanced_accuracy(scores: np.ndarray, unsupported: np.ndarray, thresholds: np.ndarray) -> np.ndarray:
    flagged = scores[None, :] >= thresholds[:, None]
    return (flagged[:, unsupported].mean(axis=1) + 1 - flagged[:, ~unsupported].mean(axis=1)) / 2


def tune_threshold(scores: np.ndarray, unsupported: np.ndarray, candidates: int) -> float:
    """metrics.choose_threshold, vectorised: the first grid point with the highest balanced accuracy."""
    low, high = float(scores.min()), float(scores.max())
    if np.isclose(low, high):
        return low
    grid = low + (high - low) * np.arange(candidates) / max(1, candidates - 1)
    return float(grid[int(np.argmax(_grid_balanced_accuracy(scores, unsupported, grid)))])


def balanced_accuracy(scores: np.ndarray, unsupported: np.ndarray, threshold: float) -> float:
    return float(_grid_balanced_accuracy(scores, unsupported, np.array([threshold]))[0])


def cross_fitted_balanced_accuracy(scores: np.ndarray, unsupported: np.ndarray, candidates: int,
                                   seed: int, repeats: int = CROSS_FIT_REPEATS) -> float:
    """Balanced accuracy with a threshold tuned in the same set, on the other half (stratified two-fold),
    averaged over both halves and `repeats` random splits."""
    rng = np.random.default_rng(seed)
    positive, negative = np.flatnonzero(unsupported), np.flatnonzero(~unsupported)
    values = []
    for _ in range(repeats):
        p, n = rng.permutation(positive), rng.permutation(negative)
        halves = [np.r_[p[: len(p) // 2], n[: len(n) // 2]], np.r_[p[len(p) // 2:], n[len(n) // 2:]]]
        for tune, test in (halves, halves[::-1]):
            threshold = tune_threshold(scores[tune], unsupported[tune], candidates)
            values.append(balanced_accuracy(scores[test], unsupported[test], threshold))
    return float(np.mean(values))


def threshold_transfer(entries: dict[str, dict[str, np.ndarray]], candidates: int, seed: int) -> dict[str, Any]:
    out = {}
    for offset, (name, entry) in enumerate(sorted(entries.items())):
        unsupported, score, predicted = entry["unsupported"], entry["score"], entry["predicted"]
        # The run's own flags, made with the threshold tuned on RAGTruth validation.
        transferred = float((predicted[unsupported].mean() + 1 - predicted[~unsupported].mean()) / 2)
        in_set = cross_fitted_balanced_accuracy(score, unsupported, candidates, seed + offset)
        out[name] = {"transferred": transferred, "in_set": in_set, "loss": in_set - transferred}
    return out


def bias_corrected_interval(draws: np.ndarray, point: float) -> list[float]:
    """Bias-corrected percentile bootstrap interval (Efron's BC).

    Kendall's tau between two resampled rankings is pulled towards 0 by the extra resampling noise,
    so the plain percentile interval sits below the estimate; BC re-centres it on the estimate."""
    from scipy.stats import norm

    below = float(np.mean(draws < point) + 0.5 * np.mean(draws == point))
    if not 0 < below < 1:
        return _interval(draws)
    shift = 2 * norm.ppf(below)
    low, high = norm.cdf(shift + norm.ppf([0.025, 0.975]))
    return [float(v) for v in np.percentile(draws, [100 * low, 100 * high])]


def _tau(x: np.ndarray, y: np.ndarray) -> float:
    from scipy.stats import kendalltau

    return float(kendalltau(x, y).statistic)


def rank_transfer(source: dict[str, Any], target: dict[str, Any], names: list[str], top: int = 5) -> dict[str, Any]:
    """Kendall's tau between AUROC on the source set and on the target set over `names`.

    `source` and `target` are robustness interval blocks that still hold their `_draws`."""
    x = np.array([source["rows"][n]["auroc"] for n in names])
    y = np.array([target["rows"][n]["auroc"] for n in names])
    xs = np.stack([source["_draws"]["auroc"][n] for n in names], axis=1)  # draws x verifiers
    ys = np.stack([target["_draws"]["auroc"][n] for n in names], axis=1)
    draws = len(xs)
    taus = np.array([_tau(xs[d], ys[d]) for d in range(draws)])
    ceiling = np.array([_tau(ys[d], ys[(d + 1) % draws]) for d in range(draws)])
    source_rank = [names[i] for i in np.argsort(-x, kind="stable")]
    target_rank = [names[i] for i in np.argsort(-y, kind="stable")]
    return {
        "verifiers": len(names), "tau": _tau(x, y), "tau_ci": bias_corrected_interval(taus, _tau(x, y)),
        "noise_ceiling": float(np.median(ceiling)), "noise_ceiling_ci": _interval(ceiling),
        "source_best": source_rank[0], "source_best_rank_on_target": target_rank.index(source_rank[0]) + 1,
        "target_best": target_rank[0], "target_best_rank_on_source": source_rank.index(target_rank[0]) + 1,
        f"top{top}_overlap": len(set(source_rank[:top]) & set(target_rank[:top])), "top": top,
    }


def analyse(predictions: dict[str, dict[str, dict[str, np.ndarray]]], intervals: dict[str, Any],
            result: dict[str, Any], fair: list[str], candidates: int, draws: int, seed: int) -> dict[str, Any]:
    """`intervals` are robustness interval blocks that still hold their `_draws`."""
    from .robustness import stratified_draws

    out: dict[str, Any] = {"prevalence": {}, "threshold_transfer": {}, "rank_transfer": {}}
    for offset, (dataset, entries) in enumerate(sorted(predictions.items())):
        info = result.get("datasets", {}).get(dataset, {})
        if dataset in PREVALENCE_SETS and info.get("full_sentences"):
            prevalence = info["full_unsupported"] / info["full_sentences"]
            unsupported = next(iter(entries.values()))["unsupported"]
            index, positives = stratified_draws(unsupported, draws, seed + 100 + offset)
            out["prevalence"][dataset] = {"prevalence": prevalence,
                                          "verifiers": natural_prevalence(entries, prevalence, index, positives)}
        out["threshold_transfer"][dataset] = threshold_transfer(entries, candidates, seed + 200 + offset)
    if SOURCE in intervals:
        for dataset, block in intervals.items():
            names = [n for n in fair if n in block["rows"] and n in intervals[SOURCE]["rows"]]
            if dataset != SOURCE and len(names) >= 6:
                out["rank_transfer"][dataset] = rank_transfer(intervals[SOURCE], block, names)
    return out
