import numpy as np
from sklearn.metrics import average_precision_score

from ragverifier.deployment import (
    balanced_accuracy,
    cross_fitted_balanced_accuracy,
    natural_prevalence,
    precision_at,
    supported_weight,
    tune_threshold,
    weighted_average_precision,
)
from ragverifier.metrics import choose_threshold
from ragverifier.robustness import stratified_draws


def _sample(seed: int = 0, n: int = 300, ties: bool = False) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    unsupported = np.r_[np.ones(n // 2, bool), np.zeros(n - n // 2, bool)]
    scores = rng.normal(unsupported * 0.8, 1.0)
    return (np.round(scores, 1) if ties else scores), unsupported


def test_weighted_average_precision_matches_scikit_learn_with_and_without_ties() -> None:
    for ties in (False, True):
        scores, unsupported = _sample(ties=ties)
        weight = supported_weight(0.077, int(unsupported.sum()), int((~unsupported).sum()))
        expected = average_precision_score(unsupported, scores,
                                           sample_weight=np.where(unsupported, 1.0, weight))
        assert np.isclose(weighted_average_precision(scores, unsupported, weight), expected)


def test_natural_rate_precision_equals_a_sample_with_the_natural_mix() -> None:
    # 1 unsupported : 9 supported. Replicating each supported sentence 9 times gives the same precision.
    scores, unsupported = _sample(1, n=200)
    predicted = scores >= 0.4
    tpr, fpr = predicted[unsupported].mean(), predicted[~unsupported].mean()
    replicated = np.r_[predicted[unsupported], np.repeat(predicted[~unsupported], 9)]
    labels = np.r_[np.ones(unsupported.sum(), bool), np.zeros(9 * (~unsupported).sum(), bool)]
    direct = (replicated & labels).sum() / replicated.sum()
    assert np.isclose(precision_at(np.array([tpr]), np.array([fpr]), 0.1)[0], direct)
    weight = supported_weight(0.1, int(unsupported.sum()), int((~unsupported).sum()))
    assert np.isclose(weight, 9.0)


def test_natural_prevalence_reports_low_precision_for_rare_errors() -> None:
    scores, unsupported = _sample(2)
    entries = {"v": {"score": scores, "unsupported": unsupported, "predicted": scores >= 0.4}}
    index, positives = stratified_draws(unsupported, 200, 3)
    rare = natural_prevalence(entries, 0.077, index, positives)["v"]
    balanced = natural_prevalence(entries, 0.5, index, positives)["v"]
    assert rare["precision"] < balanced["precision"] and rare["auprc"] < balanced["auprc"]
    assert rare["auprc_ci"][0] <= rare["auprc"] <= rare["auprc_ci"][1]
    assert np.isclose(rare["recall"], balanced["recall"])  # recall does not depend on prevalence


def test_tuned_threshold_matches_the_pipeline_choice() -> None:
    scores, unsupported = _sample(4)
    expected = choose_threshold(list(unsupported), list(scores), 101)
    assert np.isclose(tune_threshold(scores, unsupported, 101), expected)
    assert np.isclose(balanced_accuracy(scores, unsupported, expected),
                      ((scores >= expected)[unsupported].mean() + (scores < expected)[~unsupported].mean()) / 2)


def test_cross_fitted_threshold_is_not_better_than_tuning_on_the_test_sentences() -> None:
    scores, unsupported = _sample(5)
    in_sample = balanced_accuracy(scores, unsupported, tune_threshold(scores, unsupported, 101))
    assert cross_fitted_balanced_accuracy(scores, unsupported, 101, seed=0) <= in_sample


def test_rank_transfer_is_high_for_identical_rankings_and_centres_its_interval() -> None:
    from ragverifier.deployment import bias_corrected_interval, rank_transfer
    from ragverifier.robustness import auroc_draws

    rng = np.random.default_rng(6)
    unsupported = np.r_[np.ones(200, bool), np.zeros(200, bool)]
    names = [f"v{i}" for i in range(8)]
    blocks = []
    for seed in (7, 8):  # two "sets" where verifier i separates the classes by 0.15 * i
        index, positives = stratified_draws(unsupported, 300, seed)
        rows, draws = {}, {}
        for i, name in enumerate(names):
            score = rng.normal(unsupported * 0.15 * i, 1.0)
            draws[name] = auroc_draws(score, index, positives)
            full = np.r_[np.flatnonzero(unsupported), np.flatnonzero(~unsupported)][None, :]
            rows[name] = {"auroc": float(auroc_draws(score, full, positives)[0])}
        blocks.append({"rows": rows, "_draws": {"auroc": draws}})
    out = rank_transfer(blocks[0], blocks[1], names)
    assert out["tau"] > 0.6 and out["source_best"] == "v7"
    assert out["tau_ci"][0] <= out["tau"] <= out["tau_ci"][1]
    skewed = np.linspace(0.0, 0.6, 1000)  # draws mostly below the estimate 0.55
    low, high = bias_corrected_interval(skewed, 0.55)
    assert low > np.percentile(skewed, 2.5) and high > np.percentile(skewed, 97.5)
