import numpy as np

from ragverifier.robustness import (
    auroc_draws,
    balanced_accuracy_draws,
    novelty,
    opens_with_pronoun,
    stratified_draws,
    wilson,
)


def test_wilson_interval_is_wide_for_five_sentences() -> None:
    low, high = wilson(4, 5)
    assert 0.3 < low < 0.4 and high > 0.95  # 0.80 recall on n=5 is compatible with ~0.38-0.96
    assert wilson(0, 0) == (None, None)


def test_bootstrap_draws_keep_class_sizes_and_match_point_estimates() -> None:
    unsupported = np.array([True, True, False, False])
    index, positives = stratified_draws(unsupported, draws=50, seed=1)
    assert positives == 2 and index.shape == (50, 4)
    assert unsupported[index[:, :2]].all() and not unsupported[index[:, 2:]].any()
    identity = np.array([[0, 1, 2, 3]])
    scores = np.array([0.9, 0.35, 0.4, 0.1])
    assert auroc_draws(scores, identity, 2)[0] == 0.75
    predicted = np.array([True, False, False, False])
    assert balanced_accuracy_draws(predicted, identity, 2)[0] == 0.75


def test_novelty_and_pronoun_opening() -> None:
    assert abs(novelty("Paris hosted the summit", "The summit was in Paris") - 1 / 3) < 1e-9  # "hosted" is new
    assert novelty("the and of", "anything") == 0.0
    assert opens_with_pronoun("It was founded in 1990.")
    assert opens_with_pronoun("2. They also sell shoes.")
    assert not opens_with_pronoun("Italy was founded in 1861.")


def test_holm_adjustment_is_monotone_and_capped() -> None:
    from ragverifier.robustness import bootstrap_p, holm

    adjusted = holm({"a": 0.01, "b": 0.04, "c": 0.03})
    assert adjusted == {"a": 0.03, "c": 0.06, "b": 0.06}  # 3*0.01, 2*0.03, max(1*0.04, 0.06)
    assert holm({"a": 0.9, "b": 0.8}) == {"b": 1.0, "a": 1.0}
    assert bootstrap_p(np.array([0.1] * 99)) < 0.05  # every draw favours the best
    assert bootstrap_p(np.array([-0.1, 0.1] * 50)) == 1.0


def test_latex_escaping_keeps_dagger() -> None:
    from ragverifier.paper import _tex

    assert _tex("LettuceDetect v2 \u2020") == r"LettuceDetect v2 $^\dagger$"
    assert _tex("95% CI & n_1") == r"95\% CI \& n\_1"


def test_ensembles_are_fitted_on_validation_and_combine_complementary_verifiers() -> None:
    from ragverifier.ensemble import fit_ensembles

    rng = np.random.default_rng(0)

    def make(n: int) -> tuple[dict[str, np.ndarray], np.ndarray]:
        y = np.array([True] * n + [False] * n)
        noise = lambda: rng.normal(0, 1, 2 * n)  # noqa: E731
        signal = y.astype(float)
        sig = lambda x: 1 / (1 + np.exp(-x))  # noqa: E731
        return {"factcg": sig(signal + noise()), "deberta_long_nli": sig(signal + noise()),
                "hhem": sig(0.3 * signal + noise())}, y

    val, y_val = make(300)
    test, y_test = make(300)
    fitted = fit_ensembles({"ragtruth_validation": val, "ragtruth_test": test},
                           {"ragtruth_validation": y_val, "ragtruth_test": y_test})
    assert set(fitted["top3"]) == {"factcg", "deberta_long_nli", "hhem"}
    from sklearn.metrics import roc_auc_score

    single = roc_auc_score(y_test, fitted["methods"]["best_single"]("ragtruth_test"))
    combined = roc_auc_score(y_test, fitted["methods"]["stacked"]("ragtruth_test"))
    assert combined > single  # two independent noisy views beat one


def test_ensemble_gains_are_holm_corrected_over_every_comparison() -> None:
    from ragverifier.paper_layout import ensemble_gains

    def method(difference: float, p: float) -> dict:
        return {"auroc_gain_vs_best_single": {"difference": difference, "ci": [difference - 0.01, difference + 0.01], "p": p}}

    ensembles = {"sets": {
        "a": {"methods": {"best_single": {}, "stacked": method(0.03, 0.001), "top3": method(0.02, 0.03)}},
        "b": {"methods": {"best_single": {}, "stacked": method(-0.03, 0.001), "top3": method(0.01, 0.04)}},
    }}
    gains = ensemble_gains(ensembles)
    assert set(gains) == {("a", "stacked"), ("a", "top3"), ("b", "stacked"), ("b", "top3")}
    assert gains[("a", "stacked")]["significant"]  # 4 x 0.001 < 0.05
    assert not gains[("a", "top3")]["significant"]  # raw p 0.03, but Holm: 2 x 0.03 = 0.06
    assert not gains[("b", "stacked")]["significant"]  # significant, but a loss


def test_judge_pairs_report_paired_difference_distinct_scores_and_holm() -> None:
    from ragverifier.robustness import _intervals, _judge_pairs

    rng = np.random.default_rng(0)
    unsupported = np.array([True] * 50 + [False] * 50)
    coarse = np.where(unsupported, rng.choice([0.0, 0.5, 1.0], 100, p=[0.4, 0.2, 0.4]),
                      rng.choice([0.0, 0.5, 1.0], 100, p=[0.6, 0.2, 0.2]))
    fine = unsupported * 0.3 + rng.random(100)
    entries = {name: {"ids": np.arange(100), "unsupported": unsupported, "score": score, "predicted": score >= 0.5}
               for name, score in (("llm_judge", coarse), ("llm_judge_logprob", fine))}
    block = _intervals(entries, 200, 0, set())
    distinct = {"ragtruth_test": {name: len(np.unique(e["score"])) for name, e in entries.items()}}
    (pair,) = _judge_pairs({"ragtruth_test": block}, distinct)
    rows = block["rows"]
    assert pair["first"] == "llm_judge" and pair["second"] == "llm_judge_logprob"
    assert pair["distinct_scores"] == {"llm_judge": 3, "llm_judge_logprob": 100}
    assert np.isclose(pair["auroc"]["difference"], rows["llm_judge_logprob"]["auroc"] - rows["llm_judge"]["auroc"])
    low, high = pair["auroc"]["difference_ci"]
    assert low <= high and pair["auroc"]["p_holm"] == pair["auroc"]["p"]  # one comparison: Holm = raw
