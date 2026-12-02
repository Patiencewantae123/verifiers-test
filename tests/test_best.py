from pathlib import Path

import numpy as np
import pytest
import yaml
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, roc_auc_score

from ragverifier.best import (
    NonNegativeLogistic,
    Part,
    crossfit,
    exam_sentences,
    matched_auroc,
    passage_key,
    passage_weights,
    weighted_auroc,
    weighted_balanced_accuracy,
)
from ragverifier.schema import Example


def _example(example_id: str, context: str, sentence: str = "A claim.", source_id: str = "") -> Example:
    return Example(example_id, "faithbench", "test", context, sentence, True, "SUPPORTED", source_id)


def test_passages_are_grouped_by_text_not_by_source_id() -> None:
    # FaithBench: two summaries (two source IDs) of one passage are one group.
    assert passage_key(_example("a", "Same  passage.", source_id="1:1")) == \
        passage_key(_example("b", "same passage.", source_id="1:2"))
    # QA: two questions about one passage are one group too.
    assert passage_key(_example("a", "Question: Who?\n\nThe passage.")) == \
        passage_key(_example("b", "Question: When?\n\nThe passage."))
    # A passage with several paragraphs is not cut at its first blank line.
    assert passage_key(_example("a", "First.\n\nShared end.")) != passage_key(_example("b", "Other.\n\nShared end."))


def test_exam_leaves_out_screening_sentences_and_their_exact_copies() -> None:
    screening = [_example("s1", "c1", "One."), _example("s2", "c2", "Two.")]
    confirm = [*screening, _example("copy", "c1", "One."), _example("new", "c1", "Three."),
               _example("same-text", "c3", "One.")]
    assert [example.example_id for example in exam_sentences(screening, confirm)] == ["new", "same-text"]


def test_non_negative_weights_match_plain_logistic_regression_when_no_weight_is_negative() -> None:
    rng = np.random.default_rng(0)
    y = rng.random(400) < 0.5
    x = np.column_stack([y + rng.normal(0, 1, 400), y + rng.normal(0, 2, 400)])
    ours = NonNegativeLogistic(0.1).fit(x, y)
    z = (x - x.mean(axis=0)) / x.std(axis=0)
    plain = LogisticRegression(C=0.1, max_iter=5000, tol=1e-8).fit(z, y)
    assert (plain.coef_[0] > 0).all()
    assert ours.weights == pytest.approx(plain.coef_[0], abs=1e-3)
    assert ours.bias == pytest.approx(plain.intercept_[0], abs=1e-3)
    # A verifier that points the wrong way gets weight 0, not a negative weight.
    flipped = NonNegativeLogistic(0.1).fit(np.column_stack([x, -x[:, 0]]), y)
    assert (flipped.weights >= 0).all() and flipped.weights[2] == 0


def test_crossfit_never_fits_on_the_fold_it_scores() -> None:
    class Recorder:
        def fit(self, x, y):
            self.seen = set(x[:, 0])
            return self

        def score(self, x):
            assert not self.seen & set(x[:, 0])  # column 0 holds the row's fold
            return x[:, 1]

    folds = np.array([0, 1, 2, 0, 1, 2])
    x = np.column_stack([folds, np.arange(6.0)])
    y = np.array([True, False] * 3)
    exam_folds = np.array([2, 0, 1])
    exam = np.column_stack([exam_folds, [10.0, 11.0, 12.0]])
    assert crossfit(Recorder, x, y, folds, exam, exam_folds).tolist() == [10, 11, 12]


def test_one_passage_is_always_in_one_fold() -> None:
    examples = [_example(str(k), f"passage {k % 7}", f"Sentence {k}.", source_id=str(k)) for k in range(70)]
    part = Part(examples, folds=5)
    for passage in set(part.passages):
        assert len(set(part.folds[part.passages == passage])) == 1


def test_weighted_measures_match_sklearn_with_ties_and_repeated_passages() -> None:
    rng = np.random.default_rng(1)
    y = rng.random(300) < 0.4
    scores = np.round(y * 0.5 + rng.normal(0, 1, 300), 1)  # rounded, so many ties
    passages = np.array([f"p{k % 40}" for k in range(300)])
    weights = passage_weights(passages, draws=20, seed=3)
    assert (weights[0] == 1).all()
    for passage in ("p0", "p7"):  # a passage's sentences are drawn together
        assert (weights[:, passages == passage] == weights[:, passages == passage][:, :1]).all()
    expected = [roc_auc_score(y, scores, sample_weight=row) for row in weights]
    assert weighted_auroc(scores, y, weights) == pytest.approx(expected)
    predicted = scores >= 0.3
    expected = [balanced_accuracy_score(y, predicted, sample_weight=row) for row in weights]
    assert weighted_balanced_accuracy(predicted, y, weights) == pytest.approx(expected)


def test_length_matching_removes_a_length_only_signal_and_keeps_a_real_one() -> None:
    rng = np.random.default_rng(2)
    y = np.r_[np.ones(300, bool), np.zeros(300, bool)]
    words = np.where(y, rng.integers(6, 16, 600), rng.integers(1, 11, 600))  # overlapping lengths
    one = np.ones((1, 600))
    assert weighted_auroc(words.astype(float), y, one)[0] > 0.85
    length_only, pairs = matched_auroc(words.astype(float), y, words, one, 0)
    assert length_only[0] == pytest.approx(0.5) and 0 < pairs < 300 * 300
    real, _ = matched_auroc(y + rng.normal(0, 0.3, 600), y, words, one, 0)
    assert real[0] > 0.95
    # Weighted draws equal repeating the sentences by their weights.
    weights = np.vstack([one, rng.integers(0, 3, (1, 600))]).astype(float)
    scores = rng.normal(0, 1, 600) + y
    values, _ = matched_auroc(scores, y, words, weights, 1)
    repeat = np.repeat(np.arange(600), weights[1].astype(int))
    repeated, _ = matched_auroc(scores[repeat], y[repeat], words[repeat], np.ones((1, len(repeat))), 1)
    assert values[1] == pytest.approx(repeated[0])


def test_protocol_keeps_ragtruth_trained_verifiers_off_their_own_training_split() -> None:
    root = Path(__file__).resolve().parents[1]
    protocol = yaml.safe_load((root / "configs" / "09_best.yaml").read_text(encoding="utf-8"))
    verifiers = yaml.safe_load((root / "configs" / "01_diagnose.yaml").read_text(encoding="utf-8"))["verifiers"]
    trained = {name for name, settings in verifiers.items() if settings.get("trained_on_ragtruth")}
    assert trained & set(protocol["system"]["verifiers"]) == {"lettucedetect_large", "lettucedetect_v2"}
    assert protocol["system"]["train_set"] == "ragtruth_test"  # validation comes from RAGTruth's train split
    assert not trained & set(protocol["fair_system"]["verifiers"])
    assert set(protocol["comparators"]["strongest_single"]) == set(protocol["exam_sets"])


def test_same_task_matching_removes_a_difference_between_tasks() -> None:
    # Every "qa" sentence scores above every "dialogue" one, whatever its label, and most unsupported
    # sentences are dialogue, so pairs that mix tasks make a good detector look bad.
    rng = np.random.default_rng(4)
    y = np.r_[np.ones(200, bool), np.zeros(200, bool)]
    task = np.where(np.r_[rng.random(200) < 0.9, rng.random(200) < 0.1], "dialogue", "qa")
    scores = np.where(task == "qa", 10.0, 0.0) + y + rng.normal(0, 0.2, 400)
    words, one = np.full(400, 5), np.ones((1, 400))
    mixed, all_pairs = matched_auroc(scores, y, words, one, 0)
    within, pairs = matched_auroc(scores, y, words, one, 0, task)
    assert mixed[0] < 0.3 and within[0] > 0.95
    assert 0 < pairs < all_pairs
