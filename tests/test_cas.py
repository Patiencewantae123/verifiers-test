import csv
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import yaml

from ragverifier.cas import CAS, PLAIN, SAME_SIZE, compare, write_cas_report
from ragverifier.schema import Example
from ragverifier.verifiers import CasNliScorer, _Scorer


class _Fixed(_Scorer):
    """Each chunk's inputs get preset support values; the chunks are the context's '|' parts."""

    def __init__(self, values: dict[str, list[float]], group_size: int) -> None:
        super().__init__()
        self.values, self.group_size = values, group_size

    def split(self, context: str) -> list[str]:
        return context.split("|")

    def encode(self, context: str, sentence: str) -> list[dict[str, list[int]]]:
        # Input lengths differ, so the length-sorted batches mix the order of the inputs.
        return [{"input_ids": [k] * (len(self.values[context]) - k), "value": [v]}
                for k, v in enumerate(self.values[context])]

    def forward(self, batch):
        return [item["value"][0] for item in batch]


def _example(context: str) -> Example:
    return Example("x", "ragtruth", "test", context, "a claim", True, "SUPPORTED")


def test_two_way_inputs_are_averaged_per_chunk_before_the_best_chunk_is_kept() -> None:
    # Chunk 1: 0.9 one way, 0.1 the other (mean 0.5); chunk 2: 0.6 and 0.6 (mean 0.6).
    two_way = _Fixed({"a|b": [0.9, 0.1, 0.6, 0.6]}, group_size=2)
    assert two_way.score([_example("a|b")], lambda *_: None) == [pytest.approx(1 - 0.6)]
    one_way = _Fixed({"a|b": [0.9, 0.1, 0.6, 0.6]}, group_size=1)  # every other verifier: best input
    assert one_way.score([_example("a|b")], lambda *_: None) == [pytest.approx(1 - 0.9)]


def test_cas_support_is_entailment_plus_half_neutral() -> None:
    import torch

    scorer = CasNliScorer.__new__(CasNliScorer)
    scorer.entailment_index, scorer.neutral_index = 1, 2  # cross-encoder order: contradiction, entailment, neutral
    scorer.tokenizer = SimpleNamespace(pad_token_id=0)
    probabilities = torch.tensor([[0.7, 0.1, 0.2], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
    scorer.model = lambda **_: SimpleNamespace(logits=probabilities.log())
    batch = [{"input_ids": [1], "attention_mask": [1]}] * 3
    # Unsupported = 1 - support = P(contradiction) + P(neutral) / 2: CAS's scale 1 / 0.5 / 0.
    assert scorer.forward(batch) == pytest.approx([0.1 + 0.1, 1.0, 0.5])


def _write_run(path: Path, scores: dict[str, np.ndarray], labels: np.ndarray, types: list[str],
               info: dict[str, dict]) -> None:
    path.mkdir()
    (path / "config.yaml").write_text(yaml.safe_dump({"seed": 3}), encoding="utf-8")
    metrics = {name: {d: {"balanced_accuracy": 0.6, "auroc": 0.7, "sentences_per_second": 2.0}
                      for d in ("ragtruth_test", "faithbench")} for name in scores}
    (path / "metrics.json").write_text(json.dumps({"verifiers": info, "metrics": metrics,
                                                   "status": {n: {"status": "OK"} for n in scores}}),
                                       encoding="utf-8")
    for name, score in scores.items():
        for dataset in ("ragtruth_test", "faithbench"):
            with (path / f"predictions_{name}_{dataset}.csv").open("w", encoding="utf-8", newline="") as file:
                writer = csv.writer(file)
                writer.writerow(["example_id", "dataset", "source_id", "sentence", "supported", "error_type",
                                 "unsupported_score", "predicted_unsupported"])
                for k, (s, unsupported) in enumerate(zip(score, labels)):
                    writer.writerow([f"{dataset}:{k}", dataset, "s", "x", str(not unsupported),
                                     types[k], s, str(s > 0.5)])


def test_report_ranks_cas_among_the_screening_verifiers_on_the_same_sentences(tmp_path: Path) -> None:
    rng = np.random.default_rng(0)
    labels = np.r_[np.ones(60, bool), np.zeros(60, bool)]
    types = ["ENTITY"] * 30 + ["UNRESOLVED"] * 30 + ["SUPPORTED"] * 60
    good = labels + rng.normal(0, 0.5, 120)
    weak = labels + rng.normal(0, 3.0, 120)
    info = {PLAIN: {"label": "CrossEncoder"}, SAME_SIZE: {"label": "DeBERTa long"},
            "factcg": {"label": "FactCG"}, "lettuce": {"label": "Lettuce", "trained_on_ragtruth": True}}
    _write_run(tmp_path / "screen", {PLAIN: weak, SAME_SIZE: good, "factcg": good + 0.01, "lettuce": labels * 1.0},
               labels, types, info)
    _write_run(tmp_path / "cas", {CAS: weak * 0.9}, labels, types, {CAS: {"label": "CAS"}})

    result = compare(tmp_path / "screen", tmp_path / "cas", draws=200)
    row = result["sets"]["ragtruth_test"]
    assert row["verifiers"] == 5 and row["rank"] >= 4  # weak scores rank near the bottom
    assert row["best_fair"]["name"] in {"factcg", SAME_SIZE}  # the RAGTruth-trained model is not "fair"
    assert result["comparisons"]["same_size_minus_cas"]["ragtruth_test"]["difference"] > 0.2
    assert result["holm_family"] == 6  # 3 comparisons x 2 sets
    assert row["by_error_type"][CAS]["ENTITY"]["n"] == 30

    paths = write_cas_report(tmp_path / "out", tmp_path / "screen", tmp_path / "cas", draws=200)
    text = (tmp_path / "out" / "cas_verifier.md").read_text(encoding="utf-8")
    assert [p.name for p in paths] == ["cas_verifier.json", "cas_verifier.md"]
    assert "Rank among 5" in text and "Entity (30)" in text and "no number in the paper includes it" in text


def test_report_refuses_a_cas_run_on_other_sentences(tmp_path: Path) -> None:
    labels = np.r_[np.ones(10, bool), np.zeros(10, bool)]
    types = ["ENTITY"] * 10 + ["SUPPORTED"] * 10
    score = labels * 1.0
    _write_run(tmp_path / "screen", {PLAIN: score, SAME_SIZE: score}, labels, types,
               {PLAIN: {"label": "a"}, SAME_SIZE: {"label": "b"}})
    _write_run(tmp_path / "cas", {CAS: np.r_[score, 0.0]}, np.r_[labels, False], types + ["SUPPORTED"],
               {CAS: {"label": "CAS"}})
    with pytest.raises(RuntimeError, match="did not score the screening run's sentences"):
        compare(tmp_path / "screen", tmp_path / "cas", draws=50)
