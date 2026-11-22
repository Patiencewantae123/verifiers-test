import csv
import json
from pathlib import Path

import pandas as pd
import pytest

from ragverifier.merged import merge_run

HEADER = ["example_id", "dataset", "source_id", "sentence", "supported", "error_type",
          "unsupported_score", "predicted_unsupported"]


def _run(tmp_path: Path, second_label: str = "False") -> Path:
    result = {
        "status": {"hhem": {"status": "OK"}, "factcg": {"status": "OK"}, "broken": {"status": "ERROR"}},
        "verifiers": {"hhem": {"label": "HHEM-2.1-Open", "params_m": 110},
                      "factcg": {"label": "FactCG-DeBERTa", "params_m": 435}},
        "metrics": {"hhem": {"ragtruth_test": {"threshold": 0.5, "auroc": 1.0}},
                    "factcg": {"ragtruth_test": {"threshold": 0.3, "auroc": 0.5}}},
    }
    (tmp_path / "metrics.json").write_text(json.dumps(result), encoding="utf-8")
    rows = {
        "hhem": [["ragtruth:2:0", "ragtruth", "7", "B.", "False", "NUMERIC", "0.9", "True"],
                 ["ragtruth:1:0", "ragtruth", "7", "A.", "True", "SUPPORTED", "0.000000123", "False"]],
        "factcg": [["ragtruth:1:0", "ragtruth", "7", "A.", "True", "SUPPORTED", "0.4", "True"],
                   ["ragtruth:2:0", "ragtruth", "7", "B.", second_label, "NUMERIC", "0.2", "False"]],
    }
    for name, body in rows.items():
        with (tmp_path / f"predictions_{name}_ragtruth_test.csv").open("w", newline="", encoding="utf-8") as file:
            csv.writer(file).writerows([HEADER, *body])
    return tmp_path


def test_merge_joins_verifiers_by_sentence_in_family_order_and_keeps_precision(tmp_path: Path) -> None:
    merged, verifiers = merge_run(_run(tmp_path))
    assert list(merged["example_id"]) == ["ragtruth:1:0", "ragtruth:2:0"]  # rows matched, not by file order
    assert list(merged["label"]) == ["supported", "unsupported"] and list(merged["is_unsupported"]) == [0, 1]
    assert [c for c in merged.columns if c.startswith(("score_", "flag_"))] == [
        "score_hhem", "score_factcg", "flag_hhem", "flag_factcg"]  # paper order; failed verifier left out
    assert merged["score_hhem"].tolist() == [1.23e-7, 0.9]  # unrounded, so no new ties
    assert merged["flag_factcg"].tolist() == [1, 0]
    assert verifiers.set_index("verifier").loc["factcg", "threshold"] == 0.3


def test_merge_refuses_verifiers_that_disagree_on_labels(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="disagree"):
        merge_run(_run(tmp_path, second_label="True"))


def test_merge_adds_task_and_generator_per_output(tmp_path: Path) -> None:
    meta = pd.DataFrame({"output_id": ["ragtruth:1", "ragtruth:2"], "task": ["QA", "Summary"],
                         "generator": ["gpt-4-0613", ""]})
    merged, _ = merge_run(_run(tmp_path), meta)
    assert merged[["task", "generator"]].values.tolist() == [["QA", "gpt-4-0613"], ["Summary", ""]]
