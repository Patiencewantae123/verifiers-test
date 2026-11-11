from pathlib import Path

import pytest

pytest.importorskip("matplotlib")

from ragverifier.plots import write_charts, write_dataset_charts  # noqa: E402
from ragverifier.schema import REPORT_TYPES  # noqa: E402


def _dataset_metrics(recall: float) -> dict:
    """Shape of one verifier/dataset entry in metrics.json (values are arbitrary)."""
    return {
        "balanced_accuracy": 0.7,
        "threshold": 0.5,
        "error_type_recall": {kind: (None if kind == "OTHER" else recall) for kind in REPORT_TYPES},
        "error_type_counts": {kind: 3 for kind in REPORT_TYPES},
    }


def _result(with_metrics: bool) -> dict:
    return {
        "datasets": {
            "ragtruth_test": {"status": "OK", "sentences": 100, "unsupported": 8},
            "halu_eval": {"status": "OK", "sentences": 200, "unsupported": 100},
            "llm_aggrefact": {"status": "UNAVAILABLE", "reason": "gated"},
            "ragtruth_validation": {"status": "OK", "sentences": 50, "unsupported": 5},
        },
        "tagger": {"status": "rules only"},
        "error_type_counts": {
            "ragtruth_test": {"NUMERIC": 2, "UNRESOLVED": 6},
            "halu_eval": {"ENTITY": 30, "UNRESOLVED": 70},
        },
        "metrics": {
            "minicheck": {"ragtruth_test": _dataset_metrics(0.6), "halu_eval": _dataset_metrics(0.4)},
            "llm_judge": {"ragtruth_test": _dataset_metrics(0.8)},
        } if with_metrics else {},
    }


def test_charts_without_verifier_results(tmp_path: Path) -> None:
    written = write_charts(_result(with_metrics=False), tmp_path)
    assert [path.name for path in written] == ["chart_evaluation_sets.png", "chart_error_types.png"]
    assert all(path.stat().st_size > 0 for path in written)


def test_dataset_overview_charts(tmp_path: Path) -> None:
    counts = {"sentences": 100, "unsupported": 10}
    summary = {
        "ragtruth": {
            "by_task": {"Summary": counts, "QA": counts},
            "by_model": {"model-a": counts, "model-b": {"sentences": 50, "unsupported": 1}},
            "span_types": {"Evident Conflict": 30, "Subtle Conflict": 2},
            "implicit_true_spans": 4,
        },
        "halu_eval": {"by_task": {"QA": {"sentences": 80, "unsupported": 40}}},
    }
    written = write_dataset_charts(summary, tmp_path / "overview")
    assert [path.name for path in written] == [
        "chart_unsupported_by_task.png", "chart_ragtruth_by_model.png", "chart_ragtruth_span_types.png",
    ]
    assert all(path.stat().st_size > 0 for path in written)


def test_charts_with_verifier_results(tmp_path: Path) -> None:
    written = write_charts(_result(with_metrics=True), tmp_path)
    assert {path.name for path in written} == {
        "chart_evaluation_sets.png", "chart_error_types.png",
        "chart_verifier_recall.png", "chart_balanced_accuracy.png",
    }


def test_charts_for_sampled_run_with_labels(tmp_path: Path) -> None:
    """Sampled runs carry full-set counts, verifier labels and a † note for RAGTruth-trained models."""
    result = _result(with_metrics=True)
    result["sample"] = "class-balanced, up to 4 per class"
    result["datasets"]["ragtruth_test"].update(full_sentences=1000, full_unsupported=80)
    result["verifiers"] = {
        "minicheck": {"label": "MiniCheck-RoBERTa"},
        "llm_judge": {"label": "LLM judge", "note": "Trained on RAGTruth data."},
    }
    written = write_charts(result, tmp_path)
    assert {path.name for path in written} == {
        "chart_evaluation_sets.png", "chart_error_types.png",
        "chart_verifier_recall.png", "chart_balanced_accuracy.png",
    }
