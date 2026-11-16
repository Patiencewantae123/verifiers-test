import json
from pathlib import Path

import pytest

from ragverifier.audit import (
    AnswerLookup,
    annotation_path,
    inter_annotator,
    load_annotations,
    presentation_order,
    save_annotation,
    summarize,
)


def _item(example_id: str, sentence: str = "The meeting was held in Berlin.", context: str = "It was held in Paris.",
          assigned: str = "ENTITY", dataset: str = "ragtruth") -> dict[str, str]:
    return {"example_id": example_id, "dataset": dataset, "source_id": "s", "sentence": sentence,
            "context": context, "assigned_error_type": assigned}


def test_order_is_fixed_per_annotator_and_differs_between_them() -> None:
    assert presentation_order("Ana", 20) == presentation_order("Ana", 20)
    assert sorted(presentation_order("Ana", 20)) == list(range(20))
    assert presentation_order("Ana", 20) != presentation_order("Ben", 20)


def test_save_replaces_an_answer_and_validates(tmp_path: Path) -> None:
    path = annotation_path(tmp_path, "Ana Lee")
    assert path.name == "Ana_Lee.csv"
    item = _item("ragtruth:1:0")
    save_annotation(path, item, {"human_supported": "unsupported", "human_error_type": "ENTITY",
                                 "needs_context": "no"}, "Ana Lee")
    save_annotation(path, item, {"human_supported": "supported", "human_error_type": "ENTITY"}, "Ana Lee")
    rows = load_annotations(path)
    assert list(rows) == ["ragtruth:1:0"]
    assert rows["ragtruth:1:0"]["human_error_type"] == "SUPPORTED"  # type dropped once judged supported
    with pytest.raises(ValueError):
        save_annotation(path, item, {"human_supported": "unsupported"}, "Ana Lee")  # type missing


def test_summary_reports_label_noise_tagger_agreement_and_rule_precision() -> None:
    items = [_item("a"), _item("b"), _item("c", assigned="OTHER"), _item("d")]
    answers = {
        "a": {"human_supported": "unsupported", "human_error_type": "ENTITY", "needs_context": "no"},
        "b": {"human_supported": "unsupported", "human_error_type": "OTHER", "needs_context": "yes"},
        "c": {"human_supported": "supported", "human_error_type": "SUPPORTED", "needs_context": "no"},
    }
    summary = summarize(items, answers)
    group = summary["groups"]["RAGTruth"]
    assert summary["labelled"] == 3 and group["labelled"] == 3
    assert group["actually_supported"] == pytest.approx(1 / 3)
    assert group["needs_context"] == pytest.approx(1 / 3)
    assert summary["tagger"]["n"] == 2 and summary["tagger"]["agreement"] == 0.5
    # "Berlin" is absent from the evidence, so the ENTITY rule fires on a and b; right on a only.
    assert summary["rules"]["fired"] == 2 and summary["rules"]["precision"] == 0.5


def test_inter_annotator_agreement() -> None:
    first = {k: {"human_supported": v, "human_error_type": t} for k, v, t in
             (("a", "unsupported", "ENTITY"), ("b", "unsupported", "OTHER"), ("c", "supported", "SUPPORTED"))}
    second = {k: {"human_supported": v, "human_error_type": t} for k, v, t in
              (("a", "unsupported", "ENTITY"), ("b", "unsupported", "ENTITY"), ("c", "supported", "SUPPORTED"))}
    pair = inter_annotator(first, second)
    assert pair["shared"] == 3 and pair["verdict_agreement"] == 1.0
    assert pair["type_n"] == 2 and pair["type_agreement"] == 0.5


def test_answer_lookup_rebuilds_answer_and_evidence(tmp_path: Path) -> None:
    (tmp_path / "halu_eval").mkdir()
    row = {"knowledge": "Paris hosted it.", "question": "Where was it?",
           "right_answer": "Paris.", "hallucinated_answer": "It was Berlin. Many came."}
    (tmp_path / "halu_eval" / "qa_data.json").write_text(json.dumps(row) + "\n", encoding="utf-8")
    lookup = AnswerLookup(tmp_path)
    text, start, end, count = lookup.answer("halu_eval:qa:0:hallucinated_answer:1")
    assert text[start:end] == "Many came." and count == 2
    assert lookup.evidence("halu_eval:qa:0:hallucinated_answer:1") == "Question: Where was it?\n\nParis hosted it."
    assert lookup.answer("ragtruth:404:0") is None
