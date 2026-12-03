from pathlib import Path

import pytest
import yaml

from ragverifier.aggrefact import (
    averaged,
    known_shingles,
    overlap_share,
    read_protocol,
    select,
    shingles,
    text_sha256,
)
from ragverifier.best import Part, singles
from ragverifier.schema import Example

ROOT = Path(__file__).resolve().parents[1]


def _text(start: int, words: int) -> str:
    return " ".join(f"w{start + k}" for k in range(words))


def _protocol(**changes: object) -> dict:
    return {"dataset": {"exclude_sources": ["RAGTruth"], "split": "test"}, "shingle_words": 8, "max_overlap": 0.2,
            "max_doc_words": 100, "per_class": 5, "sample_seed": 1, **changes}


def _row(source: str, doc: str, claim: str, label: int) -> dict:
    return {"dataset": source, "doc": doc, "claim": claim, "label": label}


def test_shingles_ignore_formatting_and_match_a_direct_count() -> None:
    assert shingles("The cat, sat.\n\nOn THE mat", 3).tolist() == shingles("the cat sat on the mat", 3).tolist()
    words = ["a", "b", "c", "a", "b", "c", "a", "b"]
    assert len(shingles(" ".join(words), 3)) == len({tuple(words[k:k + 3]) for k in range(6)})
    assert shingles("a b c", 3).tolist() != shingles("c b a", 3).tolist()  # word order matters
    assert len(shingles("only four words here", 8)) == 1
    assert len(shingles("", 8)) == 0


def test_overlap_share_finds_copied_text_and_ignores_new_text() -> None:
    known = known_shingles([_text(0, 50), _text(0, 50), _text(1000, 50)], 8)
    assert overlap_share(_text(0, 50).upper(), known, 8) == 1.0
    assert overlap_share(_text(5000, 50), known, 8) == 0.0
    half = _text(0, 50) + " " + _text(9000, 50)  # 43 of its 93 runs are known
    assert overlap_share(half, known, 8) == pytest.approx(43 / 93)
    assert overlap_share(_text(0, 50), known_shingles([], 8), 8) == 0.0


def test_select_applies_every_rule_and_counts_what_it_drops() -> None:
    known = known_shingles([_text(0, 50)], 8)
    rows = [
        _row("RAGTruth", _text(0, 50), "in RAGTruth", 1),
        _row("A", _text(100, 20), "kept", 1),
        _row("A", _text(100, 20), "kept", 1),          # repeated
        _row("A", _text(200, 20), "conflict", 1),
        _row("B", _text(200, 20), "conflict", 0),      # disagrees with the row above: both go
        _row("A", _text(300, 101), "too long", 0),
        _row("A", _text(0, 50), "copied document", 0),
        _row("B", _text(400, 20), "also kept", 0),
    ]
    sample, counts = select(rows, _protocol(), known)
    assert {source: [e.sentence for e in examples] for source, examples in sample.items()} == \
        {"A": ["kept"], "B": ["also kept"]}
    assert sample["A"][0].supported and not sample["B"][0].supported
    assert counts["RAGTruth"]["excluded_source"] and counts["RAGTruth"]["overlapping"] == 1
    assert (counts["A"]["repeated_or_conflicting"], counts["B"]["repeated_or_conflicting"]) == (2, 1)
    assert (counts["A"]["too_long"], counts["A"]["overlapping"]) == (1, 1)
    for source in ("A", "B"):  # every claim is either dropped for one reason or available
        c = counts[source]
        assert c["claims"] == (c["repeated_or_conflicting"] + c["too_long"] + c["overlapping"]
                               + c["available_supported"] + c["available_unsupported"])


def test_select_stops_if_the_excluded_source_has_another_name() -> None:
    with pytest.raises(RuntimeError, match="No source is named"):
        select([_row("RAG-Truth", _text(0, 20), "a claim", 1)], _protocol(), known_shingles([], 8))


def test_select_rejects_an_unexpected_label() -> None:
    rows = [_row("RAGTruth", "a", "b", 1), _row("A", "c", "d", -1)]
    with pytest.raises(ValueError, match="Unexpected"):
        select(rows, _protocol(), known_shingles([], 8))


def test_sample_is_balanced_repeatable_and_independent_of_other_sources() -> None:
    def source_rows(source: str, start: int) -> list[dict]:
        return [_row(source, _text(start + 100 * k, 20), f"claim {k}", int(k % 4 == 0)) for k in range(60)]

    none = known_shingles([], 8)
    first = [_row("RAGTruth", "x", "y", 1), *source_rows("A", 0)]
    alone, counts = select(first, _protocol(), none)
    together, _ = select([*first, *source_rows("B", 100_000)], _protocol(), none)
    assert sum(e.supported for e in alone["A"]) == 5 and sum(not e.supported for e in alone["A"]) == 5
    assert [e.example_id for e in alone["A"]] == [e.example_id for e in together["A"]]
    assert (counts["A"]["available_supported"], counts["A"]["available_unsupported"]) == (15, 45)


def test_sources_with_too_few_claims_are_left_out_of_the_average() -> None:
    def part(unsupported: int, supported: int) -> Part:
        labels = [False] * unsupported + [True] * supported
        return Part([Example(str(k), "d", "test", f"doc {k}", "A claim.", label, "OTHER")
                     for k, label in enumerate(labels)], 1)

    assert averaged({"enough": part(30, 40), "few": part(29, 400), "none": part(0, 50)}, 30) == ["enough"]


def test_protocol_hash_ignores_line_endings_and_detects_changes(tmp_path: Path) -> None:
    base, crlf = tmp_path / "base.yaml", tmp_path / "crlf.yaml"
    base.write_bytes(b"a: 1\nb: 2\n")
    crlf.write_bytes(b"a: 1\r\nb: 2\r\n")
    assert text_sha256(base) == text_sha256(crlf)
    protocol = tmp_path / "protocol.yaml"
    protocol.write_text(yaml.safe_dump({"base": str(crlf), "base_sha256": text_sha256(base)}), encoding="utf-8")
    assert read_protocol(protocol)["base"] == str(crlf)
    crlf.write_bytes(b"a: 1\r\nb: 3\r\n")
    with pytest.raises(RuntimeError, match="has changed"):
        read_protocol(protocol)


def test_the_test_uses_the_frozen_systems_and_never_ragtruth(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(ROOT)
    protocol = read_protocol(Path("configs/10_aggrefact.yaml"))  # fails if 09_best.yaml changed
    base = yaml.safe_load(Path(protocol["base"]).read_text(encoding="utf-8"))
    assert protocol["dataset"]["exclude_sources"] == ["RAGTruth"]
    assert len(protocol["dataset"]["revision"]) == 40  # pinned
    assert {protocol["comparators"]["validation_choice"],
            protocol["comparators"]["strongest_single"]} <= set(singles(base))
    assert not {"system", "fair_system", "paper_method"} & set(protocol)  # nothing is refitted or redefined
