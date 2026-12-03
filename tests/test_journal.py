"""The journal tables, figures and page. All numbers here are made up."""
import csv
import json
import random
from pathlib import Path

import pytest

from ragverifier import journal
from ragverifier.paper_layout import group_lines

SINGLES = ("bespoke", "factcg", "lettucedetect_v2", "hhem")
LABELS = {"system": "Best system (3 + 1)", "fair_system": "Fair system (3)", "paper_method": "Paper's stacking (3)",
          "length": "Claim length only (no model)", "bespoke": "Bespoke (4-bit)", "factcg": "FactCG",
          "lettucedetect_v2": "LettuceDetect v2", "hhem": "HHEM"}
DAGGER = {"system", "lettucedetect_v2"}


def entry(value: float, half: float = 0.03) -> dict:
    return {"value": value, "ci": [value - half, value + half]}


def rows(values: dict[str, float]) -> dict:
    return {key: {"auroc": entry(value), **({} if key == "length" else {"balanced_accuracy": entry(value - 0.1)})}
            for key, value in values.items()}


def fake_new(shift: float = 0.0, seed: int = 1, names: int = 4) -> dict:
    """A made-up new-test report with the keys `aggrefact.evaluate` writes. `shift` moves the systems."""
    rng = random.Random(seed)
    labels = {**LABELS, **{f"model_{k}": f"Made-up verifier {k}" for k in range(names - 4)}}

    def values() -> dict[str, float]:
        return {key: rng.uniform(0.6, 0.8) + (shift if key in journal.SYSTEMS else 0) for key in labels}

    sources = {f"Source {k}": {"unsupported": 200 - k, "supported": 200, "documents": 50, "rows": rows(values())}
               for k in range(9)}
    sources["Tiny source"] = {"unsupported": 3, "supported": 56, "documents": 40, "rows": rows(values())}
    counted = [source for source in sources if source != "Tiny source"]
    average = {key: {metric: entry(sum(sources[s]["rows"][key][metric]["value"] for s in counted) / len(counted))
                     for metric in sources["Source 0"]["rows"][key]} for key in labels}

    def compare(first: str, second: str, p: float) -> dict:
        gap = average[first]["auroc"]["value"] - average[second]["auroc"]["value"]
        return {"first": first, "second": second, **entry(gap), "p_holm": p, "by_source": {
            s: entry(sources[s]["rows"][first]["auroc"]["value"] - sources[s]["rows"][second]["auroc"]["value"])
            for s in counted}}

    count = {"claims": 500, "repeated_or_conflicting": 1, "too_long": 2, "overlapping": 3, "excluded_source": False,
             "available_supported": 300, "available_unsupported": 190}
    return {"draws": 2000, "labels": labels, "sources": sources, "averaged_sources": counted, "average": average,
            "counts": {**{source: dict(count) for source in sources},
                       "RAGTruth": {"claims": 9, "repeated_or_conflicting": 0, "too_long": 0, "overlapping": 9,
                                    "excluded_source": True}},
            "primary": {"validation_choice": compare("system", "bespoke", 0.003),
                        "strongest_single": compare("system", "lettucedetect_v2", 0.2),
                        "paper_method": compare("system", "paper_method", 0.0004)},
            "secondary": {"fair_vs_validation_choice": compare("fair_system", "bespoke", 0.01)}}


def fake_exam() -> dict:
    sets = {}
    for k, dataset in enumerate(journal.SET_NAMES):
        values = {key: 0.7 + 0.01 * j - 0.02 * k for j, key in enumerate(LABELS)}
        if dataset == "halu_eval_single":
            values["length"] = 0.95  # the baseline wins here
        sets[dataset] = {"unsupported": 100, "supported": 110, "passages": 50, "new_passage_sentences": 30 * k,
                         "rows": rows(values)}

    def compare(first: str, second: str, value: float, p: float) -> dict:
        return {d: {"first": first, "second": second, **entry(value), "p_holm": p} for d in sets}

    return {"draws": 2000, "labels": LABELS, "sets": sets, "primary_tests": 9, "secondary_tests": 3,
            "primary": {"validation_choice": compare("system", "bespoke", 0.05, 0.01),
                        "strongest_single": compare("system", "lettucedetect_v2", -0.06, 0.02),
                        "paper_method": compare("system", "paper_method", 0.01, 0.4)},
            "secondary": {"fair_vs_validation_choice": compare("fair_system", "bespoke", 0.02, 0.0002)}}


def test_bold_is_the_highest_value_whoever_it_is():
    table = journal.exam_tables(fake_exam(), DAGGER)[0]
    column = table.header.index("HaluEval (exact labels)")
    assert [row[0].text for row in table.rows if row[column].bold] == ["Claim length only"]
    for k in range(1, len(table.header)):
        bold = [row[k].text for row in table.rows if row[k].bold]
        assert bold == [max(row[k].text for row in table.rows)]


def test_order_names_and_marks():
    table = journal.exam_tables(fake_exam(), DAGGER)[0]
    names = [row[0].text for row in table.rows]
    assert names[:3] == ["Best system†", "Fair system", "Paper's stacking method"]
    assert names[3:] == ["HHEM", "LettuceDetect v2†", "FactCG", "Bespoke (4-bit)", "Claim length only"]
    protocol = {"system": {"verifiers": ["a", "lettuce"]}, "fair_system": {"verifiers": ["a"]}}
    assert journal.marked(protocol) == {"lettuce", "system"}


def test_every_comparison_is_shown_with_the_same_wording_for_gains_and_losses():
    exam, new = fake_exam(), fake_new()
    table = journal.exam_tables(exam, DAGGER)[2]
    assert len(table.rows) == 12  # 4 comparisons on 3 sets
    results = [row[-1].text for row in table.rows]
    assert [results.count(text) for text in ("Significantly better", "Significantly worse",
                                             "No significant difference")] == [6, 3, 3]
    assert [bool(row[0].text) for row in table.rows] == [True, False, False] * 4  # named once
    summary = journal.exam_summary(exam)
    assert "better in 3 and significantly worse in 3; 3 showed no" in summary[3]
    assert summary[4].startswith("Significantly worse than: LettuceDetect v2 on RAGTruth; ")
    assert summary[5].startswith("No significant difference from: the paper's stacking method on RAGTruth; ")
    assert "claim length alone had the highest AUROC (0.950)" in summary[1]
    assert len(journal.new_tables(new, DAGGER)[1].rows) == 4
    assert journal.p_text(0.0004) == "<0.001" and journal.p_text(0.0496) == "0.050"


@pytest.mark.parametrize("shift", [0.1, -0.1])
def test_new_test_summary_follows_the_numbers(shift):
    new = fake_new(shift)
    first, led, counts, *rest = journal.new_summary(new)
    average = {key: value["auroc"]["value"] for key, value in new["average"].items()}
    best = max(average, key=average.get)
    assert first.lower().startswith(journal._spoken(new["labels"], best).lower())
    assert first[0].isupper() and "{" not in first
    assert "No significant difference from: LettuceDetect v2." in rest
    worse = [e for e in new["primary"].values() if journal.verdict(e) == "Significantly worse"]
    assert f"significantly worse in {len(worse)};" in counts and len(rest) == 1 + bool(worse)
    assert ("the best system reached" in first) == (best != "system")
    if shift < 0:
        assert best not in journal.SYSTEMS and "highest AUROC in 0 of the 9" in led


def test_table_values_match_the_report_and_small_sources_are_marked():
    new = fake_new()
    average, _, by_source, selection = journal.new_tables(new, DAGGER)
    for row, key in zip(average.rows, journal.new_order(new), strict=True):
        entry_ = new["average"][key]["auroc"]
        assert row[1].text == f"{entry_['value']:.3f}"
        assert row[1].ci == f"[{entry_['ci'][0]:.3f}, {entry_['ci'][1]:.3f}]"
        for cell, source in zip(row[1:], average.header[1:], strict=True):
            assert (cell.text == "–") == (source == "Balanced accuracy" and key == "length")
    assert by_source.header[-1] == "Tiny source‡" and sum("‡" in h for h in by_source.header) == 1
    new["sources"] = dict(sorted(new["sources"].items(), reverse=True))  # the small source is now first
    assert next(iter(new["sources"])) == "Tiny source"
    assert journal.new_tables(new, DAGGER)[2].header[-1] == "Tiny source‡"
    excluded = next(row for row in selection.rows if row[0].text.startswith("RAGTruth"))
    assert excluded[4].text == "9*" and excluded[-1].text == "–"


def test_latex_headings_sit_over_their_own_columns():
    cell = journal.Cell
    table = journal.Table("table1_x", "T.", "N.", ["", "a", "b", "c"], [[cell("r"), *[cell("1")] * 3]], "lrrr",
                          groups=[("", 2), ("Set & more", 2)])
    text = journal.latex(table)
    assert r" &  & \multicolumn{2}{c}{Set \& more} \\" in text  # two empty columns, then the heading
    assert r"\cmidrule(lr){3-4}" in text and r"\cmidrule(lr){1-2}" not in text
    assert journal.tex("a−b† 5% <0.001") == r"a$-$b$^\dagger$ 5\% $<$0.001"


def test_group_lines_match_the_columns():
    heading, rules = group_lines([("", 2), ("A", 2), ("B", 3), ("", 1)])
    assert heading == r" &  & \multicolumn{2}{c}{A} & \multicolumn{3}{c}{B} &  \\"
    assert rules == r"\cmidrule(lr){3-4} \cmidrule(lr){5-7}"


@pytest.mark.parametrize("with_new", [False, True])
def test_build_writes_everything(tmp_path: Path, with_new: bool):
    exam, new, protocol = tmp_path / "exam.json", tmp_path / "new.json", tmp_path / "protocol.yaml"
    exam.write_text(json.dumps({"exam": fake_exam()}), encoding="utf-8")
    protocol.write_text("system: {verifiers: [factcg, lettucedetect_v2]}\nfair_system: {verifiers: [factcg]}\n",
                        encoding="utf-8")
    if with_new:
        new.write_text(json.dumps(fake_new()), encoding="utf-8")
    paths = journal.build(exam, new, protocol, tmp_path / "out")
    assert all(path.stat().st_size for path in paths)
    names = {path.name for path in paths}
    assert {"results.html", "figure9_exam.pdf", "figure9_exam.png", "table8_exam_auroc.tex"} <= names
    assert ("figure10_newtest.pdf" in names) == with_new
    page = paths[0].read_text(encoding="utf-8")
    assert ("This test has no results yet" in page) != with_new
    assert ("3,479 sampled claims" in page) == with_new  # the new test's limits come with its results
    with (tmp_path / "out/tables/table10_exam_comparisons.csv").open(encoding="utf-8-sig", newline="") as file:
        body = list(csv.reader(file))
    assert body[0][0] == "Comparison" and any(row[3].startswith("-0.060 [-0.090, -0.030]") for row in body)
