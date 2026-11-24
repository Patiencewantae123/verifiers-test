import json
from pathlib import Path

import pytest
import yaml

from ragverifier.diagnose import _report
from ragverifier.timing import duration, runtime_rows, write_runtime
from ragverifier.verifiers import ScoreCache, cache_identity

HHEM = {"kind": "hhem", "model": "vectara/hhem", "revision": "abc"}
JUDGE = {"kind": "api_judge"}  # its model comes from the environment


def _run(tmp_path: Path) -> tuple[Path, ScoreCache]:
    run = tmp_path / "run"
    run.mkdir()
    (run / "config.yaml").write_text(yaml.safe_dump({"verifiers": {"hhem": HHEM, "judge": JUDGE, "broken": HHEM}}),
                                     encoding="utf-8")
    result = {
        "datasets": {"ragtruth_validation": {"status": "OK", "sentences": 10, "full_sentences": 100},
                     "ragtruth_test": {"status": "OK", "sentences": 10, "full_sentences": 200},
                     "halu_eval": {"status": "OK", "sentences": 10, "full_sentences": 10_000},
                     "llm_aggrefact": {"status": "UNAVAILABLE", "reason": "gated"}},
        "status": {"hhem": {"status": "OK"}, "judge": {"status": "OK"}, "broken": {"status": "FAILED"}},
        "verifiers": {"hhem": {"label": "HHEM-2.1-Open", "params_m": 110},
                      "judge": {"label": "LLM judge (llama3.1:8b-ctx8k)", "model": "llama3.1:8b-ctx8k"}},
    }
    (run / "metrics.json").write_text(json.dumps(result), encoding="utf-8")
    cache = ScoreCache(tmp_path / "cache.sqlite3")
    for label, speed in (("validation", 1.0), ("ragtruth_test", 2.0), ("halu_eval", 0.5)):
        cache.put_speed(cache_identity(HHEM), label, speed, 10)
    judge = cache_identity({**JUDGE, "model": "llama3.1:8b-ctx8k"})
    for label in ("ragtruth_test", "halu_eval"):  # no validation speed recorded
        cache.put_speed(judge, label, 0.1, 10)
    return run, cache


def test_cpu_time_is_sentences_over_measured_speed_and_caps_output_level_halueval(tmp_path: Path) -> None:
    run, cache = _run(tmp_path)
    rows = {row["verifier"]: row for row in runtime_rows(run, cache)}
    assert set(rows) == {"hhem", "judge"}  # a failed verifier has no time
    hhem = rows["hhem"]
    assert hhem["sample_sentences"] == 30
    assert hhem["sample_hours"] == pytest.approx((10 / 1 + 10 / 2 + 10 / 0.5) / 3600)
    # Complete sets: every validation and test sentence, output-level HaluEval at 2,000 per class.
    assert hhem["complete_sentences"] == 100 + 200 + 4000
    assert hhem["complete_hours"] == pytest.approx((100 / 1 + 200 / 2 + 4000 / 0.5) / 3600)


def test_missing_validation_speed_falls_back_to_ragtruth_test_and_is_flagged(tmp_path: Path) -> None:
    run, cache = _run(tmp_path)
    judge = next(row for row in runtime_rows(run, cache) if row["verifier"] == "judge")
    assert judge["assumed"] == ["ragtruth_validation"]
    assert judge["sample_hours"] == pytest.approx(30 / 0.1 / 3600)
    assert judge["params_m"] == 8030  # the environment-named model's known size, as in Table 3


def test_write_runtime_lists_fastest_first_with_a_total(tmp_path: Path) -> None:
    run, cache = _run(tmp_path)
    paths = write_runtime(tmp_path / "out", run, None, tmp_path / "cache.sqlite3")
    text = (tmp_path / "out" / "runtime.md").read_text(encoding="utf-8")
    assert [p.name for p in paths] == ["runtime.csv", "runtime.md"]
    assert text.index("HHEM-2.1-Open") < text.index("LLM judge")
    assert "**All 2 verifiers**" in text and "its RAGTruth test speed is used instead" in text


@pytest.mark.parametrize(("hours", "text"), [(None, "—"), (0.2, "12 min"), (1.5, "1 h 30 min"), (60, "2.5 days")])
def test_duration(hours: float | None, text: str) -> None:
    assert duration(hours) == text


def test_report_shows_run_time_when_the_run_recorded_it() -> None:
    result = {"datasets": {}, "tagger": {"status": "rules only"}, "error_type_counts": {}, "status": {},
              "metrics": {}, "verifiers": {"hhem": {"label": "HHEM-2.1-Open"}},
              "timing": {"started": "2026-11-22T01:00:00+00:00", "finished": "2026-11-22T03:05:00+00:00",
                         "wall_seconds": 7500.0, "verifiers": {"hhem": {"wall_seconds": 95.0, "computed_sentences": 40}}}}
    report = _report(result)
    assert "2 h 05 min wall clock" in report
    assert "| HHEM-2.1-Open | 1 min 35 s | 40 |" in report
    assert "## Run time" not in _report({**result, "timing": {}})  # runs before 2026-11-22 have none
