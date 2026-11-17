import importlib.util
from pathlib import Path

from ragverifier.verifiers import ScoreCache

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("hf_gpu", ROOT / "scripts" / "06_hf_gpu.py")
hf_gpu = importlib.util.module_from_spec(spec)
spec.loader.exec_module(hf_gpu)


def test_merge_adds_new_scores_keeps_local_ones_and_separates_gpu_speeds(tmp_path: Path) -> None:
    local, job = ScoreCache(tmp_path / "local.sqlite3"), ScoreCache(tmp_path / "job.sqlite3")
    local.put("v", {"a": 0.1})
    local.put_speed("v", "ragtruth_test", 0.5, 400)
    job.put("v", {"a": 0.2, "b": 0.3})
    job.put_speed("v", "ragtruth_test", 60.0, 18919)
    rows, added = hf_gpu.merge_cache(tmp_path / "job.sqlite3", tmp_path / "local.sqlite3", "l40sx1")
    assert rows == [("v", 2)] and added == 1
    merged = ScoreCache(tmp_path / "local.sqlite3")
    assert merged.get("v", ["a", "b"]) == {"a": 0.1, "b": 0.3}  # the local CPU score is kept
    assert merged.get_speed("v", "ragtruth_test") == (0.5, 400)  # CPU speed column unchanged
    gpu = merged._db.execute("SELECT sentences_per_second, flavor FROM speeds_gpu").fetchall()
    assert gpu == [(60.0, "l40sx1")]


def test_jobs_cover_every_local_verifier_once() -> None:
    jobs = hf_gpu.jobs()
    full = [name for job in ("full-judges", "full-confirm", "full-rest") for _, only in jobs[job]["runs"] for name in only]
    assert sorted(full) == sorted(hf_gpu.local_verifiers()) and len(full) == len(set(full))
    assert "bespoke_minicheck_7b" in full and "bespoke_minicheck_q4" not in full
