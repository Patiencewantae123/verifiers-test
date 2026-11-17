"""Run Stage 1 scoring on Hugging Face GPU Jobs and merge the scores into the local cache.

    py scripts/06_hf_gpu.py stage                 # code + data -> private bucket <you>/rag-stage1-gpu
    py scripts/06_hf_gpu.py launch pilot          # Bespoke-7B (bf16) on the 400 + 400 samples + speed probe
    py scripts/06_hf_gpu.py launch full-judges    # complete sets; also full-confirm, full-rest
    py scripts/06_hf_gpu.py merge pilot           # bucket out/pilot -> results/gpu/pilot -> score cache

Needs `hf auth login` with a write token on an account that can run Jobs (billed per
minute). The jobs only score: build the paper's runs locally from the merged cache with
RAG_CACHE_ONLY=1 (see README, "Hugging Face GPU jobs").
"""
import argparse
import os
import shutil
import sqlite3
import subprocess
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
BUCKET = "rag-stage1-gpu"
IMAGE = "python:3.14-slim"
STAGE_DIR = ROOT / "results" / "hf_stage"

# Complete RAGTruth validation/test, label-exact HaluEval and FaithBench; the 127k-sentence
# output-level HaluEval and LLM-AggreFact (if your token has access) as 2,000 per class.
FULL = "default=all,halu_eval=2000,llm_aggrefact=2000"
# Pre-specified confirmatory verifiers, with the bf16 reference weights in place of the Q4 build.
CONFIRMATORY = ["factcg", "minicheck_deberta", "minicheck_flan_t5", "deberta_long_nli", "deberta_large_zeroshot",
                "modernbert_large_zeroshot", "hhem", "alignscore_large", "lettucedetect_large"]
JUDGES = ["bespoke_minicheck_7b", "granite_guardian", "qwen3_judge"]
NOT_ON_JOBS = {"ollama_minicheck", "api_judge", "incompatible"}  # need a local Ollama server or an API


def local_verifiers() -> list[str]:
    config = yaml.safe_load((ROOT / "configs" / "01_diagnose.yaml").read_text(encoding="utf-8"))
    return [name for name, v in config["verifiers"].items() if v.get("enabled") and v["kind"] not in NOT_ON_JOBS]


def jobs() -> dict[str, dict]:
    rest = [name for name in local_verifiers() if name not in CONFIRMATORY + JUDGES]
    probe = ["factcg", "minicheck_flan_t5", "lettucedetect_large", "qwen3_judge", "granite_guardian"]
    return {
        "pilot": {"flavor": "l40sx1", "timeout": "90m", "runs": [("400", ["bespoke_minicheck_7b"]), ("100", probe)]},
        "full-judges": {"flavor": "l40sx1", "timeout": "12h", "runs": [(FULL, JUDGES)]},
        "full-confirm": {"flavor": "l40sx1", "timeout": "12h", "runs": [(FULL, CONFIRMATORY)]},
        "full-rest": {"flavor": "l40sx1", "timeout": "12h", "runs": [(FULL, rest)]},
    }


def hf(*args: str, capture: bool = False, env: dict | None = None) -> str:
    result = subprocess.run(["hf", *args], check=True, text=True, env=env,
                            stdout=subprocess.PIPE if capture else None)
    return result.stdout.strip() if capture else ""


def namespace() -> str:
    from huggingface_hub import HfApi

    return HfApi().whoami()["name"]


def stage() -> None:
    if STAGE_DIR.exists():
        shutil.rmtree(STAGE_DIR)
    ignore = shutil.ignore_patterns("__pycache__", "*.pyc")
    for folder in ("src", "scripts", "configs"):
        shutil.copytree(ROOT / folder, STAGE_DIR / folder, ignore=ignore)
    for folder in ("ragtruth", "halu_eval", "faithbench"):  # raw files of the pinned downloads
        shutil.copytree(ROOT / "data" / folder, STAGE_DIR / "data" / folder)
    for name in ("pyproject.toml", "README.md"):
        shutil.copy2(ROOT / name, STAGE_DIR / name)
    for script in STAGE_DIR.rglob("*.sh"):  # the job runs Linux bash
        script.write_bytes(script.read_bytes().replace(b"\r\n", b"\n"))
    bucket = f"{namespace()}/{BUCKET}"
    hf("buckets", "create", bucket, "--private", "--exist-ok")
    hf("buckets", "sync", str(STAGE_DIR), f"hf://buckets/{bucket}/inputs", "--delete")
    print(f"Staged {STAGE_DIR} -> hf://buckets/{bucket}/inputs (private)")


def launch(name: str, flavor: str | None, timeout: str | None, dry_run: bool) -> None:
    spec = jobs()[name]
    command = ["bash", "/b/inputs/scripts/hf_job/run_gpu.sh", name]
    for sizes, only in spec["runs"]:
        command += [sizes, ",".join(only)]
    env = dict(os.environ)
    if not env.get("HF_TOKEN"):  # handed to the job as a secret, never printed
        env["HF_TOKEN"] = hf("auth", "token", capture=True)
    args = ["jobs", "run", "--detach", "--flavor", flavor or spec["flavor"], "--timeout", timeout or spec["timeout"],
            "--secrets", "HF_TOKEN", "--name", f"stage1-{name}", "--label", "project=rag-stage1",
            "-v", f"hf://buckets/{namespace()}/{BUCKET}:/b", IMAGE, *command]
    if dry_run:
        args.insert(2, "--dry-run")
    hf(*args, env=env)


def merge(name: str, flavor: str) -> None:
    target = ROOT / "results" / "gpu" / name
    hf("buckets", "sync", f"hf://buckets/{namespace()}/{BUCKET}/out/{name}", str(target))
    source = target / "score_cache.sqlite3"
    if not source.exists():
        sys.exit(f"No score cache in {target} yet.")
    rows, added = merge_cache(source, ROOT / "results" / "score_cache.sqlite3", flavor)
    for verifier, count in rows:
        print(f"{count:>8,}  {verifier[:110]}")
    print(f"Added {added:,} new scores to results/score_cache.sqlite3 (job log: {target / 'job.log'})")


def merge_cache(source: Path, destination: Path, flavor: str) -> tuple[list[tuple[str, int]], int]:
    """Add a job's scores to the local cache; returns (scores per verifier in the job, new scores)."""
    local = sqlite3.connect(destination, timeout=120)
    local.execute("CREATE TABLE IF NOT EXISTS scores (verifier TEXT, item TEXT, score REAL, PRIMARY KEY (verifier, item))")
    # GPU speeds are kept apart, so the paper's CPU sentences-per-second column is unchanged.
    local.execute("CREATE TABLE IF NOT EXISTS speeds_gpu (verifier TEXT, label TEXT, sentences_per_second REAL, "
                  "sentences INTEGER, flavor TEXT, PRIMARY KEY (verifier, label))")
    local.execute("ATTACH DATABASE ? AS gpu", (str(source),))
    before = local.total_changes
    local.execute("INSERT OR IGNORE INTO scores SELECT verifier, item, score FROM gpu.scores")  # CPU score kept if both
    added = local.total_changes - before
    local.execute("INSERT OR REPLACE INTO speeds_gpu SELECT verifier, label, sentences_per_second, sentences, ? "
                  "FROM gpu.speeds", (flavor,))
    rows = local.execute("SELECT verifier, COUNT(*) FROM gpu.scores GROUP BY verifier ORDER BY verifier").fetchall()
    local.commit()
    local.execute("DETACH DATABASE gpu")
    local.close()
    return rows, added


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("stage")
    start = sub.add_parser("launch")
    start.add_argument("job", choices=sorted(jobs()))
    start.add_argument("--flavor")
    start.add_argument("--timeout")
    start.add_argument("--dry-run", action="store_true")
    back = sub.add_parser("merge")
    back.add_argument("job", choices=sorted(jobs()))
    back.add_argument("--flavor", default="l40sx1", help="hardware the job ran on, stored with its speeds")
    sub.add_parser("show").set_defaults(command="show")
    args = parser.parse_args()
    if args.command == "stage":
        stage()
    elif args.command == "launch":
        launch(args.job, args.flavor, args.timeout, args.dry_run)
    elif args.command == "merge":
        merge(args.job, args.flavor)
    else:
        for name, spec in jobs().items():
            print(f"{name}: {spec['flavor']}, timeout {spec['timeout']}")
            for sizes, only in spec["runs"]:
                print(f"    --per-class {sizes} --only {','.join(only)}")


if __name__ == "__main__":
    main()
