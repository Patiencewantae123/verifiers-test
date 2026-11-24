"""Run time of Stage 1: each verifier's measured speed per set, the CPU time a run's samples take
to score from an empty score cache, and the projected time for the complete test sets.

Speeds come from the score cache's `speeds` table: sentences per second over the sentences the
model actually computed (cache hits excluded), the measurement taken over the most sentences.
Wall-clock times come from the run's metrics.json (`timing`), which runs record from 2026-11-22;
older runs have none.
"""
import csv
import json
import math
from pathlib import Path
from typing import Any

import yaml

from .paper_layout import fmt_params, label, params
from .verifiers import ScoreCache, cache_identity

SETS = ("ragtruth_validation", "ragtruth_test", "halu_eval", "halu_eval_single", "faithbench")
SHORT = {"ragtruth_validation": "RAGTruth val.", "ragtruth_test": "RAGTruth test",
         "halu_eval": "HaluEval (output labels)", "halu_eval_single": "HaluEval (exact labels)",
         "faithbench": "FaithBench"}
CACHE_LABEL = {"ragtruth_validation": "validation"}  # the label score_examples stores it under
# The complete sets of the GPU jobs (scripts/06_hf_gpu.py): every sentence, except output-level
# HaluEval (127,426 sentences) at 2,000 per class.
COMPLETE_CAP = {"halu_eval": 4000}


def _load(run_dir: Path) -> tuple[dict[str, Any], dict[str, Any]]:
    config = yaml.safe_load((run_dir / "config.yaml").read_text(encoding="utf-8"))
    result = json.loads((run_dir / "metrics.json").read_text(encoding="utf-8"))
    return config, result


def _sets(result: dict[str, Any]) -> list[str]:
    return [d for d in SETS if result["datasets"].get(d, {}).get("status", "OK") == "OK"
            and "sentences" in result["datasets"].get(d, {})]


def complete_sizes(result: dict[str, Any]) -> dict[str, int]:
    return {d: min(result["datasets"][d]["full_sentences"], COMPLETE_CAP.get(d, math.inf)) for d in _sets(result)}


def _hours(sizes: dict[str, int], speeds: dict[str, float | None]) -> float | None:
    if any(not speeds.get(d) for d in sizes):
        return None
    return sum(n / speeds[d] for d, n in sizes.items()) / 3600


def runtime_rows(run_dir: Path, cache: ScoreCache) -> list[dict[str, Any]]:
    """One row per verifier that ran: speed per set, and CPU hours for this run's sample and for
    the complete sets."""
    config, result = _load(run_dir)
    sets = _sets(result)
    sample = {d: result["datasets"][d]["sentences"] for d in sets}
    complete = complete_sizes(result)
    walls = result.get("timing", {}).get("verifiers", {})
    rows = []
    for name, status in result["status"].items():
        if status.get("status") != "OK":
            continue
        settings = dict(config["verifiers"][name])
        if settings["kind"] == "api_judge":  # its model comes from the environment; metrics.json records it
            settings["model"] = result["verifiers"][name]["model"]
        identity = cache_identity(settings)
        speeds: dict[str, float | None] = {}
        for dataset in sets:
            measured = cache.get_speed(identity, CACHE_LABEL.get(dataset, dataset))
            speeds[dataset] = measured[0] if measured else None
        assumed = []
        if not speeds.get("ragtruth_validation") and speeds.get("ragtruth_test"):
            speeds["ragtruth_validation"] = speeds["ragtruth_test"]  # same domain and input lengths
            assumed.append("ragtruth_validation")
        rows.append({
            "verifier": name,
            "label": label(result, name),  # as in Table 3, with † for models trained on RAGTruth
            "params_m": params(result, name),
            "speeds": speeds,
            "assumed": assumed,
            "sample_sentences": sum(sample.values()),
            "sample_hours": _hours(sample, speeds),
            "complete_sentences": sum(complete.values()),
            "complete_hours": _hours(complete, speeds),
            "wall_seconds": walls.get(name, {}).get("wall_seconds"),
        })
    return rows


def duration(hours: float | None) -> str:
    if hours is None:
        return "—"
    minutes = round(hours * 60)
    if minutes < 60:
        return f"{minutes} min"
    if hours < 48:
        return f"{minutes // 60} h {minutes % 60:02d} min"
    return f"{hours / 24:.1f} days"


def _speed(value: float | None) -> str:
    return "—" if not value else (f"{value:.2f}" if value < 1 else f"{value:.1f}")


def write_runtime(out: Path, screening: Path, confirm: Path | None, cache_path: Path) -> list[Path]:
    """runtime.csv (every value) and runtime.md (the summary the README quotes)."""
    cache = ScoreCache(cache_path)
    screen = runtime_rows(screening, cache)
    confirmed = {row["verifier"]: row for row in runtime_rows(confirm, cache)} if confirm else {}
    _, screen_result = _load(screening)
    sets = _sets(screen_result)
    complete = complete_sizes(screen_result)
    screen.sort(key=lambda row: row["sample_hours"] if row["sample_hours"] is not None else math.inf)

    out.mkdir(parents=True, exist_ok=True)
    csv_path = out / "runtime.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["verifier", "label", "params_m",
                         *(f"sentences_per_second_{d}" for d in sets),
                         "screening_sentences", "screening_cpu_hours",
                         "confirmatory_sentences", "confirmatory_cpu_hours",
                         "complete_sentences", "complete_cpu_hours", "screening_wall_seconds", "assumed_speeds"])
        for row in screen:
            other = confirmed.get(row["verifier"], {})
            writer.writerow([row["verifier"], row["label"], row["params_m"],
                             *(row["speeds"].get(d) for d in sets),
                             row["sample_sentences"], row["sample_hours"],
                             other.get("sample_sentences"), other.get("sample_hours"),
                             row["complete_sentences"], row["complete_hours"], row["wall_seconds"],
                             ";".join(row["assumed"])])

    def total(rows: list[dict[str, Any]], key: str) -> float:
        return sum(row[key] or 0 for row in rows)

    confirm_n = next(iter(confirmed.values()))["sample_sentences"] if confirmed else 0
    lines = [
        "# Stage 1 run time",
        "",
        f"Screening run `{screening.as_posix()}`"
        + (f", confirmatory run `{confirm.as_posix()}`" if confirm else "") + ". "
        "Written by `scripts/07_runtime.py`.",
        "",
        "Speeds are sentences per second on the CPU, measured on the sentences each model actually "
        "computed (answers read back from the score cache are excluded). CPU time is the time to "
        "score that many sentences from an empty cache: sentences ÷ speed, summed over the sets. "
        "\"Complete sets\" is every sentence of "
        + ", ".join(f"{SHORT[d]} ({n:,})" for d, n in complete.items())
        + "; output-level HaluEval is capped at 2,000 per class, as in the GPU jobs.",
        "",
        "| Verifier | Params | Sentences/s, RAGTruth test | Slowest–fastest set | "
        f"Screening sample ({screen[0]['sample_sentences']:,} sent.) | "
        + (f"Confirmatory sample ({confirm_n:,} sent.) | " if confirmed else "")
        + f"Complete sets ({screen[0]['complete_sentences']:,} sent.) |",
        "| --- | --- | ---: | ---: | ---: | " + ("---: | " if confirmed else "") + "---: |",
    ]
    for row in screen:
        measured = [v for v in row["speeds"].values() if v]
        other = confirmed.get(row["verifier"])
        lines.append(
            f"| {row['label']} | {fmt_params(row['params_m'])} | {_speed(row['speeds'].get('ragtruth_test'))} | "
            f"{_speed(min(measured))}–{_speed(max(measured))} | {duration(row['sample_hours'])} | "
            + (f"{duration(other['sample_hours']) if other else ''} | " if confirmed else "")
            + f"{duration(row['complete_hours'])} |")
    lines.append(
        f"| **All {len(screen)} verifiers** | | | | **{duration(total(screen, 'sample_hours'))}** | "
        + (f"**{duration(total(list(confirmed.values()), 'sample_hours'))}** | " if confirmed else "")
        + f"**{duration(total(screen, 'complete_hours'))}** |")
    assumed = [row["label"] for row in screen if row["assumed"]]
    lines += [
        "",
        "Per set, median over verifiers (sentences/s): "
        + "; ".join(f"{SHORT[d]} {_median([r['speeds'].get(d) for r in screen if r['speeds'].get(d)]):.2f}"
                    for d in sets) + ".",
    ]
    if assumed:
        lines.append("RAGTruth validation speed was not recorded for " + ", ".join(assumed)
                     + "; its RAGTruth test speed is used instead.")
    timing = screen_result.get("timing", {})
    if timing.get("wall_seconds"):
        lines.append(f"Wall clock of the screening run: {duration(timing['wall_seconds'] / 3600)} "
                     f"({timing['started']} to {timing['finished']}).")
    lines.append("")
    md_path = out / "runtime.md"
    md_path.write_text("\n".join(lines), encoding="utf-8")
    return [csv_path, md_path]


def _median(values: list[float]) -> float:
    ordered = sorted(values)
    middle = len(ordered) // 2
    return ordered[middle] if len(ordered) % 2 else (ordered[middle - 1] + ordered[middle]) / 2
