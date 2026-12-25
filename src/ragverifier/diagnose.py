import csv
import json
import random
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import yaml

from .baselines import score_examples
from .data import load_all
from .llm import CachedChatClient
from .metrics import choose_threshold, compute_metrics, threshold_candidates
from .plots import write_charts
from .schema import REPORT_TYPES, Example
from .taxonomy import tag_unsupported
from .verifiers import ScoreCache, cache_only, release

TEST_SETS = ("ragtruth_test", "halu_eval", "halu_eval_single", "faithbench", "llm_aggrefact")


def _write_json(path: Path, value: Any) -> None:
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False), encoding="utf-8")


def _client(settings: dict[str, Any], results_dir: Path) -> CachedChatClient:
    """The response cache lives in the results directory, shared by all runs, so an
    interrupted run (or a later one over the same sample) reuses earlier answers."""
    return CachedChatClient(
        model_env=settings["model_env"],
        base_url_env=settings["base_url_env"],
        api_key_env=settings["api_key_env"],
        cache_path=results_dir / settings["cache_file"],
        timeout_seconds=float(settings.get("timeout_seconds", 120)),
    )


def _has_credentials(client: CachedChatClient) -> bool:
    return bool(client.model and client.api_key)


def _tag_examples(
    examples: list[Example], llm: CachedChatClient | None
) -> tuple[list[Example], Counter[str]]:
    tagged: list[Example] = []
    sources: Counter[str] = Counter()
    for example in examples:
        if example.supported:
            tagged.append(example)
            continue
        error_type, source = tag_unsupported(
            example.sentence, example.context, llm, example.passages or None)
        sources[source] += 1
        tagged.append(
            Example(
                example_id=example.example_id,
                dataset=example.dataset,
                split=example.split,
                context=example.context,
                sentence=example.sentence,
                supported=False,
                error_type=error_type,
                source_id=example.source_id,
            )
        )
    return tagged, sources


def _save_predictions(path: Path, examples: list[Example], scores: list[float], threshold: float) -> None:
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=[
                "example_id", "dataset", "source_id", "sentence", "supported",
                "error_type", "unsupported_score", "predicted_unsupported",
            ],
        )
        writer.writeheader()
        for example, score in zip(examples, scores, strict=True):
            writer.writerow(
                {
                    "example_id": example.example_id,
                    "dataset": example.dataset,
                    "source_id": example.source_id,
                    "sentence": example.sentence,
                    "supported": example.supported,
                    "error_type": example.error_type,
                    "unsupported_score": score,
                    "predicted_unsupported": score >= threshold,
                }
            )


def _save_audit_sample(
    path: Path,
    examples: list[Example],
    seed: int,
    sample_size: int,
) -> None:
    candidates = [item for item in examples if not item.supported]
    sample = random.Random(seed).sample(candidates, min(sample_size, len(candidates)))
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=[
                "example_id", "dataset", "source_id", "sentence", "context",
                "assigned_error_type", "human_error_type", "human_notes",
            ],
        )
        writer.writeheader()
        for item in sample:
            writer.writerow(
                {
                    "example_id": item.example_id,
                    "dataset": item.dataset,
                    "source_id": item.source_id,
                    "sentence": item.sentence,
                    "context": item.context,
                    "assigned_error_type": item.error_type,
                    "human_error_type": "",
                    "human_notes": "",
                }
            )


def _not_runnable_reason(
    settings: dict[str, Any],
    judge: CachedChatClient,
    judge_settings: dict[str, Any],
) -> str | None:
    if settings["kind"] == "api_judge" and not _has_credentials(judge):
        return (
            f"Set {judge_settings['model_env']} and {judge_settings['api_key_env']} "
            "to run the configured LLM judge."
        )
    if settings.get("requires_gpu") and not cache_only():  # cached GPU scores need no GPU
        import torch

        if not torch.cuda.is_available():
            size = f"{settings['params_m'] / 1000:.1f}B-parameter " if settings.get("params_m") else ""
            return f"Needs a CUDA GPU; a {size}model is impractical on CPU."
    return None


def _verifier_info(settings: dict[str, Any]) -> dict[str, Any]:
    fields = ("label", "kind", "model", "revision", "checkpoint", "params_m", "note", "trained_on_ragtruth")
    return {field: settings[field] for field in fields if settings.get(field) is not None}


def run(
    config_path: Path,
    debug: bool,
    per_class: int | dict[str, Any] | None = None,
    only: list[str] | None = None,
) -> Path:
    """Run Stage 1. `per_class` overrides sample.per_class; `only` keeps just those verifiers."""
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    config["debug"] = debug
    if per_class:
        config.setdefault("sample", {})["per_class"] = per_class
    if only:
        unknown = sorted(set(only) - set(config["verifiers"]))
        if unknown:
            raise ValueError(f"Unknown verifiers: {', '.join(unknown)}")
        config["verifiers"] = {name: config["verifiers"][name] for name in only}
    seed = int(config["seed"])
    data_dir = Path(config["data_dir"])
    started, clock = datetime.now(timezone.utc), time.perf_counter()
    run_name = started.strftime("01_diagnose_%Y%m%dT%H%M%SZ")
    run_dir = Path(config["results_dir"]) / run_name
    run_dir.mkdir(parents=True, exist_ok=False)
    (run_dir / "config.yaml").write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")

    full_sizes: dict[str, dict[str, int]] = {}
    datasets, unavailable = load_all(config, data_dir, full_sizes)
    sample = config.get("sample") or {}
    if isinstance(sample.get("per_class"), dict):
        sample_note = "class-balanced, per-set sizes in the table"
    elif sample.get("per_class"):
        sample_note = f"class-balanced, up to {sample['per_class']} per class"
    elif sample.get("max_sentences"):
        sample_note = f"random {sample['max_sentences']} sentences"
    else:
        sample_note = "all sentences"
    score_cache = ScoreCache(Path(config.get("score_cache", "results/score_cache.sqlite3")))
    tagger_settings = config["tagger"]
    tagger = _client(tagger_settings, Path(config["results_dir"]))
    judge_settings = config["llm_judge"]
    judge = _client(judge_settings, Path(config["results_dir"]))

    results: dict[str, Any] = {
        "sample": sample_note,
        "datasets": {},
        "verifiers": {},
        "tagger": {},
        "error_type_counts": {},
        "status": {},
        "metrics": {},
        # Wall clock of the run and of each verifier (loading, scoring every set, and cache reads).
        "timing": {"started": started.isoformat(timespec="seconds"), "verifiers": {}},
    }
    if _has_credentials(tagger):
        results["tagger"]["status"] = "rules + LLM"
        tagger_llm: CachedChatClient | None = tagger
    else:
        results["tagger"]["status"] = "rules only"
        results["tagger"]["reason"] = (
            f"{tagger_settings['model_env']} / {tagger_settings['api_key_env']} not set; "
            "rule-unresolved unsupported sentences are reported as UNRESOLVED."
        )
        tagger_llm = None

    test_sets: dict[str, list[Example]] = {}
    for name in TEST_SETS:
        if name in unavailable:
            results["datasets"][name] = {"status": "UNAVAILABLE", "reason": unavailable[name]}
            continue
        tagged, sources = _tag_examples(datasets[name], tagger_llm)
        test_sets[name] = tagged
        results["datasets"][name] = {
            "status": "OK",
            "sentences": len(tagged),
            "unsupported": sum(not item.supported for item in tagged),
            "full_sentences": full_sizes[name]["sentences"],
            "full_unsupported": full_sizes[name]["unsupported"],
        }
        results["tagger"][name] = dict(sources)
        results["error_type_counts"][name] = dict(
            Counter(item.error_type for item in tagged if not item.supported)
        )
    validation = datasets["ragtruth_validation"]
    results["datasets"]["ragtruth_validation"] = {
        "status": "OK",
        "sentences": len(validation),
        "unsupported": sum(not item.supported for item in validation),
        "full_sentences": full_sizes["ragtruth_validation"]["sentences"],
        "full_unsupported": full_sizes["ragtruth_validation"]["unsupported"],
    }
    _save_audit_sample(
        run_dir / "tagger_audit_200.csv",
        [item for examples in test_sets.values() for item in examples],
        seed,
        200,
    )

    for name, settings in config["verifiers"].items():
        if settings["kind"] == "api_judge" and judge.model:  # report the configured model
            settings = {**settings, "model": judge.model,
                        "label": f"{settings.get('label', 'LLM judge')} ({judge.model})"}
        results["verifiers"][name] = _verifier_info(settings)
        if not settings.get("enabled", False):
            results["status"][name] = {"status": "DISABLED"}
            continue
        if settings["kind"] == "incompatible":
            results["status"][name] = {"status": "INCOMPATIBLE", "reason": settings.get("reason", "")}
            continue
        reason = _not_runnable_reason(settings, judge, judge_settings)
        if reason:
            results["status"][name] = {"status": "NOT_RUN", "reason": reason}
            continue
        print(f"\n== {settings.get('label', name)} ==", flush=True)
        verifier_clock, computed = time.perf_counter(), 0
        try:
            val_scores, val_timing = score_examples(name, settings, validation, judge, score_cache, "validation")
            computed += val_timing.get("computed_sentences", 0)
            threshold = choose_threshold(
                [not item.supported for item in validation],
                val_scores,
                threshold_candidates(config),
            )
            dataset_metrics: dict[str, Any] = {}
            for dataset_name, examples in test_sets.items():
                scores, timing = score_examples(name, settings, examples, judge, score_cache, dataset_name)
                computed += timing.get("computed_sentences", 0)
                metrics = compute_metrics(examples, scores, threshold)
                _save_predictions(
                    run_dir / f"predictions_{name}_{dataset_name}.csv",
                    examples,
                    scores,
                    threshold,
                )
                dataset_metrics[dataset_name] = {**metrics, **timing}
                print(f"  [{name}] {dataset_name}: balanced accuracy "
                      f"{metrics['balanced_accuracy']:.3f}, AUROC {_fmt(metrics.get('auroc'))}", flush=True)
            results["metrics"][name] = dataset_metrics
            results["status"][name] = {"status": "OK"}
        except Exception as error:
            results["status"][name] = {
                "status": "FAILED",
                "error": f"{type(error).__name__}: {error}",
            }
            print(f"  [{name}] FAILED: {type(error).__name__}: {error}", flush=True)
        finally:
            release(name)
            results["timing"]["verifiers"][name] = {
                "wall_seconds": round(time.perf_counter() - verifier_clock, 1),
                "computed_sentences": computed,
            }
        _write_json(run_dir / "metrics.json", results)  # partial results survive a crash

    results["timing"]["finished"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
    results["timing"]["wall_seconds"] = round(time.perf_counter() - clock, 1)
    results["llm_judge_usage"] = judge.usage
    _write_json(run_dir / "metrics.json", results)
    _write_summary_csv(run_dir / "metrics.csv", results)
    report = _report(results)
    (run_dir / "stage1_table.md").write_text(report, encoding="utf-8")
    print(report)
    for chart in write_charts(results, run_dir):
        print(f"Chart: {chart}")
    print(f"\nRun artifacts: {run_dir.resolve()}")
    return run_dir


def _fmt(value: float | None) -> str:
    return "N/A" if value is None else f"{value:.3f}"


def _write_summary_csv(path: Path, result: dict[str, Any]) -> None:
    fields = [
        "verifier", "label", "model", "params_m", "dataset", "balanced_accuracy", "auroc",
        *(f"recall_{kind}" for kind in REPORT_TYPES),
        *(f"n_{kind}" for kind in REPORT_TYPES),
        "threshold", "sentences_per_second", "status", "error",
    ]
    info = result.get("verifiers", {})
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        for verifier, status in result["status"].items():
            identity = {
                "verifier": verifier,
                "label": info.get(verifier, {}).get("label", verifier),
                "model": info.get(verifier, {}).get("model", ""),
                "params_m": info.get(verifier, {}).get("params_m", ""),
            }
            if verifier not in result["metrics"]:
                writer.writerow({
                    **identity,
                    "status": status["status"],
                    "error": status.get("error", status.get("reason", "")),
                })
                continue
            for dataset, metrics in result["metrics"][verifier].items():
                row = {
                    **identity,
                    "dataset": dataset,
                    "balanced_accuracy": metrics["balanced_accuracy"],
                    "auroc": metrics.get("auroc"),
                    "threshold": metrics["threshold"],
                    "sentences_per_second": metrics.get("sentences_per_second"),
                    "status": status["status"],
                }
                for kind in REPORT_TYPES:
                    row[f"recall_{kind}"] = metrics["error_type_recall"][kind]
                    row[f"n_{kind}"] = metrics["error_type_counts"][kind]
                writer.writerow(row)


def _report(result: dict[str, Any]) -> str:
    lines = [
        "## Evaluation sets", "",
        f"Evaluated sample: {result.get('sample', 'all sentences')}.", "",
        "| Dataset | Status | Sentences (full set) | Unsupported (full set) | Evaluated | Evaluated unsupported |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for name, info in result["datasets"].items():
        if info["status"] != "OK":
            lines.append(f"| {name} | {info['status']}: {info['reason'].splitlines()[0]} | — | — | — | — |")
            continue
        full, full_bad = info.get("full_sentences", info["sentences"]), info.get("full_unsupported", info["unsupported"])
        share = full_bad / full if full else 0.0
        lines.append(f"| {name} | OK | {full:,} | {full_bad:,} ({share:.1%}) | "
                     f"{info['sentences']:,} | {info['unsupported']:,} |")

    lines += ["", f"## Error types of unsupported sentences (tagger: {result['tagger']['status']})", ""]
    lines += ["| Dataset | " + " | ".join(REPORT_TYPES) + " |", "| --- |" + " --- |" * len(REPORT_TYPES)]
    for name, counts in result["error_type_counts"].items():
        total = sum(counts.values()) or 1
        cells = [f"{counts.get(kind, 0)} ({counts.get(kind, 0) / total:.1%})" for kind in REPORT_TYPES]
        lines.append(f"| {name} | " + " | ".join(cells) + " |")

    lines += ["", "## Verifier recall by error type (n unsupported in parentheses)", ""]
    columns = ["Verifier", "Params", "Dataset", *REPORT_TYPES, "Balanced accuracy", "AUROC", "Sentences/s"]
    lines += ["| " + " | ".join(columns) + " |", "| " + " | ".join("---" for _ in columns) + " |"]
    info = result.get("verifiers", {})
    for verifier, status in result["status"].items():
        label = info.get(verifier, {}).get("label", verifier)
        params = info.get(verifier, {}).get("params_m")
        size = (f"{params / 1000:.1f}B" if params >= 1000 else f"{params}M") if params else "—"
        if verifier not in result["metrics"]:
            reason = status.get("error", status.get("reason", ""))
            lines.append(f"| {label} | {size} | {status['status']}: {reason} |" + " — |" * (len(columns) - 3))
            continue
        for dataset, metrics in result["metrics"][verifier].items():
            recalls, counts = metrics["error_type_recall"], metrics["error_type_counts"]
            values = [
                f"{recalls[kind]:.3f} ({counts[kind]})" if recalls[kind] is not None else "N/A"
                for kind in REPORT_TYPES
            ]
            speed = metrics.get("sentences_per_second")
            lines.append("| " + " | ".join([
                label, size, dataset, *values, f"{metrics['balanced_accuracy']:.3f}",
                _fmt(metrics.get("auroc")), f"{speed:.1f}" if speed else "cached",
            ]) + " |")
    notes = [f"- {entry['label']}: {entry['note']}" for entry in info.values() if entry.get("note")]
    if notes:
        lines += ["", "Notes:", "", *notes]
    timing = result.get("timing", {})
    if timing.get("wall_seconds") is not None:
        lines += ["", "## Run time", "",
                  f"Started {timing['started']}, finished {timing['finished']} (UTC): "
                  f"{_duration(timing['wall_seconds'])} wall clock.", "",
                  "| Verifier | Wall clock | Sentences computed (rest read from the score cache) |",
                  "| --- | --- | --- |"]
        for verifier, entry in timing["verifiers"].items():
            label = info.get(verifier, {}).get("label", verifier)
            lines.append(f"| {label} | {_duration(entry['wall_seconds'])} | {entry['computed_sentences']:,} |")
    return "\n".join(lines) + "\n"


def _duration(seconds: float) -> str:
    minutes, rest = divmod(round(seconds), 60)
    hours, minutes = divmod(minutes, 60)
    return f"{hours} h {minutes:02d} min" if hours else f"{minutes} min {rest:02d} s"
