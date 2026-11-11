import csv
import importlib.util
import json
import random
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import yaml

from .baselines import score_examples
from .data import load_all
from .llm import CachedChatClient
from .metrics import choose_threshold, compute_metrics
from .plots import write_charts
from .schema import REPORT_TYPES, Example
from .taxonomy import tag_unsupported

TEST_SETS = ("ragtruth_test", "halu_eval", "llm_aggrefact")
# Python package each verifier imports; a missing package means it cannot run here.
_VERIFIER_PACKAGES = {"alignscore": "alignscore", "minicheck": "minicheck"}


def _write_json(path: Path, value: Any) -> None:
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False), encoding="utf-8")


def _client(settings: dict[str, Any], run_dir: Path) -> CachedChatClient:
    return CachedChatClient(
        model_env=settings["model_env"],
        base_url_env=settings["base_url_env"],
        api_key_env=settings["api_key_env"],
        cache_path=run_dir / settings["cache_file"],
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
        error_type, source = tag_unsupported(example.sentence, example.context, llm)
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
    name: str,
    baseline_config: dict[str, Any],
    judge: CachedChatClient,
    judge_settings: dict[str, Any],
) -> str | None:
    if name == "llm_judge" and not _has_credentials(judge):
        return (
            f"Set {judge_settings['model_env']} and {judge_settings['api_key_env']} "
            "to run the configured LLM judge."
        )
    package = _VERIFIER_PACKAGES.get(name)
    if package and importlib.util.find_spec(package) is None:
        return f"Python package `{package}` is not installed (see README setup)."
    if name == "alignscore" and not baseline_config.get("checkpoint"):
        return "Set baselines.alignscore.checkpoint to the official checkpoint file."
    return None


def run(config_path: Path, debug: bool) -> Path:
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    config["debug"] = debug
    seed = int(config["seed"])
    data_dir = Path(config["data_dir"])
    run_name = datetime.now(timezone.utc).strftime("01_diagnose_%Y%m%dT%H%M%SZ")
    run_dir = Path(config["results_dir"]) / run_name
    run_dir.mkdir(parents=True, exist_ok=False)
    (run_dir / "config.yaml").write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")

    datasets, unavailable = load_all(config, data_dir)
    tagger_settings = config["tagger"]
    tagger = _client(tagger_settings, run_dir)
    judge_settings = config["llm_judge"]
    judge = _client(judge_settings, run_dir)

    results: dict[str, Any] = {
        "datasets": {},
        "tagger": {},
        "error_type_counts": {},
        "status": {},
        "metrics": {},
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
    }
    _save_audit_sample(
        run_dir / "tagger_audit_200.csv",
        [item for examples in test_sets.values() for item in examples],
        seed,
        200,
    )

    for name, baseline_config in config["baselines"].items():
        if not baseline_config.get("enabled", False):
            results["status"][name] = {"status": "DISABLED"}
            continue
        if name == "selfcheckgpt":
            results["status"][name] = {
                "status": "INCOMPATIBLE",
                "reason": (
                    "Official SelfCheckGPT inputs are sampled generations, not the "
                    "retrieved passages available in this task."
                ),
            }
            continue
        reason = _not_runnable_reason(name, baseline_config, judge, judge_settings)
        if reason:
            results["status"][name] = {"status": "NOT_RUN", "reason": reason}
            continue
        try:
            val_scores, _ = score_examples(name, validation, config, judge)
            threshold = choose_threshold(
                [not item.supported for item in validation],
                val_scores,
                int(config["validation"]["threshold_candidates"]),
            )
            dataset_metrics: dict[str, Any] = {}
            for dataset_name, examples in test_sets.items():
                scores, timing = score_examples(name, examples, config, judge)
                metrics = compute_metrics(examples, scores, threshold)
                _save_predictions(
                    run_dir / f"predictions_{name}_{dataset_name}.csv",
                    examples,
                    scores,
                    threshold,
                )
                dataset_metrics[dataset_name] = {**metrics, **timing}
            results["metrics"][name] = dataset_metrics
            results["status"][name] = {"status": "OK"}
        except Exception as error:
            results["status"][name] = {
                "status": "FAILED",
                "error": f"{type(error).__name__}: {error}",
            }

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


def _write_summary_csv(path: Path, result: dict[str, Any]) -> None:
    fields = [
        "verifier", "dataset", "balanced_accuracy",
        *(f"recall_{kind}" for kind in REPORT_TYPES),
        *(f"n_{kind}" for kind in REPORT_TYPES),
        "threshold", "status", "error",
    ]
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        for verifier, status in result["status"].items():
            if verifier not in result["metrics"]:
                writer.writerow({
                    "verifier": verifier,
                    "status": status["status"],
                    "error": status.get("error", status.get("reason", "")),
                })
                continue
            for dataset, metrics in result["metrics"][verifier].items():
                row = {
                    "verifier": verifier,
                    "dataset": dataset,
                    "balanced_accuracy": metrics["balanced_accuracy"],
                    "threshold": metrics["threshold"],
                    "status": status["status"],
                }
                for kind in REPORT_TYPES:
                    row[f"recall_{kind}"] = metrics["error_type_recall"][kind]
                    row[f"n_{kind}"] = metrics["error_type_counts"][kind]
                writer.writerow(row)


def _report(result: dict[str, Any]) -> str:
    lines = ["## Evaluation sets", "", "| Dataset | Status | Sentences | Unsupported |", "| --- | --- | --- | --- |"]
    for name, info in result["datasets"].items():
        if info["status"] != "OK":
            lines.append(f"| {name} | {info['status']}: {info['reason'].splitlines()[0]} | — | — |")
            continue
        share = info["unsupported"] / info["sentences"] if info["sentences"] else 0.0
        lines.append(f"| {name} | OK | {info['sentences']} | {info['unsupported']} ({share:.1%}) |")

    lines += ["", f"## Error types of unsupported sentences (tagger: {result['tagger']['status']})", ""]
    lines += ["| Dataset | " + " | ".join(REPORT_TYPES) + " |", "| --- |" + " --- |" * len(REPORT_TYPES)]
    for name, counts in result["error_type_counts"].items():
        total = sum(counts.values()) or 1
        cells = [f"{counts.get(kind, 0)} ({counts.get(kind, 0) / total:.1%})" for kind in REPORT_TYPES]
        lines.append(f"| {name} | " + " | ".join(cells) + " |")

    lines += ["", "## Verifier recall by error type (n unsupported in parentheses)", ""]
    columns = ["Verifier", "Dataset", *REPORT_TYPES, "Balanced accuracy"]
    lines += ["| " + " | ".join(columns) + " |", "| " + " | ".join("---" for _ in columns) + " |"]
    for verifier, status in result["status"].items():
        if verifier not in result["metrics"]:
            reason = status.get("error", status.get("reason", ""))
            lines.append(f"| {verifier} | {status['status']}: {reason} |" + " — |" * (len(columns) - 2))
            continue
        for dataset, metrics in result["metrics"][verifier].items():
            recalls, counts = metrics["error_type_recall"], metrics["error_type_counts"]
            values = [
                f"{recalls[kind]:.3f} ({counts[kind]})" if recalls[kind] is not None else "N/A"
                for kind in REPORT_TYPES
            ]
            lines.append(
                "| " + " | ".join([verifier, dataset, *values, f"{metrics['balanced_accuracy']:.3f}"]) + " |"
            )
    return "\n".join(lines) + "\n"
