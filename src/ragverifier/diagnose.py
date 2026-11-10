import csv
import json
import os
import random
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import yaml

from .baselines import score_examples
from .data import load_all
from .llm import CachedChatClient
from .metrics import choose_threshold, compute_metrics
from .schema import Example
from .taxonomy import rule_tag, tag_unsupported


def _write_json(path: Path, value: Any) -> None:
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False), encoding="utf-8")


def _tag_examples(examples: list[Example], llm: CachedChatClient) -> list[Example]:
    tagged: list[Example] = []
    for example in examples:
        if example.supported:
            tagged.append(example)
            continue
        error_type, _ = tag_unsupported(example.sentence, example.context, llm)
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
    return tagged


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


def run(config_path: Path, debug: bool) -> Path:
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    if debug:
        config["debug_examples"] = 100
    seed = int(config["seed"])
    data_dir = Path(config["data_dir"])
    run_name = datetime.now(timezone.utc).strftime("01_diagnose_%Y%m%dT%H%M%SZ")
    run_dir = Path(config["results_dir"]) / run_name
    run_dir.mkdir(parents=True, exist_ok=False)
    config_copy = dict(config)
    config_copy["debug"] = debug
    (run_dir / "config.yaml").write_text(
        yaml.safe_dump(config_copy, sort_keys=False), encoding="utf-8"
    )

    datasets = load_all(config, data_dir)
    tagger_settings = config["tagger"]
    tagger = CachedChatClient(
        model_env=tagger_settings["model_env"],
        base_url_env=tagger_settings["base_url_env"],
        api_key_env=tagger_settings["api_key_env"],
        cache_path=run_dir / tagger_settings["cache_file"],
    )
    judge_settings = config["llm_judge"]
    judge = CachedChatClient(
        model_env=judge_settings["model_env"],
        base_url_env=judge_settings["base_url_env"],
        api_key_env=judge_settings["api_key_env"],
        cache_path=run_dir / judge_settings["cache_file"],
    )

    datasets["ragtruth_test"] = _tag_examples(datasets["ragtruth_test"], tagger)
    datasets["halu_eval"] = _tag_examples(datasets["halu_eval"], tagger)
    datasets["llm_aggrefact"] = _tag_examples(datasets["llm_aggrefact"], tagger)
    all_test = datasets["ragtruth_test"] + datasets["halu_eval"] + datasets["llm_aggrefact"]
    _save_audit_sample(run_dir / "tagger_audit_200.csv", all_test, seed, 200)

    results: dict[str, Any] = {
        "status": {},
        "metrics": {},
        "tagger_rule_coverage": {},
    }
    for dataset_name in ("ragtruth_test", "halu_eval", "llm_aggrefact"):
        results["tagger_rule_coverage"][dataset_name] = {
            "unresolved": sum(
                1 for item in datasets[dataset_name]
                if not item.supported and rule_tag(item.sentence, item.context) is None
            ),
            "unsupported": sum(not item.supported for item in datasets[dataset_name]),
        }

    validation = datasets["ragtruth_validation"]
    test_sets = {
        key: datasets[key] for key in ("ragtruth_test", "halu_eval", "llm_aggrefact")
    }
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
        if name == "llm_judge" and (not judge.model or not judge.api_key):
            results["status"][name] = {
                "status": "FAILED",
                "error": (
                    f"Set {judge_settings['model_env']} and "
                    f"{judge_settings['api_key_env']} to run the configured LLM judge."
                ),
            }
            continue
        if name == "alignscore" and not baseline_config.get("checkpoint"):
            results["status"][name] = {
                "status": "FAILED",
                "error": "Set baselines.alignscore.checkpoint to the official checkpoint file.",
            }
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
    (run_dir / "stage1_table.md").write_text(_table(results), encoding="utf-8")
    print(_table(results))
    print(f"\nRun artifacts: {run_dir.resolve()}")
    return run_dir


def _write_summary_csv(path: Path, result: dict[str, Any]) -> None:
    fields = ["verifier", "dataset", "balanced_accuracy", *(
        f"recall_{kind}" for kind in ("NUMERIC", "ENTITY", "NEGATION", "MULTI_PASSAGE", "OTHER")
    ), "status", "error"]
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        for verifier, status in result["status"].items():
            if verifier not in result["metrics"]:
                writer.writerow({"verifier": verifier, "status": status["status"], "error": status.get("error", status.get("reason", ""))})
                continue
            for dataset, metrics in result["metrics"][verifier].items():
                row = {
                    "verifier": verifier,
                    "dataset": dataset,
                    "balanced_accuracy": metrics["balanced_accuracy"],
                    "status": status["status"],
                }
                for kind, recall in metrics["error_type_recall"].items():
                    row[f"recall_{kind}"] = recall
                writer.writerow(row)


def _table(result: dict[str, Any]) -> str:
    columns = ["Verifier", "Dataset", "NUMERIC", "ENTITY", "NEGATION", "MULTI_PASSAGE", "OTHER", "Balanced accuracy"]
    lines = ["| " + " | ".join(columns) + " |", "| " + " | ".join("---" for _ in columns) + " |"]
    for verifier, status in result["status"].items():
        if verifier not in result["metrics"]:
            reason = status.get("error", status.get("reason", ""))
            lines.append(f"| {verifier} ({status['status']}: {reason}) | — | — | — | — | — | — | — |")
            continue
        for dataset, metrics in result["metrics"][verifier].items():
            recalls = metrics["error_type_recall"]
            values = [
                f"{recalls[kind]:.3f}" if recalls[kind] is not None else "N/A"
                for kind in ("NUMERIC", "ENTITY", "NEGATION", "MULTI_PASSAGE", "OTHER")
            ]
            lines.append(
                "| " + " | ".join(
                    [verifier, dataset, *values, f"{metrics['balanced_accuracy']:.3f}"]
                ) + " |"
            )
    return "\n".join(lines)
