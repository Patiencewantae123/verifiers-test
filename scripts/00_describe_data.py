"""Describe the Stage 1 datasets: per-sentence CSVs, a summary table, and charts."""
import argparse
import csv
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any

import yaml

from ragverifier.data import _halu_eval_examples, _ragtruth_examples, _read_jsonl
from ragverifier.plots import write_dataset_charts
from ragverifier.schema import Example

HALUEVAL_TASKS = {"qa": "QA", "dialogue": "Dialogue", "summarization": "Summarization"}


def _tally(examples: list[Example], key: Any) -> dict[str, dict[str, int]]:
    counts: dict[str, dict[str, int]] = {}
    for example in examples:
        bucket = counts.setdefault(key(example), {"sentences": 0, "unsupported": 0})
        bucket["sentences"] += 1
        bucket["unsupported"] += not example.supported
    return counts


def _write_sentences(path: Path, rows: list[dict[str, Any]]) -> list[Path]:
    """Write the same rows as CSV and as a JSON array (one record per line)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    json_path = path.with_suffix(".json")
    with json_path.open("w", encoding="utf-8") as file:
        file.write("[\n")
        file.write(",\n".join(json.dumps(row, ensure_ascii=False) for row in rows))
        file.write("\n]\n")
    return [path, json_path]


def _summary_markdown(summary: dict[str, Any]) -> str:
    lines = ["# Dataset overview", ""]
    for dataset, title in (("ragtruth", "RAGTruth (train + test)"), ("halu_eval", "HaluEval")):
        info = summary[dataset]
        lines += [f"## {title}", "", f"{info['sentences']:,} sentences, "
                  f"{info['unsupported']:,} unsupported ({info['unsupported'] / info['sentences']:.1%})", ""]
        for group, label in (("by_split", "Split"), ("by_task", "Task"), ("by_model", "Generator model")):
            if group not in info:
                continue
            lines += [f"| {label} | Sentences | Unsupported |", "| --- | --- | --- |"]
            for name, counts in info[group].items():
                share = counts["unsupported"] / counts["sentences"]
                lines.append(f"| {name} | {counts['sentences']:,} | {counts['unsupported']:,} ({share:.1%}) |")
            lines.append("")
    spans = summary["ragtruth"]["span_types"]
    lines += ["## RAGTruth annotated span types", "", "| Type | Spans |", "| --- | --- |"]
    lines += [f"| {name} | {count:,} |" for name, count in spans.items()]
    lines += ["", f"Spans marked implicit_true (excluded): {summary['ragtruth']['implicit_true_spans']:,}", ""]
    return "\n".join(lines)


def main() -> None:
    sys.stdout.reconfigure(errors="replace")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/01_diagnose.yaml"))
    parser.add_argument("--out", type=Path, default=Path("results/data_overview"))
    args = parser.parse_args()
    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    data_dir = Path(config["data_dir"])

    ragtruth = _ragtruth_examples(data_dir, config)  # downloads the pinned files if missing
    halu = _halu_eval_examples(data_dir, config)
    responses = _read_jsonl(data_dir / "ragtruth" / "response.jsonl")
    task_of = {
        str(row["source_id"]): row.get("task_type", "unknown")
        for row in _read_jsonl(data_dir / "ragtruth" / "source_info.jsonl")
    }
    model_of = {str(row["id"]): row.get("model", "unknown") for row in responses}

    def ragtruth_model(example: Example) -> str:
        return model_of[example.example_id.split(":")[1]]

    def halu_task(example: Example) -> str:
        return HALUEVAL_TASKS.get(example.source_id.split(":")[0], example.source_id.split(":")[0])

    labels = [label for row in responses for label in row.get("labels", [])]
    summary = {
        "ragtruth": {
            "sentences": len(ragtruth),
            "unsupported": sum(not e.supported for e in ragtruth),
            "by_split": _tally(ragtruth, lambda e: e.split),
            "by_task": _tally(ragtruth, lambda e: task_of[e.source_id]),
            "by_model": _tally(ragtruth, ragtruth_model),
            "span_types": dict(Counter(
                label.get("label_type", "unknown") for label in labels if not label.get("implicit_true")
            ).most_common()),
            "implicit_true_spans": sum(bool(label.get("implicit_true")) for label in labels),
        },
        "halu_eval": {
            "sentences": len(halu),
            "unsupported": sum(not e.supported for e in halu),
            "by_task": _tally(halu, halu_task),
        },
    }

    processed = data_dir / "processed"
    written = _write_sentences(processed / "ragtruth_sentences.csv", [
        {"example_id": e.example_id, "split": e.split, "task": task_of[e.source_id],
         "model": ragtruth_model(e), "source_id": e.source_id, "supported": e.supported,
         "sentence": e.sentence}
        for e in ragtruth
    ])
    written += _write_sentences(processed / "halueval_sentences.csv", [
        {"example_id": e.example_id, "split": e.split, "task": halu_task(e),
         "source_id": e.source_id, "supported": e.supported, "sentence": e.sentence}
        for e in halu
    ])

    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "data_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    report = _summary_markdown(summary)
    (args.out / "data_summary.md").write_text(report, encoding="utf-8")
    print(report)
    for path in written:
        print(f"Sentences: {path}")
    for chart in write_dataset_charts(summary, args.out):
        print(f"Chart: {chart}")


if __name__ == "__main__":
    main()
