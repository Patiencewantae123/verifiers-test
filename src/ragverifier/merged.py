"""One tidy table per run: every sentence of every evaluation set with all verifiers' scores.

Each `predictions_<verifier>_<set>.csv` repeats the sentence, label and error type. This joins
them into one row per (set, sentence), after checking that those columns agree across
verifiers, adds the task and generating model, and lists each source document once in a
separate contexts file (documents are long and shared by many sentences).
"""
import json
from pathlib import Path
from typing import Any

import pandas as pd

from .paper_layout import KINDS, SHORT, fmt_params, params
from .schema import display_label, trained_on_ragtruth

SETS = ("ragtruth_test", "halu_eval", "halu_eval_single", "faithbench")
SHARED = ["example_id", "dataset", "source_id", "sentence", "supported", "error_type"]
FAMILY = {name: family.rstrip("†") for family, names in KINDS for name in names}


def verifier_order(result: dict[str, Any]) -> list[str]:
    """Verifiers that produced scores, in the paper's family order."""
    done = [name for name, status in result.get("status", {}).items() if status.get("status") == "OK"]
    ranked = [name for _, names in KINDS for name in names if name in done]
    return ranked + [name for name in done if name not in ranked]


def merge_run(run: Path, meta: pd.DataFrame | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(sentences with one score and one flag column per verifier, one row per verifier).

    `meta` (optional, from `output_meta`) has `output_id`, `task` and `generator` columns.
    """
    result = json.loads((run / "metrics.json").read_text(encoding="utf-8"))
    names = verifier_order(result)
    blocks = []
    for eval_set in SETS:
        shared, scores, flags = None, {}, {}
        for name in names:
            path = run / f"predictions_{name}_{eval_set}.csv"
            if not path.exists():
                continue
            frame = pd.read_csv(path, dtype={"source_id": str}, keep_default_na=False)
            if frame["example_id"].duplicated().any():
                raise ValueError(f"{path.name}: duplicate example_id")
            frame = frame.set_index("example_id", drop=False).sort_index()
            if shared is None:
                shared, first = frame[SHARED], path.name
            elif not frame[SHARED].equals(shared):
                raise ValueError(f"{path.name} and {first} disagree on sentences or labels")
            scores[f"score_{name}"] = frame["unsupported_score"].astype(float)  # unrounded: some judges score near 0
            flags[f"flag_{name}"] = frame["predicted_unsupported"].astype(str).eq("True").astype(int)
        if shared is None:
            continue
        block = shared.reset_index(drop=True).copy()
        block.insert(0, "eval_set", eval_set)
        block.insert(1, "eval_set_name", SHORT[eval_set])
        block["label"] = block.pop("supported").astype(str).map({"True": "supported", "False": "unsupported"})
        block["is_unsupported"] = (block["label"] == "unsupported").astype(int)
        columns = {**scores, **flags}
        block = pd.concat([block, pd.DataFrame({k: v.to_numpy() for k, v in columns.items()})], axis=1)
        blocks.append(block)
    merged = pd.concat(blocks, ignore_index=True)
    if meta is not None:
        found = meta.set_index("output_id")
        outputs = output_id(merged["example_id"])
        merged["task"] = outputs.map(found["task"]).fillna("")
        merged["generator"] = outputs.map(found["generator"]).fillna("")
    else:
        merged["task"], merged["generator"] = "", ""
    front = ["eval_set", "eval_set_name", "example_id", "dataset", "source_id", "task", "generator",
             "sentence", "label", "is_unsupported", "error_type"]
    score_columns = [f"score_{n}" for n in names if f"score_{n}" in merged]
    flag_columns = [f"flag_{n}" for n in names if f"flag_{n}" in merged]
    merged = merged[front + score_columns + flag_columns]
    return merged, verifier_table(result, [c[len("score_"):] for c in score_columns])


def verifier_table(result: dict[str, Any], names: list[str]) -> pd.DataFrame:
    rows = []
    for name in names:
        info = result["verifiers"].get(name, {})
        per_set = result["metrics"].get(name, {})
        # One threshold, tuned on RAGTruth validation and reused on every set.
        thresholds = {m["threshold"] for m in per_set.values() if m.get("threshold") is not None}
        if len(thresholds) > 1:
            raise ValueError(f"{name}: different thresholds across sets")
        row = {
            "verifier": name,
            "name": display_label(info, name),
            "family": FAMILY.get(name, ""),
            "params": fmt_params(params(result, name)),
            "model": info.get("model", ""),
            "revision": info.get("revision", ""),
            "trained_on_ragtruth": "yes" if trained_on_ragtruth(info) else "no",
            "threshold": thresholds.pop() if thresholds else None,
        }
        for eval_set in SETS:
            row[f"auroc_{eval_set}"] = round(per_set.get(eval_set, {}).get("auroc", float("nan")), 4)
        rows.append(row)
    return pd.DataFrame(rows)


def output_id(example_id: pd.Series) -> pd.Series:
    """The generated output a sentence belongs to: its example ID without the sentence index."""
    return example_id.str.rsplit(":", n=1).str[0]


def output_meta(processed: Path, data_dir: Path) -> pd.DataFrame:
    """Task and generating model per output, from the processed sentence files and FaithBench."""
    frames = []
    ragtruth = processed / "ragtruth_sentences.csv"
    if ragtruth.exists():
        frame = pd.read_csv(ragtruth, usecols=["example_id", "task", "model"], keep_default_na=False)
        frames.append(frame.rename(columns={"model": "generator"}))
    halueval = processed / "halueval_sentences.csv"
    if halueval.exists():  # HaluEval does not record which model wrote each answer
        frame = pd.read_csv(halueval, usecols=["example_id", "task"], keep_default_na=False)
        frames.append(frame.assign(generator=""))
    frames = [frame.assign(output_id=output_id(frame.pop("example_id"))) for frame in frames]
    rows = []
    for path in sorted((data_dir / "faithbench").glob("batch_*.json")):
        batch = path.stem.split("_", 1)[1]
        for sample in json.loads(path.read_text(encoding="utf-8"))["samples"]:
            rows.append({"output_id": f"faithbench:{batch}:{sample['sample_id']}", "task": "Summary",
                         "generator": (sample.get("metadata") or {}).get("summarizer", "")})
    frames.append(pd.DataFrame(rows, columns=["output_id", "task", "generator"]))
    meta = pd.concat(frames, ignore_index=True).drop_duplicates()
    if meta["output_id"].duplicated().any():
        raise ValueError("an output has more than one task or generator")
    return meta


def contexts(config: dict[str, Any], data_dir: Path, wanted: set[tuple[str, str]]) -> pd.DataFrame:
    """The verifier's evidence for each (dataset, source_id) in `wanted`, one row per source."""
    from .data import _faithbench_examples, _halu_eval_examples, _ragtruth_examples

    found: dict[tuple[str, str], str] = {}
    loaders = {"ragtruth": _ragtruth_examples, "halu_eval": _halu_eval_examples,
               "faithbench": _faithbench_examples}
    for dataset, loader in loaders.items():
        if not any(key[0] == dataset for key in wanted):
            continue
        for item in loader(data_dir, config):
            key = (item.dataset, str(item.source_id))
            if key not in wanted:
                continue
            if found.setdefault(key, item.context) != item.context:
                raise ValueError(f"{key}: sentences of one source have different contexts")
    missing = wanted - set(found)
    if missing:
        raise ValueError(f"no context for {len(missing)} sources, e.g. {sorted(missing)[:3]}")
    rows = [{"dataset": d, "source_id": s, "context": found[(d, s)]} for d, s in sorted(wanted)]
    return pd.DataFrame(rows)


def write_merged(out: Path, runs: dict[str, Path], config: dict[str, Any], data_dir: Path,
                 processed: Path) -> list[Path]:
    """Write `<tier>_all_sets.csv` and `<tier>_verifiers.csv` per run, plus a README."""
    from .paper import DATASET_INFO

    meta = output_meta(processed, data_dir)
    tables = {tier: merge_run(run, meta) for tier, run in runs.items()}
    wanted = {key for merged, _ in tables.values() for key in zip(merged["dataset"], merged["source_id"])}
    found = contexts(config, data_dir, wanted).set_index(["dataset", "source_id"])["context"]
    out.mkdir(parents=True, exist_ok=True)
    written = []
    for tier, (merged, verifiers) in tables.items():
        merged["context"] = [found[key] for key in zip(merged["dataset"], merged["source_id"])]
        for name, frame in ((f"{tier}_all_sets.csv", merged), (f"{tier}_verifiers.csv", verifiers)):
            frame.to_csv(out / name, index=False, encoding="utf-8", lineterminator="\n")
            written.append(out / name)
    readme = out / "README.md"
    readme.write_text(_readme(tables, runs, DATASET_INFO), encoding="utf-8")
    return [readme, *written]


def _readme(tables: dict[str, tuple[pd.DataFrame, pd.DataFrame]], runs: dict[str, Path],
            info: dict[str, tuple[str, str, str, str]]) -> str:
    lines = [
        "# Merged predictions", "",
        "Every evaluated sentence from every evaluation set in one table per run, with each verifier's "
        "score and flag side by side and the evidence document the verifiers saw. Built by "
        "`scripts/first_run/collect_outputs.py` (`ragverifier.merged`) from the per-verifier "
        "`predictions_<verifier>_<set>.csv` files, after checking that all verifiers scored the same "
        "sentences with the same labels.", "",
    ]
    for tier, (merged, verifiers) in tables.items():
        lines += [f"## `{tier}_all_sets.csv`", "",
                  f"From `{runs[tier].as_posix()}`: {len(merged):,} rows, {len(verifiers)} verifiers "
                  f"(listed in `{tier}_verifiers.csv`).", "",
                  "| Set | Sentences | Unsupported | Labels | Licence |", "| --- | --- | --- | --- | --- |"]
        for eval_set, rows in merged.groupby("eval_set", sort=False):
            _, _, labels, licence = info[eval_set]
            lines.append(f"| `{eval_set}` ({SHORT[eval_set]}) | {len(rows):,} | {int(rows['is_unsupported'].sum()):,} "
                         f"| {labels} | {licence} |")
        lines.append("")
    lines += [
        "Each set is class-balanced and drawn with a fixed seed. The two HaluEval sets overlap: "
        "`halu_eval_single` keeps only items whose outputs are one sentence, so a sentence can appear "
        "in both (same `example_id`, different `eval_set`). Count rows per `eval_set`, not per "
        "`example_id`.", "",
        "## Columns", "",
        "| Column | Meaning |", "| --- | --- |",
        "| `eval_set` | Evaluation set key, as in the paper's tables and `metrics.csv` |",
        "| `eval_set_name` | Readable set name |",
        "| `example_id` | Sentence ID: `<dataset>:<output>:<sentence index>` |",
        "| `dataset` | Source corpus (`ragtruth`, `halu_eval`, `faithbench`) |",
        "| `source_id` | Source document or item; sentences with the same one share `context` |",
        "| `task` | Task as named by the source corpus (RAGTruth: QA, Summary, Data2txt; HaluEval: "
        "QA, Dialogue, Summarization; FaithBench: Summary) |",
        "| `generator` | Model that wrote the output (RAGTruth, FaithBench). Empty for HaluEval, "
        "which does not record it per answer |",
        "| `sentence` | The sentence that was verified |",
        "| `label` | Gold label: `supported` or `unsupported` |",
        "| `is_unsupported` | The same label as 1/0 (1 = hallucinated) |",
        "| `error_type` | Error type from the rule-based tagger (`SUPPORTED` for supported sentences; "
        "`NUMERIC`, `ENTITY`, `NEGATION`, or `UNRESOLVED` when no rule applied) |",
        "| `score_<verifier>` | Unsupported score in [0, 1]; higher = more likely hallucinated |",
        "| `flag_<verifier>` | 1 if the score is at or above that verifier's threshold, tuned on "
        "RAGTruth validation (`threshold` in the verifiers file) and applied unchanged to every set |",
        "| `context` | The evidence the verifiers saw (QA keeps its question; HaluEval dialogue keeps "
        "its history) |", "",
        "## Verifiers files", "",
        "One row per verifier: `verifier` (the key used in the column names), `name`, `family`, "
        "`params`, `model`, `revision` (pinned weights), `trained_on_ragtruth` (if yes, its RAGTruth "
        "scores are not a fair comparison and the paper leaves it out of averages), `threshold`, and "
        "`auroc_<set>` as reported in that run's `metrics.csv`.", "",
        "## Caveats", "",
        "- `llm_judge_logprob` (Llama-3.1-8B scored by P(Yes)) was added after the other results were "
        "known. It is exploratory and appears in the screening run only.",
        "- `llm_judge` asked the model to type a probability; most of its scores are 0, 0.5 or 1, so "
        "many ties.",
        "- FaithBench text is CC BY-NC-SA 4.0: share-alike and non-commercial use only.", "",
    ]
    return "\n".join(lines)
