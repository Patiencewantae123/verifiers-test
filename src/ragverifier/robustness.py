"""Robustness checks on a Stage 1 run, computed from its saved predictions (no rescoring).

- Class-stratified bootstrap 95% intervals for balanced accuracy and AUROC, and paired
  bootstrap differences: which verifiers are tied with the best one on each set, and how
  many adjacent ranks differ significantly.
- Wilson intervals for recall on small groups.
- RAGTruth's own human span labels (evident/subtle x conflict/baseless), task and generator:
  an error breakdown that does not depend on this project's tagger.
- A lexical-novelty baseline and recall at matched novelty, to test whether rule-typed
  errors are easy only because they contain words absent from the evidence.
- Sentences that open with a pronoun or demonstrative (verified without the answer's
  preceding sentences).
- HaluEval sentences from one-sentence vs multi-sentence outputs (output-level labels).
- Model size: Spearman correlation with a bootstrap interval over models, and paired
  within-family comparisons.
- Tagger agreement with the human audit, once that is filled in.
"""
import csv
import json
import math
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from .data import _halu_eval_examples, _read_jsonl, load_all, output_id
from .schema import display_label, trained_on_ragtruth
from .metrics import choose_threshold
from .sentences import split_sentences_with_offsets
from .taxonomy import _content_terms, rule_tag

DATASETS = ("ragtruth_test", "halu_eval", "halu_eval_single", "faithbench", "llm_aggrefact")
LEXICAL = "lexical_novelty"
LEXICAL_LABEL = "Lexical novelty baseline"
RAGTRUTH_TYPES = ("Evident Conflict", "Subtle Conflict", "Evident Baseless Info", "Subtle Baseless Info")
FAITHBENCH_TYPES = ("Intrinsic", "Extrinsic", "Unwanted, no subtype")
NATIVE_TYPES = {"ragtruth_test": RAGTRUTH_TYPES, "faithbench": FAITHBENCH_TYPES}
JUDGE_KINDS = {"causal_judge", "api_judge", "ollama_minicheck"}
SMALL_N = 20
NOVELTY_BINS = ((0.0, 0.0, "0 (every word in evidence)"), (0.0, 0.25, "0-25%"),
                (0.25, 0.5, "25-50%"), (0.5, 1.0, "over 50%"))
# Pairs differing mainly in size, smaller first. The note says what else differs.
FAMILIES = (
    ("alignscore_base", "alignscore_large", "same training data; RoBERTa-base vs -large"),
    ("qwen3_small_judge", "qwen3_judge", "same prompt; Qwen3 0.6B vs 1.7B"),
    ("deberta_base_nli", "deberta_large_nli", "DeBERTa-v3 base vs large; large adds Ling/WANLI data"),
    ("minicheck_roberta", "minicheck_deberta", "same MiniCheck data; RoBERTa-large vs DeBERTa-v3-large"),
    ("minicheck_deberta", "minicheck_flan_t5", "same MiniCheck data; DeBERTa-v3-large vs Flan-T5-large"),
    ("minicheck_flan_t5", "bespoke_minicheck_q4", "MiniCheck recipe; Flan-T5 0.8B vs Bespoke 7B (4-bit)"),
)
# Judge pairs differing in one design choice (first -> second). Holm-corrected over all of them.
JUDGE_PAIRS = (
    ("llm_judge", "llm_judge_logprob", "same Llama-3.1-8B; typed probability vs P(Yes) scoring"),
    ("llm_judge_logprob", "bespoke_minicheck_q4",
     "MiniCheck prompt and P(Yes) scoring; general Llama-3.1-8B vs fact-checking fine-tune (both 4-bit)"),
)
_PRONOUN_START = re.compile(
    r"^\s*(?:\(?\d{1,3}[.)]\s+|[-*•]\s+)?[\"'“‘(]*"
    r"(?:he|she|it|they|this|these|those|that|his|her|its|their|them|him|such)\b",
    re.IGNORECASE,
)


# ---------------------------------------------------------------- statistics

def wilson(k: int, n: int, z: float = 1.96) -> tuple[float | None, float | None]:
    """Wilson score interval for a proportion k/n."""
    if n == 0:
        return None, None
    p = k / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return max(0.0, centre - half), min(1.0, centre + half)


def stratified_draws(unsupported: np.ndarray, draws: int, seed: int) -> tuple[np.ndarray, int]:
    """Resample indices within each class; columns are [unsupported..., supported...]."""
    rng = np.random.default_rng(seed)
    positive, negative = np.flatnonzero(unsupported), np.flatnonzero(~unsupported)
    index = np.concatenate([rng.choice(positive, (draws, len(positive))),
                            rng.choice(negative, (draws, len(negative)))], axis=1)
    return index, len(positive)


def balanced_accuracy_draws(predicted: np.ndarray, index: np.ndarray, positives: int) -> np.ndarray:
    picked = predicted[index].astype(float)
    return (picked[:, :positives].mean(axis=1) + 1 - picked[:, positives:].mean(axis=1)) / 2


def auroc_draws(scores: np.ndarray, index: np.ndarray, positives: int) -> np.ndarray:
    """Mann-Whitney AUROC of every resample at once (ties count one half)."""
    from scipy.stats import rankdata

    ranks = rankdata(scores[index], axis=1)
    negatives = index.shape[1] - positives
    return (ranks[:, :positives].sum(axis=1) - positives * (positives + 1) / 2) / (positives * negatives)


def interval(values: np.ndarray) -> list[float]:
    low, high = np.percentile(values, [2.5, 97.5])
    return [float(low), float(high)]


def novelty(sentence: str, context: str) -> float:
    """Share of the sentence's content words that never occur in the evidence."""
    terms = _content_terms(sentence)
    return len(terms - _content_terms(context)) / len(terms) if terms else 0.0


def opens_with_pronoun(sentence: str) -> bool:
    return bool(_PRONOUN_START.match(sentence))


# ---------------------------------------------------------------- loading

def _dataset_of(stem: str) -> tuple[str, str] | None:
    for dataset in sorted(DATASETS, key=len, reverse=True):
        if stem.endswith("_" + dataset):
            return stem[len("predictions_"):-len(dataset) - 1], dataset
    return None


def load_predictions(run_dir: Path) -> dict[str, dict[str, dict[str, np.ndarray]]]:
    """{dataset: {verifier: {"ids", "unsupported", "score", "predicted"}}}, rows aligned per dataset."""
    out: dict[str, dict[str, dict[str, np.ndarray]]] = defaultdict(dict)
    for path in sorted(run_dir.glob("predictions_*.csv")):
        parsed = _dataset_of(path.stem)
        if parsed is None:
            continue
        verifier, dataset = parsed
        with path.open(encoding="utf-8", newline="") as file:
            rows = list(csv.DictReader(file))
        out[dataset][verifier] = {
            "ids": np.array([row["example_id"] for row in rows]),
            "unsupported": np.array([row["supported"] != "True" for row in rows]),
            "score": np.array([float(row["unsupported_score"]) for row in rows]),
            "predicted": np.array([row["predicted_unsupported"] == "True" for row in rows]),
        }
    for dataset, verifiers in out.items():
        reference = next(iter(verifiers.values()))["ids"]
        for name, entry in verifiers.items():
            if not np.array_equal(entry["ids"], reference):
                order = {example_id: position for position, example_id in enumerate(entry["ids"])}
                take = np.array([order[example_id] for example_id in reference])
                verifiers[name] = {key: value[take] for key, value in entry.items()}
    return dict(out)


def ragtruth_metadata(data_dir: Path) -> dict[str, dict[str, Any]]:
    """Per RAGTruth sentence: task, generator and the human label types of overlapping spans."""
    tasks = {row["source_id"]: row["task_type"]
             for row in _read_jsonl(data_dir / "ragtruth" / "source_info.jsonl")}
    meta: dict[str, dict[str, Any]] = {}
    for response in _read_jsonl(data_dir / "ragtruth" / "response.jsonl"):
        spans = [(int(label["start"]), int(label["end"]), label["label_type"])
                 for label in response.get("labels", []) if not label.get("implicit_true", False)]
        for index, (_, start, end) in enumerate(split_sentences_with_offsets(response["response"])):
            meta[f"ragtruth:{response['id']}:{index}"] = {
                "task": tasks[response["source_id"]],
                "generator": response["model"],
                "label_types": sorted({kind for s, e, kind in spans if start < e and end > s}),
            }
    return meta


def faithbench_metadata(data_dir: Path, config: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """Per FaithBench sentence: summarizer and the Unwanted subtypes of overlapping spans."""
    meta: dict[str, dict[str, Any]] = {}
    settings = config.get("datasets", {}).get("faithbench")
    if not settings:
        return meta
    for batch in settings["batches"]:
        path = data_dir / "faithbench" / f"batch_{batch}.json"
        for sample in json.loads(path.read_text(encoding="utf-8"))["samples"]:
            spans = [(int(a["summary_start"]), int(a["summary_end"]), set(a["label"]))
                     for a in sample["annotations"]]
            for index, (_, start, end) in enumerate(split_sentences_with_offsets(sample["summary"])):
                labels = set().union(*(found for s, e, found in spans if start < e and end > s))
                kinds = sorted({kind for kind in ("Intrinsic", "Extrinsic") if f"Unwanted.{kind}" in labels})
                if not kinds and "Unwanted" in labels:
                    kinds = ["Unwanted, no subtype"]
                meta[f"faithbench:{batch}:{sample['sample_id']}:{index}"] = {
                    "generator": sample["metadata"]["summarizer"], "label_types": kinds}
    return meta


# ---------------------------------------------------------------- analyses

def _group_recall(entries: dict[str, dict[str, np.ndarray]], mask: np.ndarray,
                  supported: bool = False) -> dict[str, Any]:
    """Per-verifier share flagged within `mask` (recall, or false-positive rate if supported)."""
    per: dict[str, dict[str, Any]] = {}
    for name, entry in entries.items():
        n = int(mask.sum())
        k = int(entry["predicted"][mask].sum())
        low, high = wilson(k, n)
        per[name] = {"value": k / n if n else None, "n": n, "ci": [low, high]}
    # Summaries cover the verifiers only, not the lexical baseline.
    values = [item["value"] for name, item in per.items() if name != LEXICAL and item["value"] is not None]
    return {
        "n": int(mask.sum()),
        "median": float(np.median(values)) if values else None,
        "min": float(min(values)) if values else None,
        "max": float(max(values)) if values else None,
        "measure": "false-positive rate" if supported else "recall",
        "per_verifier": per,
    }


def bootstrap_p(difference: np.ndarray) -> float:
    """Two-sided bootstrap p-value for 'no difference' from paired difference draws."""
    draws = len(difference)
    tail = min((difference <= 0).sum(), (difference >= 0).sum())
    return float(min(1.0, 2 * (tail + 1) / (draws + 1)))


def holm(p_values: dict[str, float]) -> dict[str, float]:
    """Holm-Bonferroni adjusted p-values (step-down, monotone)."""
    order = sorted(p_values, key=p_values.get)
    adjusted: dict[str, float] = {}
    running = 0.0
    for rank, name in enumerate(order):
        running = max(running, min(1.0, (len(order) - rank) * p_values[name]))
        adjusted[name] = running
    return adjusted


def _versus_best(draws: dict[str, np.ndarray], point: dict[str, float], candidates: list[str]) -> dict[str, Any]:
    """Paired bootstrap of the best candidate against every other verifier, Holm-corrected."""
    best = max(candidates, key=lambda name: point[name])
    raw = {name: bootstrap_p(draws[best] - draws[name]) for name in draws if name != best}
    adjusted = holm(raw)
    return {"best": best, "rows": {name: {
        "gap_ci": interval(draws[best] - draws[name]) if name != best else [0.0, 0.0],
        "p": raw.get(name), "p_holm": adjusted.get(name),
        "tied": name == best or adjusted[name] >= 0.05,
    } for name in draws}}


def _intervals(entries: dict[str, dict[str, np.ndarray]], draws: int, seed: int,
               trained_on_ragtruth: set[str]) -> dict[str, Any]:
    unsupported = next(iter(entries.values()))["unsupported"]
    index, positives = stratified_draws(unsupported, draws, seed)
    full = (np.arange(len(unsupported))[None, :][:, np.r_[np.flatnonzero(unsupported),
                                                          np.flatnonzero(~unsupported)]])
    samples: dict[str, dict[str, np.ndarray]] = {"balanced_accuracy": {}, "auroc": {}}
    point: dict[str, dict[str, float]] = {"balanced_accuracy": {}, "auroc": {}}
    for name, entry in entries.items():
        samples["balanced_accuracy"][name] = balanced_accuracy_draws(entry["predicted"], index, positives)
        samples["auroc"][name] = auroc_draws(entry["score"], index, positives)
        point["balanced_accuracy"][name] = float(balanced_accuracy_draws(entry["predicted"], full, positives)[0])
        point["auroc"][name] = float(auroc_draws(entry["score"], full, positives)[0])
    verifiers = [name for name in entries if name != LEXICAL]
    fair = [name for name in verifiers if name not in trained_on_ragtruth]
    tests = {f"{metric}{suffix}": _versus_best(samples[metric], point[metric], pool)
             for metric in ("auroc", "balanced_accuracy")
             for suffix, pool in (("", verifiers), ("_fair", fair or verifiers))}
    ranked = sorted(entries, key=lambda name: point["auroc"][name], reverse=True)
    rows = {}
    for name in ranked:
        row = {metric: point[metric][name] for metric in point}
        row.update({f"{metric}_ci": interval(samples[metric][name]) for metric in point})
        for key, test in tests.items():
            entry = test["rows"][name]
            row[f"tied_with_best_{key}"] = (None if key.endswith("_fair") and name in trained_on_ragtruth
                                            else entry["tied"])
            row[f"p_holm_vs_best_{key}"] = entry["p_holm"]
            row[f"gap_to_best_{key}_ci"] = entry["gap_ci"]
        rows[name] = row
    adjacent = []
    for upper, lower in zip(ranked, ranked[1:]):
        difference = samples["auroc"][upper] - samples["auroc"][lower]
        adjacent.append({"higher": upper, "lower": lower, "difference_ci": interval(difference),
                         "p": bootstrap_p(difference), "significant": interval(difference)[0] > 0})
    return {"best": {key: test["best"] for key, test in tests.items()}, "rows": rows,
            "adjacent": adjacent, "unsupported": int(positives),
            "supported": int(len(unsupported) - positives), "_draws": samples}


def _size(intervals: dict[str, Any], info: dict[str, Any], draws: int, seed: int) -> dict[str, Any]:
    from scipy.stats import spearmanr

    rng = np.random.default_rng(seed)
    out: dict[str, Any] = {"spearman": {}, "families": {}}
    for dataset, block in intervals.items():
        rows = block["rows"]
        sized = [n for n in rows if info.get(n, {}).get("params_m")]
        groups = {"all": sized,
                  "encoders": [n for n in sized if info[n].get("kind") not in JUDGE_KINDS],
                  "judges": [n for n in sized if info[n].get("kind") in JUDGE_KINDS]}
        out["spearman"][dataset] = {}
        for group, names in groups.items():
            if len(names) < 6:  # a rank correlation over fewer models is uninformative
                continue
            x = np.array([float(info[n]["params_m"]) for n in names])
            for metric in ("auroc", "balanced_accuracy"):
                y = np.array([rows[n][metric] for n in names])
                rho, p = spearmanr(x, y)
                boot = []
                for _ in range(draws):
                    pick = rng.integers(0, len(names), len(names))
                    if len(set(x[pick])) > 1 and len(set(y[pick])) > 1:
                        boot.append(spearmanr(x[pick], y[pick])[0])
                out["spearman"][dataset][f"{group}:{metric}"] = {
                    "group": group, "metric": metric, "models": len(names), "rho": float(rho),
                    "p": float(p), "rho_ci": interval(np.array(boot))}
        out["families"][dataset] = [{"smaller": small, "larger": large, "note": note,
                                     **_paired_difference(block, small, large)}
                                    for small, large, note in FAMILIES if small in rows and large in rows]
    return out


def _paired_difference(block: dict[str, Any], first: str, second: str) -> dict[str, Any]:
    """second minus first, per metric, with a paired bootstrap interval and p-value."""
    entry = {}
    for metric in ("auroc", "balanced_accuracy"):
        difference = block["_draws"][metric][second] - block["_draws"][metric][first]
        entry[metric] = {"difference": block["rows"][second][metric] - block["rows"][first][metric],
                         "difference_ci": interval(difference), "p": bootstrap_p(difference)}
    return entry


def _judge_pairs(intervals: dict[str, Any], distinct: dict[str, dict[str, int]]) -> list[dict[str, Any]]:
    """Each JUDGE_PAIRS comparison on each set; AUROC p-values Holm-corrected over the whole list."""
    pairs = [{"set": dataset, "first": first, "second": second, "note": note,
              "distinct_scores": {first: distinct[dataset][first], second: distinct[dataset][second]},
              **_paired_difference(block, first, second)}
             for dataset, block in intervals.items()
             for first, second, note in JUDGE_PAIRS if first in block["rows"] and second in block["rows"]]
    adjusted = holm({str(i): pair["auroc"]["p"] for i, pair in enumerate(pairs)})
    for i, pair in enumerate(pairs):
        pair["auroc"]["p_holm"] = adjusted[str(i)]
    return pairs


def _audit(paths: list[Path], data_dir: Path) -> dict[str, Any]:
    """Human audit files (audit/<name>.csv from app.py, or a filled tagger_audit_200.csv):
    label noise, agreement with the automatic tags, rule precision, inter-annotator kappa."""
    from .audit import AnswerLookup, inter_annotator, load_annotations, summarize

    filled = []
    for path in paths:
        rows = {}
        for key, row in load_annotations(path).items():
            human = row.get("human_error_type", "").strip().upper()
            if not human:
                continue
            verdict = row.get("human_supported") or {"SUPPORTED": "supported", "UNSURE": "unsure"}.get(human, "unsupported")
            rows[key] = {**row, "human_error_type": human, "human_supported": verdict}
        if rows:
            filled.append((path, rows))
    if not filled:
        return {"status": "not filled in", "path": ", ".join(str(p) for p in paths)}
    from .audit import load_items

    path, first = filled[0]
    sample = Path("audit/sample_200.csv")
    items = load_items(sample) if sample.exists() else []
    if not set(first) <= {item["example_id"] for item in items}:
        items = list(first.values())  # labels belong to another sample (e.g. a run's tagger_audit_200.csv)
    out = {"status": "filled", "path": str(path), **summarize(items, first, AnswerLookup(data_dir))}
    if len(filled) > 1:
        out["inter_annotator"] = {"with": str(filled[1][0]), **inter_annotator(first, filled[1][1])}
    return out


def analyse(run_dir: Path, draws: int = 2000, audit: list[Path] | None = None) -> dict[str, Any]:
    result = json.loads((run_dir / "metrics.json").read_text(encoding="utf-8"))
    config = yaml.safe_load((run_dir / "config.yaml").read_text(encoding="utf-8"))
    seed = int(config["seed"])
    data_dir = Path(config["data_dir"])
    sets, _ = load_all(config, data_dir)
    predictions = load_predictions(run_dir)
    info = dict(result.get("verifiers", {}))
    info[LEXICAL] = {"label": LEXICAL_LABEL, "kind": "baseline"}

    # Lexical novelty baseline: threshold tuned on RAGTruth validation like every verifier.
    validation = sets["ragtruth_validation"]
    threshold = choose_threshold([not item.supported for item in validation],
                                 [novelty(item.sentence, item.context) for item in validation],
                                 int(config["validation"]["threshold_candidates"]))
    examples = {name: {item.example_id: item for item in sets[name]} for name in DATASETS if name in sets}
    for dataset, entries in predictions.items():
        reference = next(iter(entries.values()))
        scores = np.array([novelty(examples[dataset][i].sentence, examples[dataset][i].context)
                           for i in reference["ids"]])
        entries[LEXICAL] = {**{k: reference[k] for k in ("ids", "unsupported")},
                            "score": scores, "predicted": scores >= threshold}

    out: dict[str, Any] = {"run": str(run_dir), "draws": draws, "lexical_threshold": threshold,
                           "intervals": {}, "groups": {}}
    for offset, (dataset, entries) in enumerate(sorted(predictions.items())):
        out["intervals"][dataset] = _intervals(entries, draws, seed + offset,
                                               {n for n, i in info.items() if trained_on_ragtruth(i)})
    out["size"] = _size(out["intervals"], info, draws, seed)
    # Distinct score values: a judge that types a probability gives few, so its AUROC is mostly ties.
    distinct = {dataset: {name: int(len(np.unique(entry["score"]))) for name, entry in entries.items()}
                for dataset, entries in predictions.items()}
    out["judge_pairs"] = _judge_pairs(out["intervals"], distinct)
    for dataset, block in out["intervals"].items():
        for name, row in block["rows"].items():
            row["distinct_scores"] = distinct[dataset][name]
<<<<<<< Updated upstream
    from .deployment import analyse as deployment

    fair = [n for n in info if n != LEXICAL and not trained_on_ragtruth(info[n])]
    out["deployment"] = deployment(predictions, out["intervals"], result, fair,
                                   int(config["validation"]["threshold_candidates"]), draws, seed)
=======
>>>>>>> Stashed changes
    for block in out["intervals"].values():
        block.pop("_draws")

    halu_sizes = Counter(output_id(item) for item in _halu_eval_examples(data_dir, config))
    meta = {**ragtruth_metadata(data_dir), **faithbench_metadata(data_dir, config)}
    for dataset, entries in predictions.items():
        reference = next(iter(entries.values()))
        items = [examples[dataset][i] for i in reference["ids"]]
        unsupported = reference["unsupported"]
        groups: dict[str, Any] = {}
        rule_types = np.array([rule_tag(item.sentence, item.context) or "UNRESOLVED" for item in items])
        typed = rule_types != "UNRESOLVED"
        novel = np.array([novelty(item.sentence, item.context) for item in items])
        groups["rule_typed"] = _group_recall(entries, unsupported & typed)
        groups["rule_unresolved"] = _group_recall(entries, unsupported & ~typed)
        # Recall per rule-assigned type (rules only, as in the paper's Table 4).
        groups["rule_types"] = {kind: _group_recall(entries, unsupported & (rule_types == kind))
                                for kind in ("NUMERIC", "ENTITY", "NEGATION", "MULTI_PASSAGE", "UNRESOLVED")}
        groups["novelty_bins"] = []
        for low, high, label in NOVELTY_BINS:
            in_bin = (novel == 0) if high == 0 else ((novel > low) & (novel <= high))
            groups["novelty_bins"].append({
                "bin": label,
                "typed": _group_recall(entries, unsupported & typed & in_bin),
                "unresolved": _group_recall(entries, unsupported & ~typed & in_bin),
            })
        pronoun = np.array([opens_with_pronoun(item.sentence) for item in items])
        groups["pronoun"] = {
            "recall_pronoun_opening": _group_recall(entries, unsupported & pronoun),
            "recall_other": _group_recall(entries, unsupported & ~pronoun),
            "fpr_pronoun_opening": _group_recall(entries, ~unsupported & pronoun, supported=True),
            "fpr_other": _group_recall(entries, ~unsupported & ~pronoun, supported=True),
        }
        if dataset.startswith("halu_eval"):
            task = np.array([item.example_id.split(":")[1] for item in items])
            single = np.array([halu_sizes[output_id(item)] == 1 for item in items])
            groups["halu_eval_outputs"] = {
                f"{name} {'one-sentence' if one else 'multi-sentence'} outputs":
                    _group_recall(entries, unsupported & (task == name) & (single == one))
                for name in sorted(set(task)) for one in (True, False)
                if (unsupported & (task == name) & (single == one)).any()
            }
        if dataset in NATIVE_TYPES:  # the dataset's own human labels, independent of the tagger
            rows = [meta[item.example_id] for item in items]
            groups["native_types"] = {
                kind: _group_recall(entries, unsupported & np.array([kind in r["label_types"] for r in rows]))
                for kind in NATIVE_TYPES[dataset]
            }
            for key in ("task", "generator"):
                if key not in rows[0]:
                    continue
                values = np.array([r[key] for r in rows])
                groups[f"by_{key}"] = {
                    value: {"recall": _group_recall(entries, unsupported & (values == value)),
                            "false_positive_rate": _group_recall(entries, ~unsupported & (values == value),
                                                                 supported=True)}
                    for value in sorted(set(values))
                }
        out["groups"][dataset] = groups
    if not audit:  # app.py writes audit/annotations/<annotator>.csv; otherwise the run's own sample
        audit = sorted(Path("audit/annotations").glob("*.csv")) or [run_dir / "tagger_audit_200.csv"]
    out["audit"] = _audit(audit, data_dir)
    out["labels"] = {name: display_label(entry, name) for name, entry in info.items()}
    return out


# ---------------------------------------------------------------- report

NAMES = {"ragtruth_test": "RAGTruth test", "halu_eval": "HaluEval (output-level labels)",
         "halu_eval_single": "HaluEval one-sentence outputs", "faithbench": "FaithBench",
         "llm_aggrefact": "LLM-AggreFact"}


def _f(value: float | None, digits: int = 3) -> str:
    return "N/A" if value is None else f"{value:.{digits}f}"


def _ci(pair: list[float | None]) -> str:
    return "" if pair[0] is None else f"[{pair[0]:.2f}, {pair[1]:.2f}]"


def _yes(flag: bool | None) -> str:
    return "—" if flag is None else ("yes" if flag else "no")


def _group_row(label: str, group: dict[str, Any]) -> str:
    flag = " (small n)" if group["n"] < SMALL_N else ""
    return (f"| {label} | {group['n']}{flag} | {_f(group['median'], 2)} | "
            f"{_f(group['min'], 2)}-{_f(group['max'], 2)} |")


def write_report(analysis: dict[str, Any], path: Path) -> None:
    labels = analysis["labels"]
    order = [d for d in DATASETS if d in analysis["intervals"]]
    lines = ["# Stage 1 robustness checks", "",
             f"From `{analysis['run']}`; class-stratified bootstrap, {analysis['draws']:,} resamples. "
             "\"Tied\" = not significantly below the best verifier in a paired bootstrap test, "
             "Holm-corrected over all comparisons with that best verifier (alpha 0.05). Group "
             "tables give the median over verifiers and their range; per-verifier values with "
             "Wilson intervals are in `robustness.json`.", ""]

    lines += ["## 1. Uncertainty: AUROC (primary, threshold-free) and balanced accuracy", ""]
    for dataset in order:
        block = analysis["intervals"][dataset]
        rows = block["rows"]
        best = block["best"]
        tied_auc = sum(bool(r["tied_with_best_auroc"]) for n, r in rows.items() if n != LEXICAL)
        tied_fair = sum(bool(r["tied_with_best_auroc_fair"]) for n, r in rows.items() if n != LEXICAL)
        significant = sum(item["significant"] for item in block["adjacent"])
        lines += [f"### {NAMES[dataset]} ({block['unsupported']} unsupported + {block['supported']} supported)", "",
                  f"Best AUROC: {labels.get(best['auroc'])}; {tied_auc} verifiers tied with it. Best not "
                  f"trained on RAGTruth: {labels.get(best['auroc_fair'])}; {tied_fair} tied with it. "
                  f"{significant} of {len(block['adjacent'])} adjacent AUROC ranks differ (95% interval of "
                  "the paired difference excludes 0, uncorrected).", "",
                  "| Verifier | AUROC | 95% CI | Tied (best) | Tied (best fair) | Balanced accuracy | 95% CI | Tied (best) |",
                  "| --- | --- | --- | --- | --- | --- | --- | --- |"]
        for name, row in rows.items():
            lines.append(
                f"| {labels.get(name, name)} | {row['auroc']:.3f} | {_ci(row['auroc_ci'])} | "
                f"{_yes(row['tied_with_best_auroc'])} | {_yes(row['tied_with_best_auroc_fair'])} | "
                f"{row['balanced_accuracy']:.3f} | {_ci(row['balanced_accuracy_ci'])} | "
                f"{_yes(row['tied_with_best_balanced_accuracy'])} |")
        lines.append("")

    lines += ["## 2. HaluEval output-level labels", "",
              "HaluEval labels whole outputs, so every sentence of a hallucinated multi-sentence output "
              "counts as unsupported. Recall by output type (median over verifiers):", ""]
    for dataset in ("halu_eval", "halu_eval_single"):
        groups = analysis["groups"].get(dataset, {}).get("halu_eval_outputs")
        if groups:
            lines += [f"**{NAMES[dataset]}**", "", "| Outputs | Unsupported n | Median recall | Range |",
                      "| --- | --- | --- | --- |"]
            lines += [_group_row(label, group) for label, group in groups.items()] + [""]

    lines += ["## 3. Rule-typed vs rule-unresolved, at matched lexical novelty", "",
              "Novelty = share of the sentence's content words absent from the evidence. The lexical "
              f"baseline flags a sentence when novelty >= {analysis['lexical_threshold']:.2f} (threshold "
              "tuned on RAGTruth validation like every verifier).", ""]
    for dataset in order:
        groups = analysis["groups"][dataset]
        lexical = (groups["rule_typed"]["per_verifier"][LEXICAL]["value"],
                   groups["rule_unresolved"]["per_verifier"][LEXICAL]["value"])
        lines += [f"**{NAMES[dataset]}**: median verifier recall {_f(groups['rule_typed']['median'], 2)} on "
                  f"rule-typed (n={groups['rule_typed']['n']}) vs {_f(groups['rule_unresolved']['median'], 2)} "
                  f"on rule-unresolved (n={groups['rule_unresolved']['n']}); lexical baseline "
                  f"{_f(lexical[0], 2)} vs {_f(lexical[1], 2)}.", "",
                  "| Novelty | Typed n | Typed median recall | Unresolved n | Unresolved median recall |",
                  "| --- | --- | --- | --- | --- |"]
        for row in groups["novelty_bins"]:
            lines.append(f"| {row['bin']} | {row['typed']['n']} | {_f(row['typed']['median'], 2)} | "
                         f"{row['unresolved']['n']} | {_f(row['unresolved']['median'], 2)} |")
        lines.append("")

    lines += ["## 4. The datasets' own human labels (independent of the tagger)", "",
              "A sentence counts under every span type it overlaps.", ""]
    for dataset in order:
        groups = analysis["groups"][dataset]
        if "native_types" not in groups:
            continue
        lines += [f"**{NAMES[dataset]}**", "", "| Human span type | Unsupported n | Median recall | Range |",
                  "| --- | --- | --- | --- |"]
        lines += [_group_row(kind, group) for kind, group in groups["native_types"].items()] + [""]
        for key, title in (("by_task", "Task"), ("by_generator", "Generator")):
            if key not in groups:
                continue
            lines += [f"| {title} | Unsupported n | Median recall | Supported n | Median false-positive rate |",
                      "| --- | --- | --- | --- | --- |"]
            for value, pair in groups[key].items():
                lines.append(f"| {value} | {pair['recall']['n']} | {_f(pair['recall']['median'], 2)} | "
                             f"{pair['false_positive_rate']['n']} | {_f(pair['false_positive_rate']['median'], 2)} |")
            lines.append("")

    lines += ["## 5. Sentences that open with a pronoun or demonstrative", "",
              "| Set | Pronoun-opening unsupported n | Median recall | Other | Pronoun-opening supported n | "
              "Median false-positive rate | Other |", "| --- | --- | --- | --- | --- | --- | --- |"]
    for dataset in order:
        pron = analysis["groups"][dataset]["pronoun"]
        lines.append(f"| {NAMES[dataset]} | {pron['recall_pronoun_opening']['n']} | "
                     f"{_f(pron['recall_pronoun_opening']['median'], 2)} | {_f(pron['recall_other']['median'], 2)} | "
                     f"{pron['fpr_pronoun_opening']['n']} | {_f(pron['fpr_pronoun_opening']['median'], 2)} | "
                     f"{_f(pron['fpr_other']['median'], 2)} |")
    lines.append("")

    size = analysis["size"]
    lines += ["## 6. Model size", "",
              "| Set | Models | Metric | n | Spearman rho | 95% CI (bootstrap over models) | p |",
              "| --- | --- | --- | --- | --- | --- | --- |"]
    for dataset in order:
        for row in size["spearman"].get(dataset, {}).values():
            lines.append(f"| {NAMES[dataset]} | {row['group']} | {row['metric']} | {row['models']} | "
                         f"{row['rho']:.2f} | {_ci(row['rho_ci'])} | {row['p']:.2f} |")
    lines += ["", "Within-family pairs (larger minus smaller, paired bootstrap):", "",
              "| Set | Smaller | Larger | AUROC difference | 95% CI | BA difference | 95% CI | What else differs |",
              "| --- | --- | --- | --- | --- | --- | --- | --- |"]
    for dataset in order:
        for row in size["families"].get(dataset, []):
            auc, ba = row["auroc"], row["balanced_accuracy"]
            lines.append(f"| {NAMES[dataset]} | {labels.get(row['smaller'])} | {labels.get(row['larger'])} | "
                         f"{auc['difference']:+.3f} | {_ci(auc['difference_ci'])} | {ba['difference']:+.3f} | "
                         f"{_ci(ba['difference_ci'])} | {row['note']} |")
    lines.append("")

    audit = analysis["audit"]
    lines += ["## 7. Human audit", ""]
    if audit["status"] == "filled":
        lines += [f"`{audit['path']}`: {audit['labelled']} of {audit['total']} sentences labelled.", "",
                  "| Group | Labelled | Judged supported (label noise) | 95% CI | Needs earlier sentences |",
                  "| --- | --- | --- | --- | --- |"]
        for group, g in audit["groups"].items():
            lines.append(f"| {group} | {g['labelled']} | {_f(g['actually_supported'], 2)} | "
                         f"{_ci(g['actually_supported_ci'])} | {g['needs_context']:.2f} |")
        lines.append("")
        if "tagger" in audit:
            tagger, rules = audit["tagger"], audit["rules"]
            lines.append(f"Automatic tag vs human type (sentences judged unsupported, n={tagger['n']}): agreement "
                         f"{tagger['agreement']:.2f} {_ci(tagger['agreement_ci'])}, Cohen's kappa "
                         f"{_f(tagger['cohen_kappa'], 2)}. Rule precision: {_f(rules['precision'], 2)} "
                         f"{_ci(rules['precision_ci'])} over {rules['fired']} sentences where a rule fired.")
        if "inter_annotator" in audit:
            pair = audit["inter_annotator"]
            lines.append(f"Inter-annotator ({pair['shared']} shared items): verdict kappa "
                         f"{_f(pair.get('verdict_kappa'), 2)}, type kappa {_f(pair.get('type_kappa'), 2)}.")
        lines.append("")
    else:
        lines += [f"`{audit['path']}`: {audit['status']}. Label the sample with `py -m streamlit run app.py` "
                  "(view *Correct labels*), then rerun `py scripts/02_robustness.py`.", ""]
    path.write_text("\n".join(lines), encoding="utf-8")


# ---------------------------------------------------------------- charts

def write_charts(analysis: dict[str, Any], result: dict[str, Any], run_dir: Path,
                 formats: tuple[str, ...] = ("png",)) -> list[Path]:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from . import plots

    paths: list[Path] = []
    with plt.rc_context({**plots._style(), "pdf.fonttype": 42, "svg.fonttype": "none"}):
        for metric, stem in (("auroc", "chart_auroc_intervals"), ("balanced_accuracy", "chart_ba_intervals")):
            paths += save_figure(interval_figure(analysis, result, metric, plt, plots), run_dir / stem, formats, plt)
        if any("native_types" in groups for groups in analysis["groups"].values()):
            paths += save_figure(native_types_figure(analysis, result, plt, plots),
                                 run_dir / "chart_native_types", formats, plt)
    return paths


def save_figure(fig: Any, stem: Path, formats: tuple[str, ...], plt: Any) -> list[Path]:
    paths = []
    for extension in formats:
        path = stem.with_suffix(f".{extension}")
        fig.savefig(path, dpi=300 if extension == "png" else None, bbox_inches="tight", pad_inches=0.2)
        paths.append(path)
    plt.close(fig)
    return paths


def _labels_for(result: dict[str, Any], verifiers: list[str], plots: Any) -> list[str]:
    return [plots._verifier_label(result, v) if v != LEXICAL else LEXICAL_LABEL for v in verifiers]


def _legend_above(fig: Any, axes: list[Any], handles: list[Any], plots: Any) -> None:
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    top = max(ax.get_tightbbox(renderer).transformed(fig.transFigure.inverted()).y1 for ax in axes)
    fig.legend(handles=handles, loc="lower left", bbox_to_anchor=(axes[0].get_position().x0, top + 0.005),
               ncols=len(handles), fontsize=8, borderaxespad=0, handletextpad=0.3, columnspacing=1.6,
               labelcolor=plots.INK_SECONDARY)


def interval_figure(analysis: dict[str, Any], result: dict[str, Any], metric: str, plt: Any, plots: Any,
                    datasets: list[str] | None = None, width: float | None = None,
                    row_height: float = 0.25, header: bool = True, titles: dict[str, str] | None = None) -> Any:
    """One panel per evaluation set: point = metric, line = 95% interval; filled = tied (Holm)
    with the best verifier not trained on RAGTruth on that set."""
    from matplotlib.lines import Line2D

    datasets = datasets or [d for d in plots.DATASET_ORDER if d in analysis["intervals"]]
    present = set().union(*(analysis["intervals"][d]["rows"] for d in datasets))
    verifiers = sorted((v for v in present if v != LEXICAL),
                       key=lambda v: -np.mean([analysis["intervals"][d]["rows"][v][metric]
                                               for d in datasets if v in analysis["intervals"][d]["rows"]]))
    verifiers.append(LEXICAL)
    fig, axes = plt.subplots(1, len(datasets), sharey=True, squeeze=False,
                             figsize=(width or 2.6 * len(datasets) + 2.4, row_height * len(verifiers) + 1.0))
    axes = list(axes[0])
    fig.subplots_adjust(wspace=0.08)
    low_limit = min(analysis["intervals"][d]["rows"][v][f"{metric}_ci"][0]
                    for d in datasets for v in verifiers if v in analysis["intervals"][d]["rows"])
    for ax, dataset in zip(axes, datasets, strict=True):
        color = plots.DATASET_COLORS.get(dataset, plots.INK_MUTED)
        rows = analysis["intervals"][dataset]["rows"]
        ax.axvline(0.5, color=plots.BASELINE, linewidth=0.8, zorder=0.5)
        for y, name in enumerate(verifiers):
            row = rows.get(name)
            if row is None:
                continue
            low, high = row[f"{metric}_ci"]
            ax.plot([low, high], [y, y], color=color, linewidth=1.8, solid_capstyle="round", zorder=2)
            tied = row[f"gap_to_best_{metric}_fair_ci"][0] <= 0 or bool(row[f"tied_with_best_{metric}_fair"])
            ax.plot(row[metric], y, "o", markersize=5, zorder=3, markeredgewidth=1.4,
                    markerfacecolor=color if tied else plots.SURFACE, markeredgecolor=color)
        start = max(0.3, math.floor(low_limit * 10) / 10)
        ax.set_xlim(start, 1.0)
        ticks = [x / 10 for x in range(round(start * 10), 11)]
        ax.set_xticks(ticks, [f"{x:.1f}".lstrip("0") if x < 1 else "1" for x in ticks])
        ax.set_ylim(len(verifiers) - 0.5, -0.5)
        ax.set_title((titles or {}).get(dataset) or NAMES.get(dataset, dataset).replace(" (output-level labels)", ""),
                     loc="left",  # print panels (titles given) are narrow: 8 pt keeps long titles apart
                     fontsize=8 if titles else 9, color=plots.INK, fontweight="semibold")
    axes[0].set_yticks(range(len(verifiers)), _labels_for(result, verifiers, plots))
    handles = [Line2D([], [], marker="o", linestyle="", markersize=5, markerfacecolor=plots.INK_SECONDARY,
                      markeredgecolor=plots.INK_SECONDARY, label="Not significantly below the best fair verifier"),
               Line2D([], [], marker="o", linestyle="", markersize=5, markerfacecolor=plots.SURFACE,
                      markeredgecolor=plots.INK_SECONDARY, markeredgewidth=1.4, label="Significantly below it")]
    _legend_above(fig, axes, handles, plots)
    name = "AUROC" if metric == "auroc" else "Balanced accuracy"
    if not header:  # print figures: the caption carries the title
        return fig
    plots._header(fig, axes, f"{name} with 95% bootstrap intervals",
                  "Line = 95% interval (class-stratified bootstrap) · tests: paired bootstrap, Holm-corrected "
                  "· fair = not trained on RAGTruth" + plots._footnote(result, verifiers), legend=True)
    return fig


def native_types_figure(analysis: dict[str, Any], result: dict[str, Any], plt: Any, plots: Any) -> Any:
    """Recall by the datasets' own human span labels: one heatmap panel per dataset."""
    from matplotlib.colors import LinearSegmentedColormap
    from matplotlib.patches import Rectangle

    datasets = [d for d in DATASETS if "native_types" in analysis["groups"].get(d, {})]
    present = set().union(*(analysis["groups"][d]["native_types"][k]["per_verifier"]
                            for d in datasets for k in analysis["groups"][d]["native_types"]))
    verifiers = [v for v in plots._verifier_order(result) if v in present] + [LEXICAL]
    ramp = LinearSegmentedColormap.from_list("recall", plots.SEQUENTIAL)
    widths = [len(analysis["groups"][d]["native_types"]) for d in datasets]
    fig, axes = plt.subplots(1, len(datasets), sharey=True, squeeze=False, gridspec_kw={"width_ratios": widths},
                             figsize=(0.85 * sum(widths) + 2.8, 0.3 * len(verifiers) + 1.9))
    axes = list(axes[0])
    fig.subplots_adjust(wspace=0.06)
    for ax, dataset in zip(axes, datasets, strict=True):
        groups = analysis["groups"][dataset]["native_types"]
        kinds = list(groups)
        ax.grid(False)
        for spine in ax.spines.values():
            spine.set_visible(False)
        for row, name in enumerate(verifiers):
            for col, kind in enumerate(kinds):
                value = groups[kind]["per_verifier"].get(name, {}).get("value")
                small = groups[kind]["n"] < SMALL_N
                fill = plots.EMPTY_CELL if value is None or small else ramp(value)
                ax.add_patch(Rectangle((col - 0.5, row - 0.5), 1, 1, edgecolor=plots.SURFACE, linewidth=2,
                                       facecolor=fill))
                text = "n/a" if value is None else f"{value:.2f}"
                ink = plots.INK_MUTED if value is None or small else (plots.SURFACE if value >= 0.55 else plots.INK)
                ax.text(col, row, text, ha="center", va="center", fontsize=7, color=ink)
        ax.set_xlim(-0.5, len(kinds) - 0.5)
        ax.set_ylim(len(verifiers) - 0.5, -0.5)
        ax.xaxis.tick_top()
        short = {kind: kind.replace(" Info", "").replace(", no subtype", "").replace(" ", "\n") for kind in kinds}
        ax.set_xticks(range(len(kinds)), [f"{short[k]}\nn={groups[k]['n']}" for k in kinds], fontsize=7,
                      color=plots.INK_SECONDARY)
        ax.set_title(NAMES.get(dataset, dataset), loc="left", fontsize=9, color=plots.INK,
                     fontweight="semibold", pad=30)
    axes[0].set_yticks(range(len(verifiers)), _labels_for(result, verifiers, plots))
    plots._header(fig, axes, "Recall by the datasets' own hallucination labels",
                  f"Human span labels · darker = higher recall · grey = fewer than {SMALL_N} sentences"
                  + plots._footnote(result, verifiers))
    return fig
