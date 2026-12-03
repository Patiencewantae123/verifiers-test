"""CAS v1's NLI verifier against the Stage 1 verifiers, on the same sentences.

CAS (conflict-aware synthesis, the author's own RAG system) checks retrieved passages against each
other with an NLI cross-encoder before generation. Here its verifier is scored like every Stage 1
verifier (verifiers.CasNliScorer). It was added after the Stage 1 results were known, so it ran in
a run of its own over the screening sample. Samples are seeded, so the sentences are the same, and
this report compares it with the screening run's verifiers without changing that run, or any number
in the paper.

Intervals and paired tests reuse robustness._intervals with the screening analysis's seeds, so
every other verifier's AUROC interval here equals the one the paper reports (robustness.analyse,
as scripts/03_paper.py runs it).
"""
import csv
import json
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from .robustness import (
    _intervals,
    auroc_draws,
    bootstrap_p,
    holm,
    interval,
    load_predictions,
    stratified_draws,
)
from .schema import display_label, trained_on_ragtruth

CAS = "cas_nli"
PLAIN = "crossencoder_deberta_base"  # the same model, read in one direction as P(entailment)
SAME_SIZE = "deberta_long_nli"  # same DeBERTa-v3-base size and 3-way labels: a drop-in replacement
SETS = ("ragtruth_test", "halu_eval", "halu_eval_single", "faithbench")
SHORT = {"ragtruth_test": "RAGTruth test", "halu_eval": "HaluEval (output labels)",
         "halu_eval_single": "HaluEval (exact labels)", "faithbench": "FaithBench"}
TYPES = ("ENTITY", "NUMERIC", "UNRESOLVED")
REPO = "https://github.com/Patiencewantae123/CAS-pregeneration-verification-RAG-"


def _load(run_dir: Path) -> tuple[dict[str, Any], dict[str, Any]]:
    config = yaml.safe_load((run_dir / "config.yaml").read_text(encoding="utf-8"))
    return config, json.loads((run_dir / "metrics.json").read_text(encoding="utf-8"))


def _error_types(run_dir: Path, dataset: str, ids: np.ndarray) -> np.ndarray:
    with (run_dir / f"predictions_{CAS}_{dataset}.csv").open(encoding="utf-8", newline="") as file:
        types = {row["example_id"]: row["error_type"] for row in csv.DictReader(file)}
    return np.array([types[i] for i in ids])


def _typed_auroc(score: np.ndarray, unsupported: np.ndarray, types: np.ndarray, kind: str,
                 draws: int, seed: int) -> dict[str, Any]:
    """AUROC of one rule-assigned error type against every supported sentence."""
    keep = (unsupported & (types == kind)) | ~unsupported
    labels, values = unsupported[keep], score[keep]
    if not labels.any():
        return {"n": 0, "auroc": None, "ci": [None, None]}
    order = np.r_[np.flatnonzero(labels), np.flatnonzero(~labels)][None, :]
    index, positives = stratified_draws(labels, draws, seed)
    return {"n": int(labels.sum()), "auroc": float(auroc_draws(values, order, positives)[0]),
            "ci": interval(auroc_draws(values, index, positives))}


def compare(screening: Path, cas_run: Path, draws: int = 2000) -> dict[str, Any]:
    config, screen = _load(screening)
    _, cas_result = _load(cas_run)
    if CAS not in cas_result["metrics"]:
        raise RuntimeError(f"{cas_run} has no {CAS} results (status: {cas_result['status'].get(CAS)})")
    info = {**screen["verifiers"], CAS: cas_result["verifiers"][CAS]}
    trained = {name for name, item in info.items() if trained_on_ragtruth(item)}
    predictions = load_predictions(screening)
    cas_predictions = load_predictions(cas_run)
    seed = int(config["seed"])
    out: dict[str, Any] = {"screening": screening.as_posix(), "cas_run": cas_run.as_posix(), "draws": draws,
                           "verifier": info[CAS], "sets": {}, "comparisons": {}}
    differences: dict[str, np.ndarray] = {}
    # robustness.analyse draws dataset i (in sorted order) with seed + i; the same here.
    for offset, (dataset, entries) in enumerate(sorted(predictions.items())):
        if dataset not in SETS:
            continue
        reference = next(iter(entries.values()))["ids"]
        cas = cas_predictions[dataset][CAS]
        if sorted(cas["ids"]) != sorted(reference):
            raise RuntimeError(f"{dataset}: the CAS run did not score the screening run's sentences")
        position = {example_id: k for k, example_id in enumerate(cas["ids"])}
        take = np.array([position[example_id] for example_id in reference])
        entries = {**entries, CAS: {key: value[take] for key, value in cas.items()}}
        block = _intervals(entries, draws, seed + offset, trained)
        rows, samples = block["rows"], block["_draws"]["auroc"]
        ranked = list(rows)  # _intervals orders rows by AUROC
        fair = [name for name in ranked if name not in trained and name != CAS]
        best = fair[0]
        types = _error_types(cas_run, dataset, reference)
        unsupported = entries[CAS]["unsupported"]
        out["sets"][dataset] = {
            "unsupported": block["unsupported"], "supported": block["supported"],
            "auroc": rows[CAS]["auroc"], "auroc_ci": rows[CAS]["auroc_ci"],
            "balanced_accuracy": cas_result["metrics"][CAS][dataset]["balanced_accuracy"],
            "rank": ranked.index(CAS) + 1, "verifiers": len(ranked),
            "plain": {"auroc": rows[PLAIN]["auroc"], "auroc_ci": rows[PLAIN]["auroc_ci"],
                      "balanced_accuracy": screen["metrics"][PLAIN][dataset]["balanced_accuracy"]},
            "best_fair": {"name": best, "label": display_label(info[best], best), "auroc": rows[best]["auroc"]},
            "sentences_per_second": cas_result["metrics"][CAS][dataset].get("sentences_per_second"),
            "plain_sentences_per_second": screen["metrics"][PLAIN][dataset].get("sentences_per_second"),
            "by_error_type": {
                name: {kind: _typed_auroc(entries[name]["score"], unsupported, types, kind, draws, seed + offset)
                       for kind in TYPES}
                for name in (CAS, PLAIN, SAME_SIZE)
            },
        }
        for key, (first, second) in {"cas_minus_plain": (CAS, PLAIN),
                                     "same_size_minus_cas": (SAME_SIZE, CAS),
                                     "best_fair_minus_cas": (best, CAS)}.items():
            difference = samples[first] - samples[second]
            differences[f"{key}|{dataset}"] = difference
            out["comparisons"].setdefault(key, {})[dataset] = {
                "first": first, "second": second,
                "difference": rows[first]["auroc"] - rows[second]["auroc"],
                "ci": interval(difference), "p": bootstrap_p(difference),
            }
    adjusted = holm({key: bootstrap_p(value) for key, value in differences.items()})
    for key, per_set in out["comparisons"].items():
        for dataset, row in per_set.items():
            row["p_holm"] = adjusted[f"{key}|{dataset}"]
    out["holm_family"] = len(adjusted)
    timing = cas_result.get("timing", {})
    out["wall_seconds"] = timing.get("verifiers", {}).get(CAS, {}).get("wall_seconds")
    return out


def _f(value: float | None, digits: int = 3) -> str:
    return "—" if value is None else f"{value:.{digits}f}"


def _signed(row: dict[str, Any]) -> str:
    low, high = row["ci"]
    mark = "" if row["p_holm"] < 0.05 else " (n.s.)"
    return f"{row['difference']:+.3f} [{low:+.3f}, {high:+.3f}]{mark}"


def write_cas_report(out_dir: Path, screening: Path, cas_run: Path, draws: int = 2000) -> list[Path]:
    """cas_verifier.json (every value) and cas_verifier.md (the summary the README quotes)."""
    result = compare(screening, cas_run, draws)
    sets = [d for d in SETS if d in result["sets"]]
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / "cas_verifier.json"
    json_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    first = result["sets"][sets[0]]
    lines = [
        "# CAS v1 NLI verifier in Stage 1",
        "",
        f"CAS v1 ([repository]({REPO})) checks retrieved passages against each other with "
        "`cross-encoder/nli-deberta-v3-base`. It scores each pair in both directions and averages the "
        "probabilities. Here that rule scores each sentence against its evidence, on CAS's own scale: "
        "contradiction 1, neutral 0.5, entailment 0. The score is that value's expectation, "
        "P(contradiction) + P(neutral) / 2. The threshold is tuned on RAGTruth validation, as for every "
        "Stage 1 verifier.",
        "",
        f"Screening sample ({first['unsupported']} + {first['supported']} sentences per set), the same "
        f"sentences as the screening run `{result['screening']}`; CAS ran on its own in `{result['cas_run']}`. "
        "It was added after the Stage 1 results were known, so no number in the paper includes it. "
        "Written by `scripts/08_cas.py`.",
        "",
        f"| Set | CAS AUROC [95% CI] | CAS balanced accuracy | Rank among {first['verifiers']} | "
        "Same model, one direction (AUROC) | Best fair verifier (AUROC) |",
        "| --- | --- | ---: | ---: | ---: | --- |",
    ]
    for dataset in sets:
        row = result["sets"][dataset]
        low, high = row["auroc_ci"]
        lines.append(f"| {SHORT[dataset]} | {row['auroc']:.3f} [{low:.3f}, {high:.3f}] | "
                     f"{row['balanced_accuracy']:.3f} | {row['rank']} | {row['plain']['auroc']:.3f} | "
                     f"{row['best_fair']['label']} ({row['best_fair']['auroc']:.3f}) |")
    names = {"cas_minus_plain": "CAS − same model, one direction (what CAS's two-way rule adds)",
             "same_size_minus_cas": "DeBERTa-base long NLI − CAS (same size, drop-in replacement)",
             "best_fair_minus_cas": "Best fair verifier − CAS"}
    lines += [
        "",
        f"**Paired AUROC differences** (2,000 paired bootstrap draws; n.s. = not significant after "
        f"Holm correction over all {result['holm_family']} tests):",
        "",
        "| Comparison | " + " | ".join(SHORT[d] for d in sets) + " |",
        "| --- | " + " | ".join("---:" for _ in sets) + " |",
    ]
    for key, label in names.items():
        lines.append(f"| {label} | " + " | ".join(_signed(result["comparisons"][key][d]) for d in sets) + " |")
    lines += [
        "",
        "**AUROC by rule-assigned error type** (each type against every supported sentence):",
        "",
        "| Set | Error type (n) | CAS | Same model, one direction | DeBERTa-base long NLI |",
        "| --- | --- | ---: | ---: | ---: |",
    ]
    for dataset in sets:
        typed = result["sets"][dataset]["by_error_type"]
        for kind in TYPES:
            n = typed[CAS][kind]["n"]
            if n < 20:  # too few sentences for a stable AUROC
                continue
            lines.append(f"| {SHORT[dataset]} | {kind.title()} ({n}) | "
                         + " | ".join(_f(typed[name][kind]["auroc"]) for name in (CAS, PLAIN, SAME_SIZE)) + " |")
    lines += ["", "Error types with fewer than 20 sentences are left out."]
    speed = result["sets"].get("ragtruth_test", {})
    if speed.get("sentences_per_second") and speed.get("plain_sentences_per_second"):
        lines.append(f"Speed on RAGTruth test, on this CPU: {speed['sentences_per_second']:.2f} sentences/s, "
                     f"against {speed['plain_sentences_per_second']:.2f} for the one-direction reading; CAS runs "
                     "every input twice.")
    lines.append("")
    md_path = out_dir / "cas_verifier.md"
    md_path.write_text("\n".join(lines), encoding="utf-8")
    return [json_path, md_path]
