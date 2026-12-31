"""Data files for the results dashboard, laid out like the paper (Sections 5.1-5.4).

    py scripts/05_dashboard_data.py [--run results/<run>] [--out results_old/not_in_paper/dashboard]

Writes models.json (AUROC and BA with 95% intervals per set), claims.json (the manuscript's
v1 numbers next to the current ones), error_types.json (rule-typed vs unresolved recall) and
runs.json (which evaluation runs are done). Each file is JSON {rows, meta}; meta carries this
script's text and its input, so every number can be traced to a run's prediction files.
"""
import argparse
import json
from pathlib import Path

import yaml

from ragverifier.paper_layout import fmt_params, params, section_numbers
from ragverifier.robustness import LEXICAL, analyse
from ragverifier.schema import display_label, trained_on_ragtruth

JUDGES = {"causal_judge", "api_judge", "ollama_minicheck"}
SETS = (("ragtruth", "ragtruth_test"), ("halueval", "halu_eval"), ("halueval_exact", "halu_eval_single"),
        ("faithbench", "faithbench"))
# Values printed in manuscript v1 (the PDF under review), quoted for comparison only.
V1 = {"auroc_drop_halueval": -0.123, "ba_drop_halueval": -0.096, "losing_ba": "22 of 22",
      "best_auroc_ragtruth": (0.887, "FactCG-DeBERTa"), "best_ba_ragtruth": (0.787, "MiniCheck-DeBERTa"),
      "best_auroc_halueval": (0.710, "DeBERTa-base long NLI"), "size_rho_ragtruth": 0.15,
      "unresolved_recall_halueval": 0.54, "typed_recall_halueval": 0.90}


def latest_run_with(dataset: str) -> Path:
    for run in sorted(Path("results").glob("01_diagnose_*"), reverse=True):
        if any(run.glob(f"predictions_*_{dataset}.csv")):
            return run
    raise SystemExit(f"No run has predictions for {dataset}.")


def model_rows(analysis: dict, result: dict) -> list[dict]:
    info = result.get("verifiers", {})
    blocks = analysis["intervals"]
    rows = []
    for name in (n for n in blocks["ragtruth_test"]["rows"] if n != LEXICAL):
        meta = info.get(name, {})
        speed = result.get("metrics", {}).get(name, {}).get("ragtruth_test", {}).get("sentences_per_second")
        row = {"id": name, "label": display_label(meta, name),
               "kind": "Prompted judge" if meta.get("kind") in JUDGES else "Encoder verifier",
               "params": fmt_params(params(result, name)), "params_m": params(result, name),
               "trained_on_ragtruth": trained_on_ragtruth(meta),
               "sentences_per_second": None if speed is None else round(speed, 2)}
        for key, dataset in SETS:
            entry = blocks.get(dataset, {}).get("rows", {}).get(name)
            if entry is None:
                continue
            row[f"{key}_auroc"] = round(entry["auroc"], 4)
            row[f"{key}_auroc_lo"] = round(entry["auroc_ci"][0], 4)
            row[f"{key}_auroc_hi"] = round(entry["auroc_ci"][1], 4)
            row[f"{key}_ba"] = round(entry["balanced_accuracy"], 4)
            row[f"{key}_tied_best"] = (entry["gap_to_best_auroc_fair_ci"][0] <= 0
                                       if entry.get("tied_with_best_auroc_fair") is None
                                       else bool(entry["tied_with_best_auroc_fair"]))
        rows.append(row)
    return rows


def claim_rows(numbers: dict, analysis: dict | None = None) -> list[dict]:
    transfer = numbers["5.2_transfer"]
    out_level, exact = transfer.get("halu_eval", {}), transfer.get("halu_eval_single", {})
    best = numbers["5.1_in_domain"]
    types = numbers["5.4_error_types"]
    rows = [
        {"key": "auroc_drop", "section": "5.2", "claim": "Mean AUROC change, RAGTruth to HaluEval",
         "v1": V1["auroc_drop_halueval"], "v1_text": "output-level labels",
         "now": round(out_level["mean_auroc"][2], 3), "now_text": "output-level labels",
         "now2": round(exact["mean_auroc"][2], 3), "now2_text": "exact labels", "verdict": "Revise"},
        {"key": "ba_drop", "section": "5.2", "claim": "Mean balanced accuracy change, RAGTruth to HaluEval",
         "v1": V1["ba_drop_halueval"], "v1_text": "output-level labels",
         "now": round(out_level["mean_ba"][2], 3), "now_text": "output-level labels",
         "now2": round(exact["mean_ba"][2], 3), "now2_text": "exact labels", "verdict": "Revise"},
        {"key": "losing", "section": "5.2", "claim": "Verifiers whose balanced accuracy falls on HaluEval",
         "v1": None, "v1_text": V1["losing_ba"],
         "now": out_level["verifiers_with_lower_ba"][0], "now_text": f"of {out_level['verifiers_with_lower_ba'][1]}, output-level",
         "now2": exact["verifiers_with_lower_ba"][0], "now2_text": f"of {exact['verifiers_with_lower_ba'][1]}, exact labels",
         "verdict": "Revise"},
        {"key": "best_auroc_rt", "section": "5.1", "claim": "Best AUROC on RAGTruth test (fair verifiers)",
         "v1": V1["best_auroc_ragtruth"][0], "v1_text": V1["best_auroc_ragtruth"][1],
         "now": round(best["best_auroc"]["value"], 3), "now_text": best["best_auroc"]["verifier"],
         "now2": None, "now2_text": f"{len(best['best_auroc']['tied'])} tied for first", "verdict": "Revise"},
        {"key": "best_ba_rt", "section": "5.1", "claim": "Best balanced accuracy on RAGTruth test (fair verifiers)",
         "v1": V1["best_ba_ragtruth"][0], "v1_text": V1["best_ba_ragtruth"][1],
         "now": round(best["best_ba"]["value"], 3), "now_text": best["best_ba"]["verifier"],
         "now2": None, "now2_text": f"{len(best['best_ba']['tied'])} tied for first", "verdict": "Revise"},
        {"key": "best_auroc_he", "section": "5.2", "claim": "Best AUROC on HaluEval (fair verifiers)",
         "v1": V1["best_auroc_halueval"][0], "v1_text": V1["best_auroc_halueval"][1],
         "now": round(out_level["best_auroc"]["value"], 3), "now_text": out_level["best_auroc"]["verifier"] + ", output-level",
         "now2": round(exact["best_auroc"]["value"], 3), "now2_text": exact["best_auroc"]["verifier"] + ", exact labels",
         "verdict": "Holds, with a tie"},
        {"key": "size", "section": "5.3", "claim": "Spearman ρ, model size vs balanced accuracy (RAGTruth)",
         "v1": V1["size_rho_ragtruth"], "v1_text": "22 verifiers",
         "now": round(numbers["5.3_size"]["ragtruth_test"]["spearman_size_ba"][0], 2),
         "now_text": f"p = {numbers['5.3_size']['ragtruth_test']['spearman_size_ba'][1]:.2f}, "
                     f"{numbers['5.3_size']['ragtruth_test']['spearman_size_ba'][2]} verifiers",
         "now2": None, "now2_text": "", "verdict": "Soften"},
        {"key": "unresolved", "section": "5.4", "claim": "Mean recall on rule-unresolved hallucinations (HaluEval)",
         "v1": V1["unresolved_recall_halueval"], "v1_text": "output-level labels",
         "now": round(types["halu_eval"]["UNRESOLVED"]["mean_recall"], 2), "now_text": "output-level labels",
         "now2": round(types["halu_eval_single"]["UNRESOLVED"]["mean_recall"], 2), "now2_text": "exact labels",
         "verdict": "Holds"},
        {"key": "typed", "section": "5.4", "claim": "Mean recall on rule-typed hallucinations (HaluEval)",
         "v1": V1["typed_recall_halueval"], "v1_text": "output-level labels",
         "now": round(types["halu_eval"]["typed_mean_recall"], 2), "now_text": "output-level labels",
         "now2": round(types["halu_eval_single"]["typed_mean_recall"], 2), "now2_text": "exact labels",
         "verdict": "Holds"},
        {"key": "uncertainty", "section": "6.2", "claim": "Half-width of the 95% AUROC interval (median, RAGTruth)",
         "v1": None, "v1_text": "not reported",
         "now": round(numbers["6.2_uncertainty"]["ragtruth_test"]["median_ci_half_width_auroc"], 3),
         "now_text": "{} + {} sentences".format(*numbers["sample"]["ragtruth_test"]), "now2": None, "now2_text": "",
         "verdict": "Done"},
    ]
    judges = (analysis or {}).get("intervals", {}).get("ragtruth_test", {}).get("rows", {})
    if {"llm_judge", "llm_judge_logprob"} <= set(judges):  # same Llama model, two ways of reading its verdict
        rows.append({"key": "judge_scoring", "section": "4", "claim": "Local Llama-3.1-8B judge, AUROC on RAGTruth",
                     "v1": None, "v1_text": "not run (no API key)",
                     "now": round(judges["llm_judge_logprob"]["auroc"], 3), "now_text": "scored by P(Yes)",
                     "now2": round(judges["llm_judge"]["auroc"], 3), "now2_text": "asked to type a probability",
                     "verdict": "Revise"})
    signed = {"auroc_drop", "ba_drop"}
    for row in rows:  # text as the page shows it, one field per table column
        fmt = (lambda v, k=row["key"]: "" if v is None else (f"{v:+.3f}".replace("-", "−") if k in signed
                                                             else (str(v) if isinstance(v, int) else f"{v:.3f}".rstrip("0").rstrip("."))))
        row["v1_display"] = fmt(row["v1"]) or row["v1_text"]
        row["v1_note"] = row["v1_text"] if row["v1"] is not None else ""
        row["now_display"] = fmt(row["now"])
        row["now_note"] = row["now_text"]
        row["also_display"] = fmt(row["now2"]) or row["now2_text"]
        row["also_note"] = row["now2_text"] if row["now2"] is not None else ""
    return rows


def error_rows(numbers: dict) -> list[dict]:
    names = {"ragtruth_test": "RAGTruth test", "halu_eval": "HaluEval, output-level labels",
             "halu_eval_single": "HaluEval, exact labels", "faithbench": "FaithBench"}
    rows = []
    for dataset, title in names.items():
        types = numbers["5.4_error_types"].get(dataset)
        if not types:
            continue
        typed_n = sum(types[k]["n"] for k in ("NUMERIC", "ENTITY", "NEGATION", "MULTI_PASSAGE"))
        rows.append({"set": title, "typed_recall": round(types["typed_mean_recall"], 4),
                     "unresolved_recall": round(types["UNRESOLVED"]["mean_recall"], 4),
                     "typed_n": typed_n, "unresolved_n": types["UNRESOLVED"]["n"],
                     "unresolved_share": round(types["UNRESOLVED"]["share"], 4)})
    return rows


def run_rows() -> list[dict]:
    plans = [("screening200", "Screening, all verifiers", "200 + 200 per set"),
             ("screening400", "Screening, all verifiers", "400 + 400 per set"),
             ("confirmatory", "Confirmatory, 10 verifiers", "up to 1,454 + 1,500 per set")]
    found: dict[str, Path] = {}
    for run in sorted(Path("results").glob("01_diagnose_*")):
        if not (run / "config.yaml").exists():
            continue
        config = yaml.safe_load((run / "config.yaml").read_text(encoding="utf-8"))
        per_class = (config.get("sample") or {}).get("per_class")
        if isinstance(per_class, dict):
            found["confirmatory"] = run
        elif per_class == 400:
            found["screening400"] = run
        elif per_class == 200 and any(run.glob("predictions_*_halu_eval_single.csv")):
            found["screening200"] = run
    rows = []
    for key, name, size in plans:
        run = found.get(key)
        done = len(json.loads((run / "metrics.json").read_text(encoding="utf-8")).get("metrics", {})) \
            if run and (run / "metrics.json").exists() else 0
        status = "Complete" if run and (run / "stage1_table.md").exists() else ("Running" if run else "Queued")
        rows.append({"key": key, "run": name, "sample": size, "status": status, "verifiers_done": done,
                     "folder": run.name if run else ""})
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, help="Run with ragtruth_test, halu_eval and halu_eval_single predictions.")
    parser.add_argument("--out", type=Path, default=Path("results_old/not_in_paper/dashboard"))
    args = parser.parse_args()
    run = args.run or latest_run_with("halu_eval_single")
    result = json.loads((run / "metrics.json").read_text(encoding="utf-8"))
    analysis = analyse(run)
    numbers = section_numbers(analysis, result)
    code = Path(__file__).read_text(encoding="utf-8")
    meta = [{"label": "05_dashboard_data.py", "value": code, "type": "code", "lang": "python"},
            {"label": "Input", "value": f"{run.as_posix()} (prediction files), via ragverifier.robustness.analyse"}]
    args.out.mkdir(parents=True, exist_ok=True)
    for name, rows in (("models", model_rows(analysis, result)), ("claims", claim_rows(numbers, analysis)),
                       ("error_types", error_rows(numbers)), ("runs", run_rows())):
        path = args.out / f"{name}.json"
        path.write_text(json.dumps({"rows": rows, "meta": meta}, indent=1, ensure_ascii=False), encoding="utf-8")
        print(path, len(rows))
    stale = args.out / "objectives.json"
    if stale.exists():
        stale.unlink()


if __name__ == "__main__":
    main()
