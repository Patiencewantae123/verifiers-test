"""Tables, figures and section numbers laid out like the paper (Tables 1-4, Figures 4-5,
Sections 5.1-5.4), recomputed from a run so the revised manuscript can quote them directly.

"Fair" verifiers are those not trained on RAGTruth (the paper excludes LettuceDetect from
averages and correlations); the same rule is applied here.
"""
import csv
from pathlib import Path
from typing import Any

import numpy as np

from .robustness import LEXICAL, NAMES
from .schema import display_label, trained_on_ragtruth

TEST_SETS = ("ragtruth_test", "halu_eval", "halu_eval_single", "faithbench", "llm_aggrefact")
SHORT = {"ragtruth_test": "RAGTruth test", "halu_eval": "HaluEval (output labels)",
         "halu_eval_single": "HaluEval (exact labels)", "faithbench": "FaithBench", "llm_aggrefact": "LLM-AggreFact"}
ROLES = {
    "ragtruth_validation": ("threshold tuning", "QA, data-to-text, summary"),
    "ragtruth_test": ("in-domain test", "QA, data-to-text, summary"),
    "halu_eval": ("unseen domain, output-level labels", "QA, dialogue, summarisation"),
    "halu_eval_single": ("unseen domain, exact sentence labels", "QA, dialogue (one-sentence outputs)"),
    "faithbench": ("second human-labelled domain", "news summaries, 10 LLMs"),
    "llm_aggrefact": ("human-labelled claims", "11 grounding sources"),
}
KINDS = (
    ("Zero-shot NLI, 3-way", ("roberta_large_mnli", "roberta_large_anli", "bart_large_mnli", "deberta_base_nli",
                              "deberta_large_nli", "deberta_long_nli", "crossencoder_deberta_base")),
    ("Binary entailment", ("deberta_large_zeroshot", "modernbert_large_zeroshot", "bge_m3_zeroshot")),
    ("Fact verification", ("albert_vitaminc",)),
    ("Grounding classifiers", ("hhem", "alignscore_base", "alignscore_large", "minicheck_roberta",
                               "minicheck_deberta", "minicheck_flan_t5", "factcg")),
    ("Token-level detectors†", ("lettucedetect_v2", "lettucedetect_large")),
    ("Prompted judges", ("qwen25_judge", "qwen3_small_judge", "qwen3_judge", "granite_guardian",
                         "llm_judge", "llm_judge_logprob", "bespoke_minicheck_q4")),
)
# Sizes of models whose name the run takes from the environment (the local LLM judge).
KNOWN_PARAMS = {"llama3.1:8b-ctx8k": 8030, "llama3.1:8b": 8030}
TYPE_COLUMNS = (("NUMERIC", "NUM"), ("ENTITY", "ENT"), ("UNRESOLVED", "UNRES"))


def _tex(text: str) -> str:
    from .paper import _tex as escape

    return escape(text)


def params(result: dict[str, Any], name: str) -> float | None:
    info = result.get("verifiers", {}).get(name, {})
    return info.get("params_m") or KNOWN_PARAMS.get(info.get("model", ""))


def fmt_params(value: float | None) -> str:
    if not value:
        return "—"
    return f"{value / 1000:.1f}B" if value >= 1000 else f"{value:.0f}M"


def label(result: dict[str, Any], name: str) -> str:
    info = result.get("verifiers", {}).get(name, {})
    return display_label(info, name) + ("†" if trained_on_ragtruth(info) else "")


def trained(result: dict[str, Any], name: str) -> bool:
    return trained_on_ragtruth(result.get("verifiers", {}).get(name, {}))


def sets_in(analysis: dict[str, Any]) -> list[str]:
    return [d for d in TEST_SETS if d in analysis["intervals"]]


def group_lines(groups: list[tuple[str, int]]) -> list[str]:
    """LaTeX headings over groups of columns, with a line under each. A group with no name leaves
    its columns empty; the spans must add up to the number of columns."""
    cells: list[str] = []
    rules, start = [], 1
    for name, span in groups:
        if name:
            cells.append(rf"\multicolumn{{{span}}}{{c}}{{{name}}}")
            rules.append(rf"\cmidrule(lr){{{start}-{start + span - 1}}}")
        else:
            cells += [""] * span
        start += span
    return [" & ".join(cells) + r" \\", " ".join(rules)]


def _write(stem: Path, header: list[str], rows: list[list[str]], tex_header: list[str], tex_rows: list[list[str]],
           caption: str, label_: str, align: str, wide: bool = False, groups: list[tuple[str, int]] | None = None,
           rule_after: set[int] | None = None) -> list[Path]:
    with stem.with_suffix(".csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(header)
        writer.writerows(rows)
    env = "table*" if wide else "table"
    lines = [rf"\begin{{{env}}}[t]", r"\centering", r"\small", rf"\caption{{{caption}}}", rf"\label{{{label_}}}",
             rf"\begin{{tabular}}{{{align}}}", r"\toprule"]
    if groups:
        lines += group_lines(groups)
    lines += [" & ".join(tex_header) + r" \\", r"\midrule"]
    for index, cells in enumerate(tex_rows):
        lines.append(" & ".join(cells) + r" \\")
        if rule_after and index in rule_after:
            lines.append(r"\midrule")
    lines += [r"\bottomrule", r"\end{tabular}", rf"\end{{{env}}}", ""]
    stem.with_suffix(".tex").write_text("\n".join(lines), encoding="utf-8")
    return [stem.with_suffix(".csv"), stem.with_suffix(".tex")]


# ---------------------------------------------------------------- Table 1

def table1(out: Path, result: dict[str, Any], confirm_result: dict[str, Any] | None,
           extra_full: dict[str, dict[str, int]] | None = None) -> list[Path]:
    header = ["Set", "Role", "Tasks", "Sentences", "Unsupported", "Evaluated sample"]
    if confirm_result:
        header.append("Confirmatory sample")
    rows = []
    for name in ("ragtruth_validation", *TEST_SETS):
        entry = result["datasets"].get(name, {})
        full = (extra_full or {}).get(name) or (
            {"sentences": entry.get("full_sentences"), "unsupported": entry.get("full_unsupported")}
            if entry.get("status", "OK") == "OK" and entry.get("full_sentences") else None)
        if not full:
            continue
        role, tasks = ROLES[name]
        sample = (f"{entry['unsupported']} + {entry['sentences'] - entry['unsupported']}"
                  if entry.get("sentences") else "running")
        row = [NAMES.get(name, name).replace(" (output-level labels)", "") if name != "ragtruth_validation"
               else "RAGTruth validation", role, tasks, f"{full['sentences']:,}",
               f"{full['unsupported']:,} ({100 * full['unsupported'] / full['sentences']:.1f}%)", sample]
        if confirm_result:
            other = confirm_result["datasets"].get(name, {})
            row.append(f"{other['unsupported']:,} + {other['sentences'] - other['unsupported']:,}"
                       if other.get("sentences") else "—")
        rows.append(row)
    tex = [[_tex(c) for c in r] for r in rows]
    return _write(out / "table1_evaluation_sets", header, rows, [_tex(h) for h in header], tex,
                  "Evaluation sets after sentence segmentation. Samples are class-balanced (unsupported + "
                  "supported) and nested: each larger sample contains the smaller one.",
                  "tab:sets", "lll" + "r" * (len(header) - 3), wide=True)


# ---------------------------------------------------------------- Table 2

def table2(out: Path, result: dict[str, Any]) -> list[Path]:
    status = result.get("status", {})
    rows, tex = [], []
    for kind, names in KINDS:
        present = [n for n in names if status.get(n, {}).get("status") == "OK"]
        if not present:
            continue
        text = "; ".join(f"{label(result, n).rstrip(chr(8224))} ({fmt_params(params(result, n))})" for n in present)
        rows.append([kind, text])
        tex.append([_tex(kind), _tex(text)])
    skipped = [f"{label(result, n)} ({status[n]['status'].lower().replace('_', ' ')}: {status[n].get('reason', '')[:60].rstrip('. ')})"
               for n in status if status[n].get("status") not in ("OK", None) and n in result.get("verifiers", {})]
    if skipped:
        rows.append(["Not scored", "; ".join(skipped)])
        tex.append(["Not scored", _tex("; ".join(skipped))])
    return _write(out / "table2_verifiers", ["Kind", "Verifiers"], rows, ["Kind", "Verifiers"], tex,
                  "Verifiers evaluated, grouped by kind (parameters in parentheses). $^\\dagger$ Trained on "
                  "RAGTruth; excluded from averages.", "tab:verifiers", "lp{0.78\\textwidth}", wide=True)


# ---------------------------------------------------------------- Table 3

def table3(out: Path, analysis: dict[str, Any], result: dict[str, Any]) -> list[Path]:
    """Columns as in the paper's Table 3, with the label-exact HaluEval set (and FaithBench
    when present) added. Bold: best fair value; underlined AUROC: tied with it (Holm)."""
    sets = sets_in(analysis)
    rows_by = {d: analysis["intervals"][d]["rows"] for d in sets}
    names = [n for n in rows_by["ragtruth_test"] if n != LEXICAL]
    order = sorted([n for n in names if trained(result, n)], key=lambda n: -rows_by["ragtruth_test"][n]["balanced_accuracy"])
    order += sorted([n for n in names if not trained(result, n)], key=lambda n: -rows_by["ragtruth_test"][n]["balanced_accuracy"])
    exact = "halu_eval_single" if "halu_eval_single" in sets else "halu_eval"
    best = {(d, m): max((rows_by[d][n][m] for n in names if not trained(result, n) and n in rows_by[d]), default=None)
            for d in sets for m in ("balanced_accuracy", "auroc")}
    header = ["Verifier", "Params"] + [f"{SHORT[d]} {m}" for d in sets for m in ("BA", "AUROC")] + [
        f"AUROC drop ({SHORT[exact]})", "Sent./s"]
    rows, tex = [], []
    for name in order:
        cells = [label(result, name), fmt_params(params(result, name))]
        tex_cells = [_tex(label(result, name)).replace("†", r"$^\dagger$"), fmt_params(params(result, name))]
        for d in sets:
            row = rows_by[d].get(name)
            for metric in ("balanced_accuracy", "auroc"):
                if row is None:
                    cells.append("")
                    tex_cells.append("—")
                    continue
                value = f"{row[metric]:.3f}"
                cells.append(value)
                if not trained(result, name) and best[(d, metric)] is not None and abs(row[metric] - best[(d, metric)]) < 1e-9:
                    value = rf"\textbf{{{value}}}"
                elif metric == "auroc" and row.get("tied_with_best_auroc_fair"):
                    value = rf"\underline{{{value}}}"
                tex_cells.append(value)
        drop = rows_by["ragtruth_test"][name]["auroc"] - rows_by[exact][name]["auroc"] if name in rows_by[exact] else None
        speed = result.get("metrics", {}).get(name, {}).get("ragtruth_test", {}).get("sentences_per_second")
        speed_text = "" if not speed else f"{speed:.1f}"
        cells += ["" if drop is None else f"{drop:.3f}", speed_text]
        tex_cells += ["" if drop is None else (f"{drop:.3f}" if drop >= 0 else f"$-${abs(drop):.3f}"), speed_text]
        rows.append(cells)
        tex.append(tex_cells)
    groups = [("", 2)] + [(SHORT[d], 2) for d in sets] + [("", 2)]
    tex_header = ["Verifier", "Params"] + ["BA", "AUROC"] * len(sets) + ["AUROC drop", "Sent./s"]
    sample = analysis["intervals"]["ragtruth_test"]
    caption = (f"Detection of unsupported sentences, sorted by RAGTruth balanced accuracy (BA). Sample: "
               f"{sample['unsupported']} unsupported and {sample['supported']} supported sentences per set. "
               "Bold: best value among verifiers not trained on RAGTruth; underlined AUROC: not significantly "
               "below it (paired bootstrap, Holm-corrected). AUROC drop: RAGTruth minus "
               f"{SHORT[exact]}. $^\\dagger$ Trained on RAGTruth.")
    trained_count = sum(trained(result, n) for n in order)
    return _write(out / "table3_detection", header, rows, tex_header, tex, caption, "tab:detection",
                  "lr" + "rr" * len(sets) + "rr", wide=True, groups=groups,
                  rule_after={trained_count - 1} if trained_count else None)


# ---------------------------------------------------------------- Table 4

def table4(out: Path, analysis: dict[str, Any], result: dict[str, Any]) -> list[Path]:
    sets = sets_in(analysis)
    names = [n for n in analysis["intervals"]["ragtruth_test"]["rows"] if n != LEXICAL]
    rt = analysis["intervals"]["ragtruth_test"]["rows"]
    order = sorted([n for n in names if trained(result, n)], key=lambda n: -rt[n]["balanced_accuracy"])
    order += sorted([n for n in names if not trained(result, n)], key=lambda n: -rt[n]["balanced_accuracy"])
    columns = [(d, kind, short) for d in sets for kind, short in TYPE_COLUMNS
               if analysis["groups"][d]["rule_types"][kind]["n"] > 0]
    header = ["Verifier"] + [f"{SHORT[d]} {short} (n={analysis['groups'][d]['rule_types'][kind]['n']})"
                             for d, kind, short in columns]
    rows = []
    for name in order + [LEXICAL]:
        cells = [label(result, name) if name != LEXICAL else "Lexical novelty baseline"]
        for d, kind, _ in columns:
            value = analysis["groups"][d]["rule_types"][kind]["per_verifier"].get(name, {}).get("value")
            cells.append("" if value is None else f"{value:.2f}")
        rows.append(cells)
    tex = [[_tex(r[0]).replace("†", r"$^\dagger$")] + r[1:] for r in rows]
    groups = [("", 1)] + [(SHORT[d], sum(1 for c in columns if c[0] == d)) for d in sets
                          if any(c[0] == d for c in columns)]
    tex_header = ["Verifier"] + [f"{short} ({analysis['groups'][d]['rule_types'][kind]['n']})" for d, kind, short in columns]
    negation = ", ".join(f"{analysis['groups'][d]['rule_types']['NEGATION']['n']}" for d in sets)
    caption = ("Recall by rule-assigned error type at the tuned threshold (number of unsupported sentences of "
               f"that type in parentheses). NEGATION ({negation} sentences) is omitted because its counts are "
               "too small to interpret. $^\\dagger$ Trained on RAGTruth.")
    trained_count = sum(trained(result, n) for n in order)
    return _write(out / "table4_recall_by_error_type", header, rows, tex_header, tex, caption, "tab:types",
                  "l" + "r" * len(columns), wide=True, groups=groups,
                  rule_after={trained_count - 1, len(order) - 1} if trained_count else {len(order) - 1})


# ---------------------------------------------------------------- Figure 5

def figure5(analysis: dict[str, Any], plt: Any, plots: Any) -> Any:
    """Share of each set's unsupported sentences per rule-assigned type (rules only)."""
    sets = sets_in(analysis)
    kinds = ["NUMERIC", "ENTITY", "NEGATION", "MULTI_PASSAGE", "UNRESOLVED"]
    fig, ax = plt.subplots(figsize=(3.4, 0.36 * len(kinds) * len(sets) / 1.6 + 0.9))
    height = 0.8 / len(sets)
    for index, dataset in enumerate(sets):
        types = analysis["groups"][dataset]["rule_types"]
        total = sum(types[k]["n"] for k in kinds)
        for row, kind in enumerate(kinds):
            share = types[kind]["n"] / total if total else 0
            y = row - 0.4 + height * (index + 0.5)
            ax.barh(y, share, height=height * 0.88, color=plots.DATASET_COLORS.get(dataset, plots.INK_MUTED))
            ax.text(share + 0.012, y, f"{100 * share:.1f}%", va="center", fontsize=6.5, color=plots.INK_SECONDARY)
    ax.set_yticks(range(len(kinds)), [k.replace("_", " ").title() for k in kinds])
    ax.set_ylim(len(kinds) - 0.5, -0.5)
    ax.set_xlim(0, 1.08)
    ax.set_xticks([0, 0.25, 0.5, 0.75, 1], ["0%", "25%", "50%", "75%", "100%"])
    from matplotlib.patches import Patch

    handles = [Patch(color=plots.DATASET_COLORS.get(d, plots.INK_MUTED),
                     label=f"{SHORT[d]} (n={sum(analysis['groups'][d]['rule_types'][k]['n'] for k in kinds)})")
               for d in sets]
    # Upper right is empty: the typed classes are all far below 50%.
    ax.legend(handles=handles, loc="upper right", fontsize=6.5, frameon=False, handlelength=1, handleheight=0.8)
    return fig


# ---------------------------------------------------------------- Section numbers

def _fair_mean(rows: dict[str, Any], names: list[str], metric: str) -> float:
    return float(np.mean([rows[n][metric] for n in names]))


def section_numbers(analysis: dict[str, Any], result: dict[str, Any]) -> dict[str, Any]:
    from scipy.stats import spearmanr

    sets = sets_in(analysis)
    rows = {d: analysis["intervals"][d]["rows"] for d in sets}
    rt = rows["ragtruth_test"]
    fair = [n for n in rt if n != LEXICAL and not trained(result, n)]
    out: dict[str, Any] = {"fair_verifiers": len(fair), "sample": {
        d: [analysis["intervals"][d]["unsupported"], analysis["intervals"][d]["supported"]] for d in sets}}

    def best(d: str, metric: str) -> dict[str, Any]:
        name = max((n for n in fair if n in rows[d]), key=lambda n: rows[d][n][metric])
        return {"verifier": label(result, name), "value": rows[d][name][metric],
                "ci": rows[d][name][f"{metric}_ci"],
                "tied": sorted(label(result, n) for n in fair if n in rows[d] and rows[d][n].get(f"tied_with_best_{metric}_fair"))}

    out["5.1_in_domain"] = {"best_ba": best("ragtruth_test", "balanced_accuracy"),
                            "best_auroc": best("ragtruth_test", "auroc"),
                            "trained_on_ragtruth_ba": {label(result, n): rt[n]["balanced_accuracy"] for n in rt
                                                       if n != LEXICAL and trained(result, n)},
                            "lowest_auroc": sorted((rt[n]["auroc"], label(result, n)) for n in fair)[:2]}
    transfer = {}
    for d in [s for s in sets if s != "ragtruth_test"]:
        both = [n for n in fair if n in rows[d]]
        ba_rt, ba_d = _fair_mean(rt, both, "balanced_accuracy"), _fair_mean(rows[d], both, "balanced_accuracy")
        au_rt, au_d = _fair_mean(rt, both, "auroc"), _fair_mean(rows[d], both, "auroc")
        rho, p = spearmanr([rt[n]["balanced_accuracy"] for n in both], [rows[d][n]["balanced_accuracy"] for n in both])
        drops = {label(result, n): rt[n]["auroc"] - rows[d][n]["auroc"] for n in rt if n != LEXICAL and n in rows[d]}
        lower = sum(rows[d][n]["balanced_accuracy"] < rt[n]["balanced_accuracy"] for n in both)
        top3 = sorted(both, key=lambda n: -rows[d][n]["auroc"])[:3]
        transfer[d] = {"mean_ba": [ba_rt, ba_d, ba_d - ba_rt], "mean_auroc": [au_rt, au_d, au_d - au_rt],
                       "spearman_ba_vs_ragtruth": [float(rho), float(p)], "verifiers_with_lower_ba": [lower, len(both)],
                       "best_ba": best(d, "balanced_accuracy"), "best_auroc": best(d, "auroc"),
                       "top3_auroc": [(label(result, n), rows[d][n]["auroc"], drops[label(result, n)]) for n in top3],
                       "auroc_drop": drops}
    out["5.2_transfer"] = transfer
    size = {}
    for d in sets:
        sized = [n for n in fair if n in rows[d] and params(result, n)]
        rho, p = spearmanr([params(result, n) for n in sized], [rows[d][n]["balanced_accuracy"] for n in sized])
        rho_auc, p_auc = spearmanr([params(result, n) for n in sized], [rows[d][n]["auroc"] for n in sized])
        ranking = sorted(sized, key=lambda n: -rows[d][n]["balanced_accuracy"])
        largest = sorted(sized, key=lambda n: -params(result, n))[:3]
        size[d] = {"spearman_size_ba": [float(rho), float(p), len(sized)], "spearman_size_auroc": [float(rho_auc), float(p_auc)],
                   "largest_rank_ba": {label(result, n): [ranking.index(n) + 1, len(sized), fmt_params(params(result, n))]
                                       for n in largest}}
    out["5.3_size"] = size
    types = {}
    for d in sets:
        groups = analysis["groups"][d]["rule_types"]
        total = sum(g["n"] for g in groups.values())
        per = {k: {"n": g["n"], "share": g["n"] / total if total else None} for k, g in groups.items()}
        for kind in ("NUMERIC", "ENTITY", "UNRESOLVED"):
            values = [groups[kind]["per_verifier"][n]["value"] for n in fair
                      if groups[kind]["per_verifier"].get(n, {}).get("value") is not None]
            per[kind].update({"median_recall": float(np.median(values)) if values else None,
                              "mean_recall": float(np.mean(values)) if values else None})
        typed = [g for k, g in groups.items() if k != "UNRESOLVED" and g["n"]]
        pooled = [sum(g["per_verifier"][n]["value"] * g["n"] for g in typed) / sum(g["n"] for g in typed)
                  for n in fair] if typed else []
        entity = groups["ENTITY"]["per_verifier"]
        unresolved = groups["UNRESOLVED"]["per_verifier"]
        per["typed_mean_recall"] = float(np.mean(pooled)) if pooled else None
        per["verifiers_entity_recall_ge_0.8"] = sum(1 for n in fair if (entity.get(n, {}).get("value") or 0) >= 0.8)
        per["verifiers_unresolved_recall_gt_0.7"] = sorted(label(result, n) for n in fair
                                                           if (unresolved.get(n, {}).get("value") or 0) > 0.7)
        types[d] = per
    out["5.4_error_types"] = types
    out["6.2_uncertainty"] = {d: {"median_ci_half_width_auroc": float(np.median([(r["auroc_ci"][1] - r["auroc_ci"][0]) / 2
                                                                                   for n, r in rows[d].items() if n != LEXICAL])),
                                  "median_ci_half_width_ba": float(np.median([(r["balanced_accuracy_ci"][1] - r["balanced_accuracy_ci"][0]) / 2
                                                                                 for n, r in rows[d].items() if n != LEXICAL])),
                                  "tied_with_best_fair_auroc": sum(bool(r.get("tied_with_best_auroc_fair"))
                                                                   for n, r in rows[d].items() if n != LEXICAL)}
                              for d in sets}
    return out


# ---------------------------------------------------------------- Ensembles and improvement over v1

# Values printed in manuscript v1 (quoted for comparison only).
MANUSCRIPT_V1 = {"best_auroc_ragtruth": 0.887, "best_ba_ragtruth": 0.787, "best_auroc_halueval": 0.710,
                 "mean_auroc_change_halueval": -0.123}
METHOD_NAMES = {"best_single": "Best single verifier (chosen on validation)", "top3": "Top-3 average",
                "stacked": "Stacked (logistic regression)", "family": "One per model family"}


def ensemble_gains(ensembles: dict[str, Any]) -> dict[tuple[str, str], dict[str, Any]]:
    """Each ensemble's AUROC gain over the validation-chosen verifier, Holm-corrected over every
    (set, method) comparison, as the paper's other tests are; `significant` = a corrected gain."""
    from .robustness import holm

    raw = {(d, m): v["auroc_gain_vs_best_single"] for d, block in ensembles["sets"].items()
           for m, v in block["methods"].items() if v.get("auroc_gain_vs_best_single")}
    adjusted = holm({key: gain["p"] for key, gain in raw.items()})
    return {key: {**gain, "p_holm": adjusted[key], "significant": gain["difference"] > 0 and adjusted[key] < 0.05}
            for key, gain in raw.items()}


def table6_ensembles(out: Path, ensembles: dict[str, Any]) -> list[Path]:
    sets = [d for d in TEST_SETS if d in ensembles["sets"]]
    gains = ensemble_gains(ensembles)
    header = ["Method"] + [f"{SHORT[d]} {m}" for d in sets for m in ("AUROC", "AUROC 95% CI", "AUROC gain", "BA")]
    rows, tex = [], []
    for method in ("best_single", "top3", "stacked", "family"):
        cells, tex_cells = [METHOD_NAMES[method]], [METHOD_NAMES[method]]
        for d in sets:
            v = ensembles["sets"][d]["methods"][method]
            gain = v.get("auroc_gain_vs_best_single")
            gain_text = "" if gain is None else f"{gain['difference']:+.3f}"
            significant = gain is not None and gains[(d, method)]["significant"]
            cells +=[f"{v['auroc']:.3f}", f"[{v['auroc_ci'][0]:.2f}, {v['auroc_ci'][1]:.2f}]", gain_text,
                      f"{v['balanced_accuracy']:.3f}"]
            auc = f"{v['auroc']:.3f}"
            tex_cells += [rf"\textbf{{{auc}}}" if significant else auc,
                          "—" if gain is None else gain_text.replace("-", "$-$"),
                          f"{v['balanced_accuracy']:.3f}"]
        rows.append(cells)
        tex.append(tex_cells)
    oracle, tex_oracle = ["Best single verifier on the test set (oracle)"], ["Best single verifier on the test set (oracle)"]
    for d in sets:
        o = ensembles["sets"][d]["oracle_single"]
        oracle += [f"{o['auroc']:.3f}", o["verifier"], "", ""]
        tex_oracle += [f"{o['auroc']:.3f}", "", ""]
    rows.append(oracle)
    tex.append([_tex(c) for c in tex_oracle])
    groups = [("", 1)] + [(SHORT[d], 3) for d in sets]
    tex_header = ["Method"] + ["AUROC", "Gain", "BA"] * len(sets)
    caption = ("Combining verifiers. Every ensemble and threshold is fitted on RAGTruth validation only. Gain: "
               "paired-bootstrap mean AUROC difference against the single verifier with the best validation AUROC "
               f"({_tex(ensembles['best_single'])}); bold: a gain significant after Holm correction over all "
               f"{len(gains)} comparisons. Top-3: "
               f"{_tex(', '.join(ensembles['top3']))}. One per family: {_tex(', '.join(ensembles['family']))}. "
               "The oracle row picks the best verifier with the test labels and cannot be chosen in practice.")
    return _write(out / "table6_ensembles", header, rows, tex_header, tex, caption, "tab:ensembles",
                  "l" + "rrr" * len(sets), wide=True, groups=groups, rule_after={3})


def table7_improvement(out: Path, numbers: dict[str, Any], ensembles: dict[str, Any]) -> list[Path]:
    """Headline numbers of manuscript v1 next to the revised best single verifier and ensemble."""
    best = numbers["5.1_in_domain"]
    transfer = numbers["5.2_transfer"]
    ens = ensembles["sets"]
    stacked_rt = ens["ragtruth_test"]["methods"]["stacked"]
    rows = [
        ["Best AUROC, RAGTruth test", f"{MANUSCRIPT_V1['best_auroc_ragtruth']:.3f}",
         f"{best['best_auroc']['value']:.3f} ({best['best_auroc']['verifier']})", f"{stacked_rt['auroc']:.3f} (stacked)"],
        ["Best balanced accuracy, RAGTruth test", f"{MANUSCRIPT_V1['best_ba_ragtruth']:.3f}",
         f"{best['best_ba']['value']:.3f} ({best['best_ba']['verifier']})",
         f"{stacked_rt['balanced_accuracy']:.3f} (stacked)"],
    ]
    if "halu_eval_single" in transfer and "halu_eval_single" in ens:
        exact, family = transfer["halu_eval_single"], ens["halu_eval_single"]["methods"]["family"]
        rows += [
            ["Best AUROC, HaluEval", f"{MANUSCRIPT_V1['best_auroc_halueval']:.3f} (output-level labels)",
             f"{exact['best_auroc']['value']:.3f} ({exact['best_auroc']['verifier']}, exact labels)",
             f"{family['auroc']:.3f} (one per family, exact labels)"],
            ["Mean AUROC change, RAGTruth to HaluEval", f"{MANUSCRIPT_V1['mean_auroc_change_halueval']:+.3f}",
             f"{exact['mean_auroc'][2]:+.3f} (exact labels)", ""],
        ]
    header = ["Measure", "Manuscript v1", "Revised: best single verifier", "Revised: ensemble"]
    tex = [[_tex(c).replace("-0.", "$-$0.") for c in r] for r in rows]
    sizes = {tuple(n) for n in numbers["sample"].values()}  # (unsupported, supported) per set
    revised = (f"{next(iter(sizes))[0]:,} + {next(iter(sizes))[1]:,} per set" if len(sizes) == 1
               else "samples as in Table 1")
    return _write(out / "table7_improvement", header, rows, header, tex,
                  f"Headline results of manuscript v1 (200 + 200 per set) and of the revised evaluation ({revised}). "
                  "Ensembles are fitted on RAGTruth validation only.", "tab:improvement",
                  "lp{0.2\\textwidth}p{0.3\\textwidth}p{0.24\\textwidth}", wide=True)


def figure8_ensembles(ensembles: dict[str, Any], plt: Any, plots: Any) -> Any:
    """AUROC with 95% intervals of each method, one panel per test set; dashed line = oracle."""
    sets = [d for d in TEST_SETS if d in ensembles["sets"]]
    methods = ["best_single", "top3", "stacked", "family"]
    fig, axes = plt.subplots(1, len(sets), sharey=True, squeeze=False, figsize=(7.0, 1.9))
    axes = list(axes[0])
    gains = ensemble_gains(ensembles)
    for ax, d in zip(axes, sets, strict=True):
        color = plots.DATASET_COLORS.get(d, plots.INK_MUTED)
        block = ensembles["sets"][d]
        for y, m in enumerate(methods):
            v = block["methods"][m]
            ax.plot(v["auroc_ci"], [y, y], color=color, linewidth=1.8, solid_capstyle="round")
            baseline = (d, m) not in gains
            filled = baseline or gains[(d, m)]["significant"]
            ax.plot(v["auroc"], y, "s" if baseline else "o", markersize=5, markeredgewidth=1.4, markeredgecolor=color,
                    markerfacecolor=color if filled else plots.SURFACE)
            ax.text(v["auroc_ci"][1] + 0.006, y, f"{v['auroc']:.3f}", va="center", fontsize=6.5,
                    color=plots.INK_SECONDARY)
        oracle = block["oracle_single"]["auroc"]
        ax.axvline(oracle, color=plots.BASELINE, linewidth=0.8, linestyle=(0, (3, 3)))
        ax.text(oracle, -0.55, " oracle", fontsize=6, color=plots.INK_MUTED, va="bottom")
        ax.set_title(SHORT[d], loc="left", fontsize=8, color=plots.INK, fontweight="semibold")
        low = min(block["methods"][m]["auroc_ci"][0] for m in methods)
        high = max(oracle, max(block["methods"][m]["auroc_ci"][1] for m in methods))
        ax.set_xlim(max(0.3, int(low * 20) / 20), min(1.02, high + 0.06))
    axes[0].set_yticks(range(len(methods)),
                       [METHOD_NAMES[m].replace(" (chosen on validation)", "\n(chosen on validation)") for m in methods])
    axes[0].set_ylim(len(methods) - 0.4, -0.7)
    from matplotlib.lines import Line2D

    ink = plots.INK_SECONDARY
    handles = [Line2D([], [], marker="s", linestyle="", markersize=5, color=ink, label="Baseline"),
               Line2D([], [], marker="o", linestyle="", markersize=5, color=ink, label="Significantly above the baseline (Holm)"),
               Line2D([], [], marker="o", linestyle="", markersize=5, markerfacecolor=plots.SURFACE,
                      markeredgecolor=ink, markeredgewidth=1.4, label="Not significantly different")]
    fig.legend(handles=handles, loc="lower left", bbox_to_anchor=(0.0, 1.0), ncols=3, fontsize=7, frameon=False,
               handletextpad=0.3, columnspacing=1.4, labelcolor=ink)
    return fig
