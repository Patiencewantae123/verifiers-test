"""Journal assets: figures (PDF + PNG), LaTeX/CSV tables and a numbers file for the text.

Built from two Stage 1 runs: a screening run (every verifier, 400 + 400 sentences per set)
and an optional confirmatory run (pre-specified verifiers on large samples). Everything is
recomputed from saved predictions, so the numbers in the text, tables and figures agree.
"""
import csv
import json
import math
from pathlib import Path
from typing import Any

import numpy as np

from .schema import display_label, trained_on_ragtruth
from .robustness import (
    DATASETS,
    FAMILIES,
    JUDGE_PAIRS,
    LEXICAL,
    LEXICAL_LABEL,
    NAMES,
    SMALL_N,
    analyse,
    interval_figure,
    native_types_figure,
    save_figure,
)

MAIN_SETS = ("ragtruth_test", "halu_eval_single", "faithbench", "llm_aggrefact")
FORMATS = ("pdf", "png")
# Word copies for the manuscript's A4 page (1.25 cm margins, two 8.5 cm columns): a figure is inserted
# at full text width, or at one column if it was drawn narrow. Word sizes a PNG from its DPI field.
WORD_WIDTH_CM = {"full": 18.0, "column": 8.5}


def word_copies(figures: Path, surface: str) -> list[Path]:
    """PNG copies in figures/word: white background, no alpha channel, and a DPI that makes Word
    insert each figure at its printed width (never enlarged, so the text keeps its 7-8 pt)."""
    from PIL import Image

    out = figures / "word"
    out.mkdir(exist_ok=True)
    background = tuple(int(surface.lstrip("#")[i:i + 2], 16) for i in (0, 2, 4))
    paths = []
    for png in sorted(figures.glob("*.png")):
        with Image.open(png) as image:
            natural = image.width / float(image.info.get("dpi", (300, 300))[0])  # inches as drawn
            pixels = np.array(image.convert("RGB"))
        pixels[(pixels == background).all(axis=-1)] = 255  # the off-white chart surface -> page white
        target = WORD_WIDTH_CM["column" if natural <= 4.5 else "full"] / 2.54
        dpi = pixels.shape[1] / min(natural, target)
        path = out / png.name
        Image.fromarray(pixels).save(path, dpi=(dpi, dpi), optimize=True)
        paths.append(path)
    return paths
DATASET_INFO = {
    "ragtruth_test": ("RAGTruth test", "RAG QA, summaries, data-to-text; 6 LLMs",
                      "human spans", "MIT"),
    "halu_eval": ("HaluEval", "QA, dialogue, summaries; ChatGPT-generated hallucinations",
                  "output-level", "MIT"),
    "halu_eval_single": ("HaluEval, one-sentence outputs", "QA and dialogue; same items for both classes",
                         "output-level = sentence-level", "MIT"),
    "faithbench": ("FaithBench", "news summaries; 10 LLMs; hard cases for detectors",
                   "human spans, 1-4 annotators", "CC BY-NC-SA 4.0"),
    "llm_aggrefact": ("LLM-AggreFact", "11 grounded-generation sources", "human claim labels",
                      "evaluation only"),
    "ragtruth_validation": ("RAGTruth validation", "threshold tuning only (from the train split)",
                            "human spans", "MIT"),
}


def _tex(text: str) -> str:
    for char, escaped in (("\\", r"\textbackslash{}"), ("&", r"\&"), ("%", r"\%"), ("$", r"\$"),
                          ("#", r"\#"), ("_", r"\_"), ("{", r"\{"), ("}", r"\}"), ("~", r"\~{}"),
                          ("^", r"\^{}")):
        text = text.replace(char, escaped)
    return text.replace("†", r"$^\dagger$")


def _label(result: dict[str, Any], name: str) -> str:
    if name == LEXICAL:
        return LEXICAL_LABEL
    info = result.get("verifiers", {}).get(name, {})
    return display_label(info, name) + (" †" if trained_on_ragtruth(info) else "")


def _sets(analysis: dict[str, Any], wanted: tuple[str, ...] = MAIN_SETS) -> list[str]:
    return [name for name in wanted if name in analysis["intervals"]]


def _order(analysis: dict[str, Any], sets: list[str]) -> list[str]:
    names = set().union(*(analysis["intervals"][d]["rows"] for d in sets)) - {LEXICAL}
    return sorted(names, key=lambda v: -np.mean([analysis["intervals"][d]["rows"][v]["auroc"]
                                                 for d in sets if v in analysis["intervals"][d]["rows"]]))


def _write_table(stem: Path, header: list[str], rows: list[list[str]], tex_rows: list[list[str]],
                 caption: str, label: str, align: str, tex_header: list[str] | None = None,
                 tex_group_header: str | None = None) -> list[Path]:
    with stem.with_suffix(".csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(header)
        writer.writerows(rows)
    lines = [r"\begin{table}[t]", r"\centering", r"\small", rf"\caption{{{caption}}}", rf"\label{{{label}}}",
             rf"\begin{{tabular}}{{{align}}}", r"\toprule",
             *([tex_group_header] if tex_group_header else []),
             " & ".join(_tex(h) for h in (tex_header or header)) + r" \\",
             r"\midrule"]
    lines += [" & ".join(cells) + r" \\" for cells in tex_rows]
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}", ""]
    stem.with_suffix(".tex").write_text("\n".join(lines), encoding="utf-8")
    return [stem.with_suffix(".csv"), stem.with_suffix(".tex")]


# ---------------------------------------------------------------- tables

def dataset_table(out: Path, screen: dict[str, Any], confirm: dict[str, Any] | None) -> list[Path]:
    header = ["Set", "Content", "Labels", "Sentences", "Unsupported", "Screening n", "Confirmatory n", "Licence"]
    rows, tex = [], []
    for name in (*DATASETS, "ragtruth_validation"):
        entry = screen["datasets"].get(name, {})
        if entry.get("status", "OK") != "OK" or "full_sentences" not in entry and "sentences" not in entry:
            continue
        title, content, labels, licence = DATASET_INFO[name]
        sizes = [f"{entry.get('full_sentences', entry.get('sentences')):,}",
                 f"{entry.get('full_unsupported', entry.get('unsupported')):,}",
                 f"{entry['unsupported']:,} + {entry['sentences'] - entry['unsupported']:,}"]
        other = (confirm or {}).get("datasets", {}).get(name, {})
        sizes.append(f"{other['unsupported']:,} + {other['sentences'] - other['unsupported']:,}"
                     if other.get("sentences") else "—")
        rows.append([title, content, labels, *sizes, licence])
        tex.append([_tex(cell) for cell in rows[-1]])
    return _write_table(out / "tab1_datasets", header, rows, tex,
                        "Evaluation sets. Sentence counts are for the full set; samples are class-balanced "
                        "(unsupported + supported).", "tab:datasets", "lllrrrrl")


def results_table(out: Path, stem: str, analysis: dict[str, Any], result: dict[str, Any], sets: list[str],
                  caption: str, label: str) -> list[Path]:
    """AUROC [95% CI] and balanced accuracy per set. Bold: best verifier not trained on
    RAGTruth; underlined: not significantly below it (paired bootstrap, Holm)."""
    header = ["Verifier"] + [f"{NAMES[d]} {m}" for d in sets for m in ("AUROC", "AUROC 95% CI", "BA")]
    rows, tex = [], []
    for name in _order(analysis, sets) + [LEXICAL]:
        cells, tex_cells = [_label(result, name)], [_tex(_label(result, name))]
        for dataset in sets:
            block = analysis["intervals"][dataset]
            row = block["rows"].get(name)
            if row is None:
                cells += ["", "", ""]
                tex_cells += ["—", ""]
                continue
            low, high = row["auroc_ci"]
            cells += [f"{row['auroc']:.3f}", f"[{low:.2f}, {high:.2f}]", f"{row['balanced_accuracy']:.3f}"]
            value = f"{row['auroc']:.3f}"
            if name == block["best"]["auroc_fair"]:
                value = rf"\textbf{{{value}}}"
            elif row.get("tied_with_best_auroc_fair"):
                value = rf"\underline{{{value}}}"
            tex_cells += [rf"{value} {{\scriptsize[{low:.2f}, {high:.2f}]}}", f"{row['balanced_accuracy']:.3f}"]
        rows.append(cells)
        tex.append(tex_cells)
    tex_header = ["Verifier"] + [f"{NAMES[d]} {m}" for d in sets for m in ("AUROC [95% CI]", "BA")]
    return _write_table(out / stem, header, rows, tex, caption, label, "l" + "rr" * len(sets), tex_header)


def native_table(out: Path, analysis: dict[str, Any], result: dict[str, Any]) -> list[Path]:
    header = ["Set", "Human label", "n", "Verifier", "Recall", "95% CI (Wilson)"]
    rows, tex = [], []
    for dataset in DATASETS:
        groups = analysis["groups"].get(dataset, {}).get("native_types")
        if not groups:
            continue
        for kind, group in groups.items():
            for name in _order(analysis, _sets(analysis)) + [LEXICAL]:
                entry = group["per_verifier"].get(name)
                if not entry or entry["value"] is None:
                    continue
                low, high = entry["ci"]
                rows.append([NAMES[dataset], kind, str(group["n"]), _label(result, name), f"{entry['value']:.2f}",
                             f"[{low:.2f}, {high:.2f}]"])
                tex.append([_tex(cell) for cell in rows[-1]])
    return _write_table(out / "tab4_native_types", header, rows, tex,
                        "Recall by the datasets' own human span labels. A sentence counts under every label "
                        f"it overlaps; groups with fewer than {SMALL_N} sentences are not interpreted.",
                        "tab:native", "llrlrr")


def circularity_table(out: Path, analysis: dict[str, Any]) -> list[Path]:
    header = ["Set", "Lexical novelty", "Rule-typed n", "Rule-typed median recall", "Unresolved n",
              "Unresolved median recall"]
    rows = []
    for dataset in _sets(analysis, DATASETS):
        groups = analysis["groups"][dataset]
        overall = ("all", groups["rule_typed"], groups["rule_unresolved"])
        for label, typed, unresolved in [overall] + [(b["bin"], b["typed"], b["unresolved"])
                                                     for b in groups["novelty_bins"]]:
            fmt = lambda g: "" if g["median"] is None else f"{g['median']:.2f}"  # noqa: E731
            rows.append([NAMES[dataset], label, str(typed["n"]), fmt(typed), str(unresolved["n"]), fmt(unresolved)])
    return _write_table(out / "tab5_typed_vs_unresolved", header, rows, [[_tex(c) for c in r] for r in rows],
                        "Recall on rule-typed and rule-unresolved unsupported sentences, overall and within "
                        "bins of lexical novelty (share of content words absent from the evidence). Median "
                        "over verifiers.", "tab:circularity", "llrrrr")


def size_table(out: Path, analysis: dict[str, Any], result: dict[str, Any]) -> list[Path]:
    header = ["Set", "Comparison", "Models / pair", "AUROC: rho or difference", "95% CI", "p"]
    rows = []
    for dataset in _sets(analysis):
        for entry in analysis["size"]["spearman"].get(dataset, {}).values():
            if entry["metric"] != "auroc":
                continue
            low, high = entry["rho_ci"]
            rows.append([NAMES[dataset], f"Spearman, {entry['group']}", str(entry["models"]),
                         f"{entry['rho']:.2f}", f"[{low:.2f}, {high:.2f}]", f"{entry['p']:.2f}"])
        for family in analysis["size"]["families"].get(dataset, []):
            auc = family["auroc"]
            low, high = auc["difference_ci"]
            rows.append([NAMES[dataset], f"{_label(result, family['larger'])} - {_label(result, family['smaller'])}",
                         family["note"], f"{auc['difference']:+.3f}", f"[{low:.2f}, {high:.2f}]", f"{auc['p']:.3f}"])
    return _write_table(out / "tab6_size", header, rows, [[_tex(c) for c in r] for r in rows],
                        "Model size and AUROC: rank correlation across verifiers (bootstrap over verifiers) "
                        "and paired within-family differences (bootstrap over sentences).", "tab:size",
                        "lllrrr")


def judge_table(out: Path, analysis: dict[str, Any], result: dict[str, Any]) -> list[Path]:
    """Judge design pairs (JUDGE_PAIRS): how scoring and fine-tuning change AUROC and BA."""
    header = ["Set", "Comparison", "What differs", "Distinct scores", "AUROC difference", "95% CI",
              "p (Holm)", "BA difference", "BA 95% CI"]
    rows = []
    order = {(first, second): i for i, (first, second, _) in enumerate(JUDGE_PAIRS)}
    pairs = sorted(analysis.get("judge_pairs", []),  # by comparison, then sets in the paper's order
                   key=lambda p: (order[(p["first"], p["second"])], DATASETS.index(p["set"])))
    for pair in pairs:
        auc, ba = pair["auroc"], pair["balanced_accuracy"]
        distinct = pair["distinct_scores"]
        rows.append([NAMES[pair["set"]], f"{_label(result, pair['second'])} - {_label(result, pair['first'])}",
                     pair["note"], f"{distinct[pair['first']]} -> {distinct[pair['second']]}",
                     f"{auc['difference']:+.3f}", f"[{auc['difference_ci'][0]:.3f}, {auc['difference_ci'][1]:.3f}]",
                     "<0.01" if auc["p_holm"] < 0.01 else f"{auc['p_holm']:.2f}", f"{ba['difference']:+.3f}",
                     f"[{ba['difference_ci'][0]:.3f}, {ba['difference_ci'][1]:.3f}]"])
    if not rows:
        return []
    tex_rows = [[_tex(c).replace("->", r"$\to$") for c in r] for r in rows]
    return _write_table(out / "tableA4_judge_protocol", header, rows, tex_rows,
                        "LLM judge design: paired differences (second minus first verifier) on the same sentences. "
                        "Distinct scores: number of different score values each judge gave on the set. "
                        "Intervals: paired bootstrap over sentences; AUROC p-values Holm-corrected over all rows.",
                        "tab:judge_protocol", "lllrrrrrr")


<<<<<<< Updated upstream
def prevalence_table(out: Path, analysis: dict[str, Any], result: dict[str, Any],
                     stem: str = "tableA5_natural_prevalence", note: str = "") -> list[Path]:
    """AUPRC, precision and recall at each set's natural unsupported rate (deployment.natural_prevalence)."""
    block = analysis.get("deployment", {}).get("prevalence", {})
    sets = [d for d in DATASETS if d in block]
    if not sets:
        return []
    first = block[sets[0]]["verifiers"]
    names = sorted(first, key=lambda n: -first[n]["auprc"])
    header = ["Verifier"]
    for d in sets:
        header += [f"{NAMES[d]} AUPRC", f"{NAMES[d]} AUPRC 95% CI", f"{NAMES[d]} precision", f"{NAMES[d]} recall"]
    rows = [["No skill (AUPRC = unsupported rate)"]
            + [cell for d in sets for cell in (f"{block[d]['prevalence']:.3f}", "", "", "")]]
    for name in names:
        row = [_label(result, name)]
        for d in sets:
            r = block[d]["verifiers"].get(name)
            row += ([f"{r['auprc']:.3f}", f"[{r['auprc_ci'][0]:.3f}, {r['auprc_ci'][1]:.3f}]",
                     f"{r['precision']:.2f}", f"{r['recall']:.2f}"] if r else ["—"] * 4)
        rows.append(row)
    group = (" & " + " & ".join(
        rf"\multicolumn{{4}}{{c}}{{{_tex(NAMES[d])} ({100 * block[d]['prevalence']:.1f}\% unsupported)}}"
        for d in sets) + r" \\ " + " ".join(rf"\cmidrule(lr){{{2 + 4 * i}-{5 + 4 * i}}}" for i in range(len(sets))))
    return _write_table(out / stem, header, rows, [[_tex(c) for c in r] for r in rows],
                        note + "Detection at each set's natural rate of unsupported sentences. The evaluation samples are "
                        "class-balanced; supported sentences are reweighted so that the sample has the full set's "
                        "rate (each class is a uniform random draw). AUPRC is threshold-free; precision and recall "
                        "use the threshold tuned on RAGTruth validation. Intervals: stratified bootstrap over "
                        r"sentences. HaluEval is about 50\% unsupported by construction and is omitted. "
                        r"$^\dagger$ trained on RAGTruth.",
                        "tab:" + stem.split("_", 1)[1], "l" + "rrrr" * len(sets),
                        tex_header=["Verifier"] + ["AUPRC", "95% CI", "Precision", "Recall"] * len(sets),
                        tex_group_header=group)


def _fair(names: Any, result: dict[str, Any]) -> list[str]:
    return [n for n in names if n != LEXICAL and not trained_on_ragtruth(result.get("verifiers", {}).get(n, {}))]


def threshold_table(out: Path, analysis: dict[str, Any], result: dict[str, Any]) -> list[Path]:
    """Balanced accuracy with the RAGTruth-validation threshold vs a threshold tuned in the set itself."""
    block = analysis.get("deployment", {}).get("threshold_transfer", {})
    header = ["Set", "Fair verifiers", "Median AUROC", "Median BA, RAGTruth threshold",
              "Median BA, in-set threshold", "Median gain", "Gain IQR", "Verifiers gaining > 0.02", "Largest gain"]
    rows = []
    for d in [d for d in DATASETS if d in block]:
        fair = _fair(block[d], result)
        gains = np.array([block[d][n]["loss"] for n in fair])
        largest = max(fair, key=lambda n: block[d][n]["loss"])
        q1, q3 = np.percentile(gains, [25, 75])
        rows.append([NAMES[d], str(len(fair)),
                     f"{np.median([analysis['intervals'][d]['rows'][n]['auroc'] for n in fair]):.3f}",
                     f"{np.median([block[d][n]['transferred'] for n in fair]):.3f}",
                     f"{np.median([block[d][n]['in_set'] for n in fair]):.3f}", f"{np.median(gains):+.3f}",
                     f"[{q1:+.3f}, {q3:+.3f}]", f"{int((gains > 0.02).sum())} of {len(fair)}",
                     f"{_label(result, largest)} ({block[d][largest]['loss']:+.3f})"])
    if not rows:
        return []
    return _write_table(out / "tableA6_threshold_transfer", header, rows, [[_tex(c) for c in r] for r in rows],
                        "Does the decision threshold transfer? Balanced accuracy (BA) with the threshold tuned on "
                        "RAGTruth validation, against a threshold tuned inside each set by stratified two-fold "
                        "cross-fitting (25 random splits; a threshold is never scored on the sentences it was tuned "
                        "on). Gain: in-set minus RAGTruth threshold. Medians over verifiers not trained on RAGTruth.",
                        "tab:threshold_transfer", "lrrrrrrrl")


def rank_table(out: Path, analysis: dict[str, Any], result: dict[str, Any]) -> list[Path]:
    """Does the RAGTruth leaderboard predict the leaderboard on other sets? (deployment.rank_transfer)"""
    block = analysis.get("deployment", {}).get("rank_transfer", {})
    header = ["Set", "Fair verifiers", "Kendall tau with RAGTruth", "95% CI", "Noise ceiling",
              "RAGTruth's best: rank here", "Best here: rank on RAGTruth", "Top-5 shared"]
    rows = []
    for d in [d for d in DATASETS if d in block]:
        r = block[d]
        rows.append([NAMES[d], str(r["verifiers"]), f"{r['tau']:.2f}", f"[{r['tau_ci'][0]:.2f}, {r['tau_ci'][1]:.2f}]",
                     f"{r['noise_ceiling']:.2f}", f"{_label(result, r['source_best'])}: {r['source_best_rank_on_target']}",
                     f"{_label(result, r['target_best'])}: {r['target_best_rank_on_source']}",
                     f"{r['top5_overlap']} of {r['top']}"])
    if not rows:
        return []
    return _write_table(out / "tableA7_rank_transfer", header, rows, [[_tex(c) for c in r] for r in rows],
                        r"Leaderboard transfer: Kendall's $\tau$ between the AUROCs of the verifiers not trained on "
                        r"RAGTruth, on RAGTruth test and on each other set, with a bias-corrected bootstrap interval "
                        r"over sentences. Noise ceiling: median $\tau$ between two bootstrap replicates of the same "
                        r"set, the agreement expected if only sampling differed.",
                        "tab:rank_transfer", "lrrrrllr")


=======
>>>>>>> Stashed changes
# ---------------------------------------------------------------- figures

def label_noise_figure(analysis: dict[str, Any], result: dict[str, Any], plt: Any, plots: Any,
                       header: bool = True) -> Any:
    """AUROC on HaluEval with output-level labels vs on its one-sentence (label-exact) items."""
    from matplotlib.lines import Line2D

    before, after = analysis["intervals"]["halu_eval"]["rows"], analysis["intervals"]["halu_eval_single"]["rows"]
    names = sorted((n for n in before if n in after and n != LEXICAL), key=lambda n: after[n]["auroc"])
    fig, ax = plt.subplots(figsize=(6.4, 0.24 * len(names) + 1.4))
    for y, name in enumerate(names):
        a, b = before[name]["auroc"], after[name]["auroc"]
        ax.plot([a, b], [y, y], color=plots.BASELINE, linewidth=1.4, zorder=1)
        ax.plot(a, y, "o", markersize=5, color=plots.DATASET_COLORS["halu_eval"], zorder=2)
        ax.plot(b, y, "o", markersize=5, color=plots.DATASET_COLORS["halu_eval_single"], zorder=3)
    ax.axvline(0.5, color=plots.BASELINE, linewidth=0.8, zorder=0.5)
    ax.set_yticks(range(len(names)), [_label(result, n) for n in names])
    ax.set_ylim(-0.6, len(names) - 0.4)
    ax.set_xlim(0.4, 1.0)
    handles = [Line2D([], [], marker="o", linestyle="", markersize=5, color=plots.DATASET_COLORS[key],
                      label=label) for key, label in (("halu_eval", "All HaluEval items (output-level labels)"),
                                                      ("halu_eval_single", "One-sentence outputs (exact labels)"))]
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    top = ax.get_tightbbox(renderer).transformed(fig.transFigure.inverted()).y1
    fig.legend(handles=handles, loc="lower left", bbox_to_anchor=(ax.get_position().x0, top + 0.005), ncols=2,
               fontsize=8, borderaxespad=0, handletextpad=0.3, columnspacing=1.4, labelcolor=plots.INK_SECONDARY)
    shift = np.median([after[n]["auroc"] - before[n]["auroc"] for n in names])
    if not header:  # print figures: the caption carries the title
        return fig
    plots._header(fig, [ax], "HaluEval AUROC with output-level vs exact sentence labels",
                  f"Each line joins one verifier's two AUROCs · median change {shift:+.3f}"
                  + plots._footnote(result, names), legend=True)
    return fig


def size_figure(analysis: dict[str, Any], result: dict[str, Any], plt: Any, plots: Any) -> Any:
    """AUROC against parameter count, one panel per set; within-family pairs joined."""
    from matplotlib.lines import Line2D

    from .robustness import JUDGE_KINDS

    sets = _sets(analysis)
    info = result.get("verifiers", {})
    fig, axes = plt.subplots(1, len(sets), sharey=True, squeeze=False, figsize=(2.7 * len(sets) + 0.8, 3.0))
    axes = list(axes[0])
    for ax, dataset in zip(axes, sets, strict=True):
        rows = analysis["intervals"][dataset]["rows"]
        color = plots.DATASET_COLORS.get(dataset, plots.INK_MUTED)
        ax.set_xscale("log")
        for small, large, _ in FAMILIES:
            if small in rows and large in rows and info.get(small, {}).get("params_m") and info.get(large, {}).get("params_m"):
                ax.plot([info[small]["params_m"], info[large]["params_m"]], [rows[small]["auroc"], rows[large]["auroc"]],
                        color=plots.BASELINE, linewidth=1.0, zorder=1)
        for name, row in rows.items():
            params = info.get(name, {}).get("params_m")
            if not params:
                continue
            judge = info[name].get("kind") in JUDGE_KINDS
            ax.plot(params, row["auroc"], "s" if judge else "o", markersize=5, zorder=2,
                    markerfacecolor=plots.SURFACE if judge else color, markeredgecolor=color, markeredgewidth=1.3)
        ax.axhline(0.5, color=plots.BASELINE, linewidth=0.8, zorder=0.5)
        ax.set_xticks([100, 300, 1000, 3000, 10000], ["100M", "300M", "1B", "3B", "10B"])
        ax.set_xticks([], minor=True)
        ax.set_xlim(45, 12000)
        ax.set_title(NAMES[dataset], loc="left", fontsize=9, color=plots.INK, fontweight="semibold")
        ax.set_xlabel("Parameters (log scale)", fontsize=8)
        ax.grid(True, axis="both")
    axes[0].set_ylabel("AUROC", fontsize=8)
    handles = [Line2D([], [], marker="o", linestyle="", markersize=5, color=plots.INK_SECONDARY, label="Encoder verifier"),
               Line2D([], [], marker="s", linestyle="", markersize=5, markerfacecolor=plots.SURFACE,
                      markeredgecolor=plots.INK_SECONDARY, label="Prompted judge"),
               Line2D([], [], color=plots.BASELINE, label="Same family, different size")]
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    top = max(ax.get_tightbbox(renderer).transformed(fig.transFigure.inverted()).y1 for ax in axes)
    fig.legend(handles=handles, loc="lower left", bbox_to_anchor=(axes[0].get_position().x0, top + 0.01), ncols=3,
               fontsize=8, borderaxespad=0, handletextpad=0.3, columnspacing=1.4, labelcolor=plots.INK_SECONDARY)
    plots._header(fig, axes, "Verifier size and AUROC", "Screening sample, every verifier with a known size",
                  legend=True)
    return fig


# ---------------------------------------------------------------- numbers for the text

def key_numbers(screen: dict[str, Any], confirm: dict[str, Any] | None) -> dict[str, Any]:
    main = confirm or screen
    out: dict[str, Any] = {"main_run": main["run"], "screening_run": screen["run"], "sets": {}}
    for dataset in _sets(main):
        block = main["intervals"][dataset]
        rows = {n: r for n, r in block["rows"].items() if n != LEXICAL}
        widths = [r["auroc_ci"][1] - r["auroc_ci"][0] for r in rows.values()]
        out["sets"][dataset] = {
            "unsupported": block["unsupported"], "supported": block["supported"],
            "best_auroc": block["best"]["auroc"], "best_auroc_fair": block["best"]["auroc_fair"],
            "best_fair_auroc": rows[block["best"]["auroc_fair"]]["auroc"],
            "best_fair_auroc_ci": rows[block["best"]["auroc_fair"]]["auroc_ci"],
            "tied_with_best_fair": sorted(n for n, r in rows.items() if r.get("tied_with_best_auroc_fair")),
            "median_auroc": float(np.median([r["auroc"] for r in rows.values()])),
            "median_ci_half_width": float(np.median(widths) / 2),
            "lexical_auroc": block["rows"][LEXICAL]["auroc"],
        }
    if "halu_eval" in screen["intervals"] and "halu_eval_single" in screen["intervals"]:
        before = screen["intervals"]["halu_eval"]["rows"]
        after = screen["intervals"]["halu_eval_single"]["rows"]
        shifts = [after[n]["auroc"] - before[n]["auroc"] for n in before if n in after and n != LEXICAL]
        out["halu_eval_label_noise"] = {"median_auroc_change": float(np.median(shifts)),
                                        "verifiers_improved": int(sum(s > 0 for s in shifts)),
                                        "verifiers": len(shifts),
                                        "recall_by_output": {k: v["median"] for k, v in
                                                             screen["groups"]["halu_eval"]["halu_eval_outputs"].items()}}
    out["typed_vs_unresolved"] = {
        d: {"typed": main["groups"][d]["rule_typed"]["median"], "typed_n": main["groups"][d]["rule_typed"]["n"],
            "unresolved": main["groups"][d]["rule_unresolved"]["median"],
            "unresolved_n": main["groups"][d]["rule_unresolved"]["n"],
            "lexical_typed": main["groups"][d]["rule_typed"]["per_verifier"][LEXICAL]["value"],
            "lexical_unresolved": main["groups"][d]["rule_unresolved"]["per_verifier"][LEXICAL]["value"]}
        for d in _sets(main, DATASETS)}
    out["size"] = screen["size"]
    out["judge_pairs"] = screen.get("judge_pairs", [])
<<<<<<< Updated upstream
    out["deployment"] = {"screening": screen.get("deployment"),
                         "confirmatory": confirm.get("deployment") if confirm else None}
=======
>>>>>>> Stashed changes
    out["audit"] = main["audit"]
    return out


def build(screening: Path, confirm: Path | None, out: Path, draws: int = 2000) -> list[Path]:
    """Paper-layout assets: Tables 1-4 and Figures 4-5 as in the manuscript (recomputed), new
    Figure 6 (HaluEval label noise), Table 5 / Figure 7 for the confirmatory run, appendix items,
    and section_numbers.json with every number Sections 5.1-5.4 quote."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from . import paper_layout as layout
    from . import plots

    figures, tables = out / "figures", out / "tables"
    figures.mkdir(parents=True, exist_ok=True)
    tables.mkdir(parents=True, exist_ok=True)
    screen_result = json.loads((screening / "metrics.json").read_text(encoding="utf-8"))
    screen = analyse(screening, draws)
    confirm_result = json.loads((confirm / "metrics.json").read_text(encoding="utf-8")) if confirm else None
    confirmed = analyse(confirm, draws) if confirm else None
    paths: list[Path] = []
    # Print size: full-width figures are 7 in wide with 7.5-8 pt text, so nothing shrinks on the page.
    style = {**plots._style(), "font.size": 7.5, "axes.titlesize": 8, "pdf.fonttype": 42, "svg.fonttype": "none"}
    with plt.rc_context(style):
        sets = layout.sets_in(screen)
        paths += save_figure(interval_figure(screen, screen_result, "auroc", plt, plots, sets, width=7.0,
                                             row_height=0.165, header=False, titles=layout.SHORT), figures / "figure4_auroc", FORMATS, plt)
        paths += save_figure(interval_figure(screen, screen_result, "balanced_accuracy", plt, plots, sets, width=7.0,
                                             row_height=0.165, header=False, titles=layout.SHORT), figures / "figure4b_balanced_accuracy",
                             FORMATS, plt)
        paths += save_figure(layout.figure5(screen, plt, plots), figures / "figure5_error_types", FORMATS, plt)
        if {"halu_eval", "halu_eval_single"} <= set(screen["intervals"]):
            paths += save_figure(label_noise_figure(screen, screen_result, plt, plots, header=False),
                                 figures / "figure6_halueval_label_noise", FORMATS, plt)
        if confirmed:
            paths += save_figure(interval_figure(confirmed, confirm_result, "auroc", plt, plots,
                                                 layout.sets_in(confirmed), width=7.0, row_height=0.2, header=False, titles=layout.SHORT),
                                 figures / "figure7_confirmatory_auroc", FORMATS, plt)
        main, main_result = (confirmed, confirm_result) if confirmed else (screen, screen_result)
        if any("native_types" in g for g in main["groups"].values()):
            paths += save_figure(native_types_figure(main, main_result, plt, plots),
                                 figures / "figureA1_native_labels", FORMATS, plt)
        paths += save_figure(size_figure(screen, screen_result, plt, plots), figures / "figureA2_size", FORMATS, plt)
    from .ensemble import evaluate as evaluate_ensembles

    ensembles = evaluate_ensembles(screening, draws)
    (out / "ensembles.json").write_text(json.dumps(ensembles, indent=2, ensure_ascii=False), encoding="utf-8")
    paths.append(out / "ensembles.json")
    with plt.rc_context(style):
        paths += save_figure(layout.figure8_ensembles(ensembles, plt, plots), figures / "figure8_ensembles", FORMATS, plt)
    paths += word_copies(figures, plots.SURFACE)
    paths += layout.table6_ensembles(tables, ensembles)
    paths += layout.table7_improvement(tables, layout.section_numbers(screen, screen_result), ensembles)
    paths += layout.table1(tables, screen_result, confirm_result)
    paths += layout.table2(tables, screen_result)
    paths += layout.table3(tables, screen, screen_result)
    paths += layout.table4(tables, screen, screen_result)
    if confirmed:
        caption = (r"Confirmatory evaluation on large nested samples: AUROC with 95\% bootstrap interval and "
                   r"balanced accuracy (BA). Bold: best verifier not trained on RAGTruth; underlined: not "
                   r"significantly below it (paired bootstrap, Holm-corrected). $^\dagger$ trained on RAGTruth.")
        paths += results_table(tables, "table5_confirmatory", confirmed, confirm_result, _sets(confirmed),
                               caption, "tab:confirmatory")
    paths += native_table(tables, main, main_result)
    paths += circularity_table(tables, main)
    paths += size_table(tables, screen, screen_result)
    paths += judge_table(tables, screen, screen_result)
<<<<<<< Updated upstream
    # AUPRC at a low natural rate hinges on the few highest-scoring supported sentences, which a small
    # sample often misses (it reads high for the best verifiers); quote the larger confirmatory sample.
    if confirmed:
        paths += prevalence_table(tables, confirmed, confirm_result, note="Confirmatory run. ")
        paths += prevalence_table(
            tables, screen, screen_result, stem="tableA5b_natural_prevalence_screening",
            note=r"Screening run (400 + 400 sentences per set), every verifier. At RAGTruth's 7.7\% rate "
                 r"AUPRC from this smaller sample reads higher than Table A5 for the best verifiers; use it to "
                 r"compare verifiers, and Table A5 for values. ")
    else:
        paths += prevalence_table(tables, screen, screen_result)
    paths += threshold_table(tables, screen, screen_result)
    paths += rank_table(tables, screen, screen_result)
=======
>>>>>>> Stashed changes
    for name in ("tab4_native_types", "tab5_typed_vs_unresolved", "tab6_size"):  # appendix names
        for suffix in (".csv", ".tex"):
            source = tables / f"{name}{suffix}"
            target = tables / f"tableA{ {'tab4_native_types': 1, 'tab5_typed_vs_unresolved': 2, 'tab6_size': 3}[name] }_{name.split('_', 1)[1]}{suffix}"
            if source.exists():
                source.replace(target)
                paths = [target if p == source else p for p in paths]
    numbers = {"screening": layout.section_numbers(screen, screen_result),
               "confirmatory": layout.section_numbers(confirmed, confirm_result) if confirmed else None,
               "key_numbers": key_numbers(screen, confirmed)}
    path = out / "section_numbers.json"
    path.write_text(json.dumps(numbers, indent=2, ensure_ascii=False), encoding="utf-8")
    paths.append(path)
    return paths
