"""Journal-style tables, figures and one readable page for the two tests of the frozen systems.

Every number comes from a saved report: results_old/not_in_paper/best_system.json (the exam) and
results_old/not_in_paper/aggrefact/aggrefact_test.json (the new test, once it exists). Nothing is recomputed.
The layout and its rules were written on 2026-12-01, before the new test had any result:

- bold marks the highest value in a column, whichever row it is, including the length baseline;
- every planned comparison is shown, with the same wording for gains and losses;
- the summary sentences are written from the saved values by fixed rules.
"""
import base64
import csv
import html
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

SYSTEMS = ("system", "fair_system", "paper_method")
SHORT = {"system": "Best system", "fair_system": "Fair system", "paper_method": "Paper's stacking method"}
SET_NAMES = {"ragtruth_test": "RAGTruth", "halu_eval_single": "HaluEval (exact labels)", "faithbench": "FaithBench"}
ROLES = {"validation_choice": "verifier chosen on validation",
         "strongest_single": "strongest single verifier on the design data",
         "paper_method": "stacking of the 9 fair verifiers", "fair_vs_validation_choice": "secondary test"}
MINUS = "−"


# ---------------------------------------------------------------- values and names

@dataclass
class Cell:
    text: str
    ci: str = ""
    bold: bool = False


@dataclass
class Table:
    stem: str
    title: str
    note: str
    header: list[str]
    rows: list[list[Cell]]
    align: str
    groups: list[tuple[str, int]] = field(default_factory=list)  # (heading, columns it covers)
    rules: set[int] = field(default_factory=set)  # a line below these rows


def number(value: float, signed: bool = False) -> str:
    text = f"{value:+.3f}" if signed else f"{value:.3f}"
    return text.replace("-", MINUS)


def p_text(p: float) -> str:
    return "<0.001" if p < 0.001 else f"{p:.3f}"


def estimate_cell(entry: dict[str, Any] | None, signed: bool = False, bold: bool = False) -> Cell:
    if entry is None:
        return Cell("–")
    ci = entry.get("ci")
    low_high = f"[{number(ci[0], signed)}, {number(ci[1], signed)}]" if ci else ""
    return Cell(number(entry["value"], signed), low_high, bold)


def verdict(entry: dict[str, Any]) -> str:
    """The same rule as the reports: Holm-corrected p below 0.05, then the sign."""
    if entry["p_holm"] >= 0.05:
        return "No significant difference"
    return "Significantly better" if entry["value"] > 0 else "Significantly worse"


def marked(protocol: dict[str, Any]) -> set[str]:
    """Verifiers trained on RAGTruth (the fair system leaves them out), and the system that uses them."""
    return (set(protocol["system"]["verifiers"]) - set(protocol["fair_system"]["verifiers"])) | {"system"}


def name(labels: dict[str, str], key: str, dagger: set[str]) -> str:
    return (SHORT.get(key) or labels[key].replace(" (no model)", "")) + ("†" if key in dagger else "")


def row_order(labels: dict[str, str], auroc: dict[str, float]) -> list[str]:
    """Combined systems first, then single verifiers from high to low, then the length baseline."""
    singles = [key for key in labels if key not in SYSTEMS and key != "length"]
    return [*SYSTEMS, *sorted(singles, key=lambda key: -auroc[key]), "length"]


def exam_order(exam: dict[str, Any]) -> list[str]:
    sets = exam["sets"].values()
    return row_order(exam["labels"], {key: sum(block["rows"][key]["auroc"]["value"] for block in sets)
                                      for key in exam["labels"]})


def new_order(new: dict[str, Any]) -> list[str]:
    return row_order(new["labels"], {key: entry["auroc"]["value"] for key, entry in new["average"].items()})


def source_order(new: dict[str, Any]) -> list[tuple[str, dict[str, Any]]]:
    """Sources with results: those in the average first, the others last."""
    counted = new["averaged_sources"]
    return sorted(((s, b) for s, b in new["sources"].items() if b["rows"]), key=lambda pair: pair[0] not in counted)


def top(rows: dict[str, Any], metric: str) -> float:
    return max(entry[metric]["value"] for entry in rows.values() if metric in entry)


# ---------------------------------------------------------------- tables

def metric_table(stem: str, title: str, note: str, order: list[str], labels: dict[str, str], dagger: set[str],
                 columns: list[tuple[str, dict[str, Any], str]]) -> Table:
    """One row per system or verifier; each column is (heading, rows, metric)."""
    best = [top(rows, metric) for _, rows, metric in columns]
    body = []
    for key in order:
        cells = [Cell(name(labels, key, dagger))]
        for (_, rows, metric), high in zip(columns, best, strict=True):
            entry = rows[key].get(metric)
            cells.append(estimate_cell(entry, bold=entry is not None and entry["value"] == high))
        body.append(cells)
    return Table(stem, title, note, ["System or verifier", *[heading for heading, _, _ in columns]], body,
                 "l" + "r" * len(columns), rules={len(SYSTEMS) - 1, len(order) - 2})


def comparison_rows(result: dict[str, Any]) -> list[tuple[str, str, dict[str, Any]]]:
    """(family, key, entry) for each planned comparison, primary ones first."""
    return [(family, key, entry) for family in ("primary", "secondary") for key, entry in result[family].items()]


def versus(entry: dict[str, Any], labels: dict[str, str], dagger: set[str]) -> str:
    return f"{name(labels, entry['first'], dagger)} {MINUS} {name(labels, entry['second'], dagger)}"


def exam_tables(exam: dict[str, Any], dagger: set[str]) -> list[Table]:
    labels, sets, order = exam["labels"], exam["sets"], exam_order(exam)
    sizes = "; ".join(f"{SET_NAMES[s]}: {b['unsupported']:,} unsupported and {b['supported']:,} supported sentences "
                      f"from {b['passages']:,} passages" for s, b in sets.items())
    common = ("Bold: highest value in the column, including the length baseline. † Trained on RAGTruth, or includes "
              "verifiers that were.")
    tables = [
        metric_table("table8_exam_auroc", "Exam of the frozen systems: AUROC with 95% confidence intervals.",
                     f"{sizes}. Intervals resample passages ({exam['draws']:,} draws). Single verifiers are ordered "
                     f"by their mean AUROC over the three sets. {common}",
                     order, labels, dagger, [(SET_NAMES[s], b["rows"], "auroc") for s, b in sets.items()]),
        metric_table("table9_exam_balanced_accuracy",
                     "Exam of the frozen systems: balanced accuracy with 95% confidence intervals.",
                     "Decision thresholds come from the RAGTruth sentences used for fitting, never from exam labels. "
                     "The length "
                     f"baseline has no threshold. Same sentences and order as the AUROC table. {common}",
                     order, labels, dagger, [(SET_NAMES[s], b["rows"], "balanced_accuracy") for s, b in sets.items()]),
    ]
    rows, rules = [], set()
    for family, key, by_set in comparison_rows(exam):
        pairs = [versus(entry, labels, dagger) for entry in by_set.values()]
        for index, (dataset, entry) in enumerate(by_set.items()):
            named = index == 0 or pairs[index] != pairs[index - 1]
            rows.append([Cell(pairs[index] if named else ""), Cell(ROLES[key] if index == 0 else ""),
                         Cell(SET_NAMES[dataset]),
                         estimate_cell(entry, signed=True), Cell(p_text(entry["p_holm"])), Cell(verdict(entry))])
        rules.add(len(rows) - 1)
    tables.append(Table(
        "table10_exam_comparisons", "Exam: planned comparisons (difference in AUROC).",
        f"{exam['primary_tests']} primary and {exam['secondary_tests']} secondary tests, Holm-corrected within each "
        "family. A positive difference favours the first system. All planned comparisons are shown.",
        ["Comparison", "Comparator", "Test set", "Difference [95% CI]", "Holm p", "Result"], rows, "lllrrl",
        rules=rules - {len(rows) - 1}))
    return tables


def new_tables(new: dict[str, Any], dagger: set[str]) -> list[Table]:
    labels, order, counted = new["labels"], new_order(new), new["averaged_sources"]
    claims = sum(new["sources"][s]["unsupported"] + new["sources"][s]["supported"] for s in counted)
    common = ("Bold: highest value in the column, including the length baseline. † Trained on RAGTruth (not part of "
              "this test), or includes verifiers that were.")
    tables = [metric_table(
        "table11_newtest_average", "New test on LLM-AggreFact: mean over sources with 95% confidence intervals.",
        f"{claims:,} claims from {len(counted)} sources. The main measure is the AUROC in each source, averaged over "
        f"the sources. Intervals resample documents within each source ({new['draws']:,} draws). Decision thresholds "
        f"come from RAGTruth. {common}", order, labels, dagger,
        [("AUROC", new["average"], "auroc"), ("Balanced accuracy", new["average"], "balanced_accuracy")])]
    rows = [[Cell(versus(entry, labels, dagger)), Cell(ROLES[key]), estimate_cell(entry, signed=True),
             Cell(p_text(entry["p_holm"])), Cell(verdict(entry))]
            for _, key, entry in comparison_rows(new)]
    tables.append(Table(
        "table12_newtest_comparisons", "New test: planned comparisons (difference in mean AUROC).",
        f"{len(new['primary'])} primary and {len(new['secondary'])} secondary test(s), Holm-corrected within each "
        "family. A positive difference favours the first system. All planned comparisons are shown.",
        ["Comparison", "Comparator", "Difference [95% CI]", "Holm p", "Result"], rows, "llrrl",
        rules={len(new["primary"]) - 1}))

    sources = source_order(new)
    body = []
    for key in order:
        cells = [Cell(name(labels, key, dagger))]
        for _, block in sources:
            value = block["rows"][key]["auroc"]["value"]
            cells.append(Cell(number(value), bold=value == top(block["rows"], "auroc")))
        body.append(cells)
    tables.append(Table(
        "table13_newtest_by_source", "New test: AUROC in each source.",
        "Descriptive only: single sources are not tested. Bold: highest value in the column. "
        + "; ".join(f"{s}: {b['unsupported']} unsupported and {b['supported']} supported claims, {b['documents']} "
                    "documents" for s, b in sources)
        + ". ‡ Too few claims in one class, so not in the average; its values are very uncertain.",
        ["System or verifier", *[s + ("" if s in counted else "‡") for s, _ in sources]], body,
        "l" + "r" * len(sources), rules={len(SYSTEMS) - 1, len(order) - 2}))

    rows = []
    for source, count in sorted(new["counts"].items()):
        if count["excluded_source"]:
            row = [f"{source} (excluded by name)", f"{count['claims']:,}", "–", "–", f"{count['overlapping']:,}*",
                   "–", "–"]
        else:
            block = new["sources"].get(source)
            row = [source, f"{count['claims']:,}", *[f"{count[k]:,}" for k in (
                "repeated_or_conflicting", "too_long", "overlapping")],
                f"{count.get('available_unsupported', 0):,} / {count.get('available_supported', 0):,}",
                f"{block['unsupported']:,} / {block['supported']:,}" if block else "–"]
        rows.append([Cell(text) for text in row])
    tables.append(Table(
        "table14_newtest_selection", "New test: how the claims were chosen.",
        "The rules were fixed before the data could be read and applied in the order of the columns. The last two "
        "columns give unsupported / supported claims. * Not removed here: a check that the overlap rule finds "
        "RAGTruth.",
        ["Source", "Claims", "Repeated or conflicting", "Too long", "Overlaps earlier data", "Left", "Sampled"],
        rows, "lrrrrrr"))
    return tables


def tex(text: str) -> str:
    from .paper import _tex as escape

    return (escape(text).replace(MINUS, "$-$").replace("‡", r"$^\ddagger$").replace("–", "--")
            .replace("<", "$<$"))


def latex(table: Table) -> str:
    def cell(value: Cell) -> str:
        text = rf"\textbf{{{tex(value.text)}}}" if value.bold else tex(value.text)
        return text + (rf" {{\scriptsize {tex(value.ci)}}}" if value.ci else "")

    label = table.stem.split("_", 1)[1].replace("_", "-")
    size = r"\scriptsize" if len(table.header) > 7 else r"\footnotesize"
    lines = [r"\begin{table*}[t]", r"\centering", size, r"\setlength{\tabcolsep}{4pt}",
             rf"\caption{{{tex(table.title)} {tex(table.note)}}}", rf"\label{{tab:{label}}}",
             rf"\begin{{tabular}}{{{table.align}}}", r"\toprule"]
    if table.groups:
        from .paper_layout import group_lines

        lines += group_lines([(tex(heading), span) for heading, span in table.groups])
    lines += [" & ".join(tex(heading) for heading in table.header) + r" \\", r"\midrule"]
    for index, row in enumerate(table.rows):
        lines.append(" & ".join(cell(value) for value in row) + r" \\")
        if index in table.rules:
            lines.append(r"\midrule")
    return "\n".join([*lines, r"\bottomrule", r"\end{tabular}", r"\end{table*}", ""])


def write_table(table: Table, folder: Path) -> list[Path]:
    paths = [folder / f"{table.stem}.csv", folder / f"{table.stem}.tex"]
    with paths[0].open("w", encoding="utf-8-sig", newline="") as file:  # the mark lets Excel read UTF-8
        writer = csv.writer(file)
        writer.writerow(table.header)
        writer.writerows([f"{c.text} {c.ci}".strip().replace(MINUS, "-") for c in row] for row in table.rows)
    paths[1].write_text(latex(table), encoding="utf-8")
    return paths


# ---------------------------------------------------------------- figures

# Text sizes in points. Both figures are drawn at their printed width (7.1 inches, 18 cm), so
# these are also the printed sizes.
LETTER, TITLE, HEADING, LABEL, TEXT, HINT, NAME = 13, 10.5, 9.5, 9, 8.5, 7.5, 7
DOT, LINE = 6.4, 2.2
SMALL_DOT, EDGE = 5.2, 1.4  # for differences: larger dots would hide more of their short error ranges


def _positions(order: list[str]) -> dict[str, float]:
    """Row positions, with a gap before the single verifiers and before the baseline."""
    at, out = 0.0, {}
    for index, key in enumerate(order):
        if index == len(SYSTEMS) or key == "length":
            at += 0.55
        out[key] = at
        at += 1
    return out


def _forest(ax: Any, order: list[str], rows: dict[str, Any], color: str, plots: Any) -> None:
    """AUROC with its interval in every row; values are printed above the best system and the top row."""
    from matplotlib.patheffects import withStroke

    y, high = _positions(order), top(rows, "auroc")
    for key in order[::2]:  # faint bands lead the eye from a name to its dots
        ax.axhspan(y[key] - 0.5, y[key] + 0.5, color=plots.EMPTY_CELL, alpha=0.6, linewidth=0, zorder=0)
    for key in order:
        entry = rows[key]["auroc"]
        paint = plots.INK_MUTED if key == "length" else color
        marker, size = ("D", DOT) if key in SYSTEMS else ("X", DOT + 1) if key == "length" else ("o", DOT)
        ax.plot(entry["ci"], [y[key]] * 2, color=paint, linewidth=LINE, solid_capstyle="round", zorder=2)
        ax.plot(entry["value"], y[key], marker, markersize=size, color=paint, markeredgewidth=0, zorder=3)
        if key == "system" or entry["value"] == high:
            ax.annotate(number(entry["value"]), (entry["value"], y[key]), xytext=(0, 8.6),
                        textcoords="offset points", ha="center", va="center", fontsize=TEXT, color=plots.INK,
                        fontweight="semibold" if entry["value"] == high else "normal",
                        path_effects=[withStroke(linewidth=2.2, foreground=plots.SURFACE)])
    ax.set_ylim(max(y.values()) + 0.7, -0.7)


def _auroc_limits(blocks: list[dict[str, Any]]) -> tuple[float, float]:
    lows = [entry["auroc"]["ci"][0] for rows in blocks for entry in rows.values()]
    highs = [entry["auroc"]["ci"][1] for rows in blocks for entry in rows.values()]
    return min(0.48, int(min(lows) * 20) / 20), min(1.02, max(highs) + 0.06)  # 0.5 is always in view


def _auroc_ticks(ax: Any, limits: tuple[float, float], plots: Any) -> None:
    ticks = [t / 10 for t in range(11) if limits[0] <= t / 10 <= min(limits[1], 1.0)]
    ax.set_xlim(*limits)
    ax.set_xticks(ticks, [f"{t:.1f}" for t in ticks], fontsize=TEXT)
    ax.axvline(0.5, color=plots.BASELINE, linewidth=1.0, zorder=1)


def _difference(ax: Any, y: float, entry: dict[str, Any], color: str, plots: Any, label: str = "") -> None:
    filled = entry["p_holm"] < 0.05
    ax.plot(entry["ci"], [y, y], color=color, linewidth=LINE, solid_capstyle="round", zorder=3)
    ax.plot(entry["value"], y, "o", markersize=SMALL_DOT, markeredgewidth=EDGE, markeredgecolor=color, zorder=4,
            markerfacecolor=color if filled else plots.SURFACE)
    patch = {"facecolor": plots.SURFACE, "edgecolor": "none", "pad": 0.6}  # no line runs through the text
    ax.annotate(number(entry["value"], signed=True), (entry["value"], y), xytext=(0, 9.2),
                textcoords="offset points", ha="center", va="center", fontsize=TEXT, color=plots.INK, bbox=patch,
                zorder=2.5)
    if label:
        ax.text(0.995, y + 0.35, label, transform=ax.get_yaxis_transform(), ha="right", va="center", fontsize=NAME,
                color=plots.INK_MUTED, bbox=patch, zorder=2)


def _limits_for(entries: list[dict[str, Any]], extra: list[float] | None = None) -> tuple[float, float]:
    """The same scale in every panel, with room for the value labels."""
    values = [v for entry in entries for v in entry["ci"]] + (extra or []) + [0.0]
    span = max(values) - min(values)
    return min(values) - 0.21 * span, max(values) + 0.37 * span


def _difference_ticks(ax: Any, limits: tuple[float, float], plots: Any, marks: int = 5) -> None:
    from matplotlib.ticker import FuncFormatter, MaxNLocator

    ax.axvline(0, color=plots.INK_MUTED, linewidth=1.1, zorder=1.5)
    ax.set_xlim(*limits)
    ax.xaxis.set_major_locator(MaxNLocator(marks, steps=[1, 2, 5, 10]))
    ax.xaxis.set_major_formatter(
        FuncFormatter(lambda v, _: "0" if abs(v) < 1e-9 else f"{v:+.2f}".replace("-", MINUS)))
    ax.tick_params(axis="x", labelsize=TEXT)
    ax.set_xlabel("← worse      better →", fontsize=HINT, color=plots.INK_MUTED, labelpad=3)
    ax.xaxis.label.set_x(-limits[0] / (limits[1] - limits[0]))  # centred on zero


def _panel(fig: Any, ax: Any, letter: str, title: str, left: float, plots: Any, lift: float) -> None:
    """A bold panel letter and title at the left edge of the figure, `lift` points above the axes."""
    from matplotlib.transforms import ScaledTranslation, blended_transform_factory

    place = blended_transform_factory(fig.transFigure, ax.transAxes) + ScaledTranslation(
        0, lift / 72, fig.dpi_scale_trans)
    ax.text(left, 1.0, letter, transform=place, fontsize=LETTER, fontweight="bold", color=plots.INK, va="bottom",
            clip_on=False)
    ax.text(left + 0.033, 1.0, title, transform=place, fontsize=TITLE, fontweight="semibold", color=plots.INK,
            va="bottom", clip_on=False)


def _kind_handles(plots: Any, length_label: str) -> list[Any]:
    from matplotlib.lines import Line2D

    ink = plots.INK_SECONDARY
    return [Line2D([], [], linestyle="", color=ink, marker=marker, markersize=DOT, markeredgewidth=0, label=text)
            for marker, text in (("D", "Combined system"), ("o", "Single verifier"), ("X", length_label))]


def _test_handles(plots: Any) -> list[Any]:
    from matplotlib.lines import Line2D

    ink = plots.INK_SECONDARY
    return [Line2D([], [], linestyle="", marker="o", markersize=SMALL_DOT, markeredgewidth=EDGE, markeredgecolor=ink,
                   markerfacecolor=fill, label=text)
            for fill, text in ((ink, "Significant (Holm-corrected p < 0.05)"), (plots.SURFACE, "Not significant"))]


def _legend(ax: Any, handles: list[Any], lift: float, plots: Any) -> None:
    """A one-row legend, right-aligned to the axes, `lift` points above them."""
    from matplotlib.transforms import ScaledTranslation

    fig = ax.figure
    place = ax.transAxes + ScaledTranslation(0, lift / 72, fig.dpi_scale_trans)
    ax.legend(handles=handles, loc="lower right", bbox_to_anchor=(1.0, 1.0), bbox_transform=place,
              ncols=len(handles), fontsize=TEXT, handletextpad=0.2, columnspacing=1.1, borderaxespad=0, borderpad=0,
              labelcolor=plots.INK_SECONDARY)


def exam_figure(exam: dict[str, Any], dagger: set[str], plt: Any, plots: Any) -> Any:
    """(a) AUROC of every system and verifier on each set; (b) every planned comparison."""
    labels, order, sets = exam["labels"], exam_order(exam), list(exam["sets"])
    y, planned = _positions(order), comparison_rows(exam)
    fig = plt.figure(figsize=(7.1, 8.9))
    grid = fig.add_gridspec(2, len(sets), height_ratios=[17, 7], left=0.285, right=0.985, top=0.91, bottom=0.065,
                            hspace=0.28, wspace=0.1)
    upper = [fig.add_subplot(grid[0, k]) for k in range(len(sets))]
    lower = [fig.add_subplot(grid[1, k]) for k in range(len(sets))]
    limits = _auroc_limits([exam["sets"][s]["rows"] for s in sets])
    gaps = _limits_for([by_set[s] for _, _, by_set in planned for s in sets])
    for column, dataset in enumerate(sets):
        color, ax, ax2 = plots.DATASET_COLORS[dataset], upper[column], lower[column]
        _forest(ax, order, exam["sets"][dataset]["rows"], color, plots)
        _auroc_ticks(ax, limits, plots)
        for row, (_, key, by_set) in enumerate(planned):
            entry = by_set[dataset]
            other = name(labels, entry["second"], dagger) if key == "strongest_single" else ""
            _difference(ax2, row, entry, color, plots, other)
        _difference_ticks(ax2, gaps, plots)
        ax2.set_ylim(len(planned) - 0.45, -0.6)
        for axis in (ax, ax2):
            axis.set_title(SET_NAMES[dataset], loc="left", fontsize=HEADING, color=plots.INK, fontweight="semibold",
                           pad=5)
            if column:
                axis.set_yticks([])
    upper[0].set_yticks([y[key] for key in order], [name(labels, key, dagger) for key in order], fontsize=LABEL)
    lower[0].set_yticks(range(len(planned)), [_planned_label(key, by_set[sets[0]], labels, dagger)
                                              for _, key, by_set in planned], fontsize=LABEL)
    _panel(fig, upper[0], "a", "AUROC (95% CI)", 0.005, plots, 25)
    _panel(fig, lower[0], "b", "Planned differences in AUROC (95% CI)", 0.005, plots, 25)
    _legend(upper[-1], _kind_handles(plots, labels["length"].replace(" (no model)", "")), 28, plots)
    _legend(lower[-1], _test_handles(plots), 28, plots)
    return fig


def _planned_label(key: str, entry: dict[str, Any], labels: dict[str, str], dagger: set[str]) -> str:
    if key == "strongest_single":  # a different verifier on each set, named in the panels
        return f"{name(labels, entry['first'], dagger)} {MINUS} strongest\nsingle verifier (design data)"
    return _new_label(key, entry, labels, dagger)


def _cell_color(value: float, ramp: tuple[str, ...]) -> str:
    """0.5 (chance) and below is the lightest step, 1.0 the darkest."""
    share = min(max((value - 0.5) / 0.5, 0.0), 0.999)
    return ramp[int(share * len(ramp))]


def _ink_on(fill: str, dark: str) -> str:
    channels = [int(fill[i:i + 2], 16) / 255 for i in (1, 3, 5)]
    linear = [c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4 for c in channels]
    luminance = 0.2126 * linear[0] + 0.7152 * linear[1] + 0.0722 * linear[2]
    return "#ffffff" if 1.05 / (luminance + 0.05) > (luminance + 0.05) / 0.05 else dark


def new_figure(new: dict[str, Any], dagger: set[str], plt: Any, plots: Any) -> Any:
    """(a) mean AUROC; (b) AUROC in every source; (c) planned comparisons with each source's difference."""
    from matplotlib.patches import Rectangle

    labels, order, counted = new["labels"], new_order(new), new["averaged_sources"]
    y, color = _positions(order), plots.DATASET_COLORS["llm_aggrefact"]
    sources = source_order(new)
    planned = comparison_rows(new)
    fig = plt.figure(figsize=(7.1, 9.4))
    grid = fig.add_gridspec(2, 2, height_ratios=[17, 6.8], width_ratios=[1, 2.05], left=0.285, right=0.985, top=0.85,
                            bottom=0.06, hspace=0.44, wspace=0.05)
    ax, heat, lower = fig.add_subplot(grid[0, 0]), fig.add_subplot(grid[0, 1]), fig.add_subplot(grid[1, :])
    _forest(ax, order, new["average"], color, plots)
    _auroc_ticks(ax, _auroc_limits([new["average"]]), plots)
    ax.set_yticks([y[key] for key in order], [name(labels, key, dagger) for key in order], fontsize=LABEL)

    for column, (source, block) in enumerate(sources):
        used = source in counted
        for key in order:
            value = block["rows"][key]["auroc"]["value"]
            fill = _cell_color(value, plots.SEQUENTIAL) if used else plots.EMPTY_CELL
            heat.add_patch(Rectangle((column + 0.03, y[key] - 0.46), 0.94, 0.92, facecolor=fill, linewidth=0))
            heat.text(column + 0.5, y[key], f"{value:.2f}".removeprefix("0"), ha="center", va="center", fontsize=8,
                      color=_ink_on(fill, plots.INK) if used else plots.INK_MUTED,
                      fontweight="bold" if value == top(block["rows"], "auroc") else "normal")
    heat.set_xlim(0, len(sources))
    heat.set_ylim(*ax.get_ylim())
    heat.grid(False)
    heat.set_yticks([])
    heat.spines[:].set_visible(False)
    heat.xaxis.tick_top()
    heat.set_xticks([k + 0.5 for k in range(len(sources))],
                    [s + ("" if s in counted else "‡") for s, _ in sources],
                    rotation=45, ha="left", rotation_mode="anchor", fontsize=TEXT)
    key_ax = heat.inset_axes([0.62, -0.075, 0.38, 0.022])
    key_ax.imshow([list(range(len(plots.SEQUENTIAL)))], aspect="auto", extent=(0.5, 1.0, 0, 1),
                  cmap=plt.matplotlib.colors.ListedColormap(plots.SEQUENTIAL))
    key_ax.set_yticks([])
    key_ax.grid(False)
    key_ax.spines[:].set_visible(False)
    key_ax.set_xticks([0.5, 0.75, 1.0], ["≤0.5 AUROC", "0.75", "1.0"], fontsize=HINT)

    by_source = [v["value"] for _, _, entry in planned for v in entry["by_source"].values()]
    for row, (_, _, entry) in enumerate(planned):
        dots = [entry["by_source"][s]["value"] for s in counted]
        lower.plot(dots, [row + 0.3] * len(dots), "o", markersize=4, color=plots.INK_MUTED, alpha=0.55,
                   markeredgewidth=0, zorder=2)
        _difference(lower, row - 0.05, entry, color, plots)
    _difference_ticks(lower, _limits_for([entry for _, _, entry in planned], by_source), plots, 9)
    lower.set_yticks(range(len(planned)), [_new_label(key, entry, labels, dagger) for _, key, entry in planned],
                     fontsize=LABEL)
    lower.set_ylim(len(planned) - 0.4, -0.6)

    _panel(fig, ax, "a", "Mean AUROC (95% CI)", 0.005, plots, 68)
    ax.annotate("AUROC in each source", (0, 1), xycoords=heat.transAxes, xytext=(17, 68),
                textcoords="offset points", fontsize=TITLE, fontweight="semibold", color=plots.INK, va="bottom",
                annotation_clip=False)
    ax.annotate("b", (0, 1), xycoords=heat.transAxes, xytext=(0, 68), textcoords="offset points", fontsize=LETTER,
                fontweight="bold", color=plots.INK, va="bottom", annotation_clip=False)
    _panel(fig, lower, "c", "Planned differences in mean AUROC (95% CI)", 0.005, plots, 26)
    _legend(heat, _kind_handles(plots, labels["length"].replace(" (no model)", "")), 90, plots)
    from matplotlib.lines import Line2D

    _legend(lower, [*_test_handles(plots), Line2D([], [], linestyle="", marker="o", markersize=4, alpha=0.55,
                                                  color=plots.INK_MUTED, markeredgewidth=0, label="One source")],
            9, plots)
    return fig


def _new_label(key: str, entry: dict[str, Any], labels: dict[str, str], dagger: set[str]) -> str:
    prefix = "Secondary: " if key == "fair_vs_validation_choice" else ""
    return f"{prefix}{name(labels, entry['first'], dagger)} {MINUS}\n{name(labels, entry['second'], dagger)}"


# ---------------------------------------------------------------- text

def _joined(items: list[str]) -> str:
    return items[0] if len(items) == 1 else ", ".join(items[:-1]) + " and " + items[-1]


def _spoken(labels: dict[str, str], key: str) -> str:
    if key == "length":
        return labels[key].split(" only")[0].lower() + " alone"
    return f"the {SHORT[key][0].lower()}{SHORT[key][1:]}" if key in SHORT else labels[key]


def _highest(labels: dict[str, str], rows: dict[str, Any]) -> str:
    """Who has the highest AUROC, and the best system's own value if it is not first."""
    system, high = rows["system"]["auroc"]["value"], top(rows, "auroc")
    first = [_spoken(labels, key) for key in labels if rows[key]["auroc"]["value"] == high]
    text = f"{_joined(first)} had the highest {{what}} ({number(high)})"
    return text + ("." if system == high else f"; the best system reached {number(system)}.")


def _outcomes(entries: list[tuple[str, dict[str, Any]]], labels: dict[str, str]) -> list[str]:
    """How many primary comparisons favoured the system, and each one that did not. `where` may be empty."""
    found: dict[str, list[str]] = {}
    for where, entry in entries:
        found.setdefault(verdict(entry), []).append(_spoken(labels, entry["second"]) + where)
    better, worse, same = (found.get(text, []) for text in (
        "Significantly better", "Significantly worse", "No significant difference"))
    out = [f"Of the {len(entries)} primary comparisons, the best system was significantly better in {len(better)} "
           f"and significantly worse in {len(worse)}; {len(same)} showed no significant difference."]
    if worse:
        out.append(f"Significantly worse than: {'; '.join(worse)}.")
    if same:
        out.append(f"No significant difference from: {'; '.join(same)}.")
    return out


def exam_summary(exam: dict[str, Any]) -> list[str]:
    labels = exam["labels"]
    out = [f"{SET_NAMES[dataset]}{' (in-domain)' if dataset == 'ragtruth_test' else ''}: "
           + _highest(labels, block["rows"]).format(what="AUROC") for dataset, block in exam["sets"].items()]
    primary = [(f" on {SET_NAMES[dataset]}", entry)
               for by_set in exam["primary"].values() for dataset, entry in by_set.items()]
    return [*out, *_outcomes(primary, labels)]


def exam_notes(exam: dict[str, Any]) -> list[str]:
    sets = exam["sets"]
    shared = _joined([f"{b['unsupported'] + b['supported'] - b['new_passage_sentences']:,} of "
                      f"{b['unsupported'] + b['supported']:,} on {SET_NAMES[s]}" for s, b in sets.items()])
    halu = sets["halu_eval_single"]["rows"]["length"]["auroc"]["value"]
    return [
        "RAGTruth is an in-domain test: all three combined systems were fitted on RAGTruth sentences, and the best "
        "system includes two verifiers trained on RAGTruth (†).",
        f"HaluEval has a length shortcut: sentence length alone reaches an AUROC of {number(halu)} on the "
        "exact-label set, so results there partly reflect length.",
        "The best system was chosen from more than 200 combinations, compared on labelled validation and screening "
        "sentences. The screening labels came from all three datasets; no exam label was used.",
        "No exam sentence is an exact copy of a design sentence, but four FaithBench sentences differ from one only "
        "in capital letters or spacing (without them, the best system's AUROC there is 0.724 instead of 0.725). "
        f"Many exam sentences also come from passages used in the design: {shared}. A check on new passages only is "
        "therefore not possible for FaithBench.",
        "The single verifiers' results on these sentences were known before the exam. No combined system had been "
        "tested on them. They are now used up for tuning.",
    ]


def new_summary(new: dict[str, Any]) -> list[str]:
    labels, average, counted = new["labels"], new["average"], new["averaged_sources"]
    text = _highest(labels, average).format(what=f"mean AUROC over {len(counted)} sources")
    led = [s for s in counted
           if new["sources"][s]["rows"]["system"]["auroc"]["value"] == top(new["sources"][s]["rows"], "auroc")]
    return [
        text[0].upper() + text[1:],
        f"The best system had the highest AUROC in {len(led)} of the {len(counted)} sources (descriptive only).",
        *_outcomes([("", entry) for entry in new["primary"].values()], labels),
    ]


# Found before any new-test score existed; the locked rules were not changed.
NEW_NOTES = (
    "The rules, the systems and the planned tests were fixed before the data could be read. Nothing was fitted, "
    "tuned or chosen on LLM-AggreFact, whose licence allows evaluation only.",
    "Some inputs are cut despite the 2,500-word limit. Checked before scoring, on the 3,479 sampled claims: "
    "LettuceDetect-large 3, LettuceDetect v2 4, MiniCheck-Flan-T5 1, DeBERTa-v3-large zeroshot v2 4, and "
    "AlignScore-large 421 because of its usual way of splitting text. Cutting the Flan-T5 input can remove part of "
    "the claim. FactCG, MiniCheck-DeBERTa, HHEM, DeBERTa-base long NLI and ModernBERT read every input in full. For "
    "Bespoke-MiniCheck, the four documents checked (the longest by two other tokenizers) used at most 4,746 of its "
    "8,192 tokens.",
    "All scores were computed on the CPU. Before scoring, an integrated Intel GPU was tried on 24 earlier sentences "
    "under rules fixed in advance (scores within 0.02 of the CPU, and at least 10% faster). Bespoke-MiniCheck was "
    "49% slower and one score differed by 0.031; PyTorch could not run matrix multiplication, so the other "
    "verifiers were not tested on it.",
    "Bespoke-MiniCheck scored 2,639 of the new claims with Ollama 0.40.18 and the other 840 with 0.40.19, because "
    "Ollama updated itself during a PC restart. Under a rule fixed before continuing, 24 claims already scored were "
    "scored again with 0.40.19: the largest difference was 0.0068 (median 0.0004; limit 0.02). The scores used to "
    "fit the systems are older and may come from another version.",
    "Scoring stopped three times (two PC restarts and one stop without an error) and resumed each time from the "
    "saved scores, after checking that the locked files were unchanged.",
    "MiniCheck, Bespoke-MiniCheck and FactCG were published with LLM-AggreFact results, so the benchmark may have "
    "influenced their development. It is new only for the combined systems of this project.",
    "The claims are a sample, balanced where a source had enough of each class, without RAGTruth or long documents. "
    "The results cannot be compared with the public leaderboard. These claims are now used up for tuning.",
)

CSS = """
:root { color-scheme: light; }
body { margin: 0; background: #fff; color: #111; font: 17px/1.5 Cambria, "Times New Roman", serif; }
main { max-width: 940px; margin: 0 auto; padding: 32px 16px 64px; }
h1 { font-size: 1.7rem; line-height: 1.25; margin: 0 0 .4rem; }
h2 { font-size: 1.3rem; margin: 2.6rem 0 .6rem; padding-bottom: .25rem; border-bottom: 1px solid #111; }
.lead, .pending { color: #444; } .pending { border-left: 3px solid #999; padding-left: 12px; }
ul, ol { padding-left: 1.3rem; } li { margin: .3rem 0; }
figure { margin: 1.8rem 0; } figure img { width: 100%; height: auto; display: block; }
figcaption, .caption, .note { font-size: .86rem; line-height: 1.45; }
.caption { margin: 2rem 0 .4rem; } .note { color: #444; margin: .4rem 0 0; }
.scroll { overflow-x: auto; }
table { border-collapse: collapse; width: 100%; font-size: .84rem; line-height: 1.35;
        font-variant-numeric: lining-nums tabular-nums; border-top: 2px solid #111; border-bottom: 2px solid #111; }
th { border-bottom: 1px solid #111; font-weight: 600; vertical-align: bottom; }
th, td { padding: 4px 8px; text-align: left; } th.r, td.r { text-align: right; } th, td.r { white-space: nowrap; }
tr.rule td { border-bottom: 1px solid #bbb; } .ci { color: #555; font-size: .92em; }
@media print { main { max-width: none; padding: 0; } figure, tr { break-inside: avoid; } }
"""


def _html_table(table: Table, label: str) -> str:
    sides = ["r" if letter == "r" else "" for letter in table.align]

    def cell(value: Cell, side: str) -> str:
        text = f"<b>{html.escape(value.text)}</b>" if value.bold else html.escape(value.text)
        interval = f' <span class="ci">{html.escape(value.ci)}</span>' if value.ci else ""
        return f'<td class="{side}">{text}{interval}</td>'

    head = "".join(f'<th scope="col" class="{side}">{html.escape(text)}</th>'
                   for text, side in zip(table.header, sides, strict=True))
    body = "".join(f'<tr class="{"rule" if index in table.rules else ""}">'
                   + "".join(cell(value, side) for value, side in zip(row, sides, strict=True)) + "</tr>\n"
                   for index, row in enumerate(table.rows))
    return (f'<p class="caption"><b>{label}.</b> {html.escape(table.title)}</p>\n<div class="scroll"><table>'
            f"<thead><tr>{head}</tr></thead>\n<tbody>\n{body}</tbody></table></div>\n"
            f'<p class="note">{html.escape(table.note)}</p>\n')


def _html_figure(png: Path, label: str, caption: str) -> str:
    data = base64.b64encode(png.read_bytes()).decode()
    return (f'<figure><img alt="{html.escape(caption)}" src="data:image/png;base64,{data}">'
            f"<figcaption><b>{label}.</b> {html.escape(caption)}</figcaption></figure>\n")


def _label(table: Table) -> str:
    return "Table " + table.stem.split("_", 1)[0].removeprefix("table")


def _list(items: list[str] | tuple[str, ...]) -> str:
    return "<ul>" + "".join(f"<li>{html.escape(item)}</li>" for item in items) + "</ul>\n"


EXAM_CAPTION = (
    "Exam of the frozen systems. (a) AUROC with 95% confidence intervals for the combined systems, the single "
    "verifiers (ordered by mean AUROC over the three sets) and a baseline that only uses sentence length. Numbers "
    "are printed for the best system and for the highest row of each panel, in bold; the grey line marks chance "
    "(0.5). (b) Every planned difference in AUROC: right of zero, the system named first is better. "
    "The strongest single "
    "verifier was chosen on design data, separately for each set (named in grey). An error range shorter than the "
    "dot is hidden behind it; Table 10 gives every range. † Trained on RAGTruth, or includes verifiers that "
    "were.")
NEW_CAPTION = (
    "New test on LLM-AggreFact. (a) Mean AUROC over the sources with 95% confidence intervals; numbers are printed "
    "for the best system and for the highest row, in bold; the grey line marks chance (0.5). (b) AUROC in each "
    "source (Table 13 gives the number of claims); bold marks the highest value in each column. Grey columns (‡) "
    "have too few claims in one class and are not in the average. (c) Every planned difference in mean AUROC, with "
    "the difference in each source below it (descriptive, not tested): right of zero, the system named first is "
    "better. "
    "† Trained on RAGTruth, which is not part of this test, or includes verifiers that were.")


def build(exam_path: Path, new_path: Path, protocol_path: Path, out: Path) -> list[Path]:
    """Write the tables (CSV, LaTeX), the figures (PDF, PNG, Word PNG) and results.html."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from . import plots
    from .paper import FORMATS, word_copies
    from .robustness import save_figure

    exam = json.loads(exam_path.read_text(encoding="utf-8"))["exam"]
    new = json.loads(new_path.read_text(encoding="utf-8")) if new_path.exists() else None
    dagger = marked(yaml.safe_load(protocol_path.read_text(encoding="utf-8")))
    figures, tables_dir = out / "figures", out / "tables"
    for folder in (figures, tables_dir):
        folder.mkdir(parents=True, exist_ok=True)

    parts = [("Exam: RAGTruth, HaluEval and FaithBench", exam_tables(exam, dagger), "figure9_exam", "Figure 9",
              EXAM_CAPTION, exam_summary(exam), exam_notes(exam), lambda: exam_figure(exam, dagger, plt, plots))]
    if new:
        parts.append(("New test: LLM-AggreFact", new_tables(new, dagger), "figure10_newtest", "Figure 10",
                      NEW_CAPTION, new_summary(new), list(NEW_NOTES),
                      lambda: new_figure(new, dagger, plt, plots)))
    paths: list[Path] = []
    page = []
    with plt.rc_context(plots._style()):
        for title, tables, stem, label, caption, summary, notes, draw in parts:
            paths += save_figure(draw(), figures / stem, FORMATS, plt)
            for table in tables:
                paths += write_table(table, tables_dir)
            page.append(f"<h2>{html.escape(title)}</h2>\n<h3>Main findings</h3>\n{_list(summary)}"
                        + _html_figure(figures / f"{stem}.png", label, caption)
                        + "".join(_html_table(table, _label(table)) for table in tables)
                        + f"<h3>Notes and limits</h3>\n{_list(notes)}")
    paths += word_copies(figures, plots.SURFACE)
    if not new:
        page.append('<h2>New test: LLM-AggreFact</h2>\n<p class="pending">This test has no results yet. Its tables '
                    "and figure are added here once its report has been written.</p>\n")
    document = (
        '<!doctype html>\n<html lang="en">\n<head>\n<meta charset="utf-8">\n'
        '<meta name="viewport" content="width=device-width, initial-scale=1">\n'
        f"<title>Frozen verifier systems: results</title>\n<style>{CSS}</style>\n</head>\n<body>\n<main>\n"
        "<h1>Detecting unsupported claims: results of the frozen verifier systems</h1>\n"
        '<p class="lead">AUROC is the chance that an unsupported claim gets a higher score than a supported one: '
        "0.5 is chance and 1.0 is perfect. Brackets give 95% confidence intervals. Every number comes from the "
        f"saved reports; written by scripts/11_journal.py.</p>\n{''.join(page)}</main>\n</body>\n</html>\n")
    page_path = out / "results.html"
    page_path.write_text(document, encoding="utf-8")
    return [page_path, *paths]
