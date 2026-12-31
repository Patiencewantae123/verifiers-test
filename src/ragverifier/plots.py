"""Stage 1 charts, written as PNG files next to metrics.json.

Colour follows the dataset in every chart; values are printed on the bars and the
same numbers are in stage1_table.md, so no reading depends on colour alone.
"""
from pathlib import Path
from typing import Any

from .schema import REPORT_TYPES, display_label, trained_on_ragtruth

SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK_SECONDARY = "#52514e"
INK_MUTED = "#6b6964"  # axis numbers stay readable when printed small
GRID = "#e1e0d9"
BASELINE = "#c3c2b7"
# Reference categorical slots 1, 2, 3, 5 and 7, validated for colour-vision deficiency on the
# pairs that sit next to each other in DATASET_ORDER (every chart labels sets in text too).
DATASET_COLORS = {
    "ragtruth_test": "#2a78d6",
    "halu_eval": "#eb6834",
    "halu_eval_single": "#1baf7a",
    "faithbench": "#e87ba4",
    "llm_aggrefact": "#6250d6",
}
VALIDATION_COLOR = INK_MUTED  # the tuning split is context, not an evaluation set
DATASET_LABELS = {
    "ragtruth_test": "RAGTruth test",
    "halu_eval": "HaluEval",
    "halu_eval_single": "HaluEval one-sentence outputs",
    "faithbench": "FaithBench",
    "llm_aggrefact": "LLM-AggreFact",
    "ragtruth_validation": "RAGTruth validation",
}
DATASET_ORDER = ("ragtruth_test", "halu_eval", "halu_eval_single", "faithbench", "llm_aggrefact",
                 "ragtruth_validation")
VERIFIER_LABELS = {"alignscore": "AlignScore", "minicheck": "MiniCheck", "llm_judge": "LLM judge"}
# Reference sequential ramp (blue, steps 100-700): light = low recall, dark = high.
SEQUENTIAL = (
    "#cde2fb", "#b7d3f6", "#9ec5f4", "#86b6ef", "#6da7ec", "#5598e7", "#3987e5",
    "#2a78d6", "#256abf", "#1c5cab", "#184f95", "#104281", "#0d366b",
)
EMPTY_CELL = "#f0efec"


def _verifier_label(result: dict[str, Any], name: str) -> str:
    info = result.get("verifiers", {}).get(name, {})
    label = display_label(info, VERIFIER_LABELS.get(name, name)) if info else VERIFIER_LABELS.get(name, name)
    return f"{label} \u2020" if trained_on_ragtruth(info) else label


def _verifier_order(result: dict[str, Any]) -> list[str]:
    """Verifiers with metrics, best mean balanced accuracy first."""
    def mean_accuracy(name: str) -> float:
        values = [entry["balanced_accuracy"] for entry in result["metrics"][name].values()]
        return sum(values) / len(values)

    return sorted(result["metrics"], key=mean_accuracy, reverse=True)


def _footnote(result: dict[str, Any], verifiers: list[str]) -> str:
    return (" \u00b7 \u2020 trained on RAGTruth data"
            if any(trained_on_ragtruth(result.get("verifiers", {}).get(name, {})) for name in verifiers) else "")


def _font_family() -> str:
    from matplotlib import font_manager

    available = {font.name for font in font_manager.fontManager.ttflist}
    for name in ("Segoe UI", "Helvetica Neue", "Arial", "DejaVu Sans"):
        if name in available:
            return name
    return "sans-serif"


def _style() -> dict[str, Any]:
    return {
        "font.family": _font_family(),
        "font.size": 9,
        "figure.facecolor": SURFACE,
        "axes.facecolor": SURFACE,
        "savefig.facecolor": SURFACE,
        "axes.edgecolor": BASELINE,
        "axes.linewidth": 0.8,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.spines.left": False,
        "axes.labelcolor": INK_SECONDARY,
        "text.color": INK,
        "xtick.color": INK_MUTED,
        "ytick.color": INK_SECONDARY,
        "xtick.major.size": 0,
        "ytick.major.size": 0,
        "axes.grid": True,
        "axes.grid.axis": "x",
        "grid.color": GRID,
        "grid.linewidth": 0.6,
        "axes.axisbelow": True,
        "legend.frameon": False,
    }


def _header(fig: Any, axes: Any, title: str, subtitle: str, legend: bool = False) -> None:
    """Title and subtitle aligned with the left edge of the tick labels, at fixed point offsets."""
    from matplotlib.transforms import offset_copy

    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    left = min(
        ax.get_tightbbox(renderer).transformed(fig.transFigure.inverted()).x0 for ax in axes
    )
    top = max(ax.get_tightbbox(renderer).transformed(fig.transFigure.inverted()).y1 for ax in axes)
    base = 24 if legend else 6  # points; leaves room for a legend row above the plot
    for text, offset, style in (
        (subtitle, base + 8, {"fontsize": 9, "color": INK_SECONDARY}),
        (title, base + 24, {"fontsize": 11.5, "color": INK, "fontweight": "semibold"}),
    ):
        fig.text(left, top, text, va="bottom",
                 transform=offset_copy(fig.transFigure, fig=fig, y=offset, units="points"), **style)


def _bar_label(ax: Any, x: float, y: float, text: str, span: float) -> None:
    ax.text(x + span * 0.012, y, text, va="center", ha="left", fontsize=8, color=INK_SECONDARY,
            bbox={"facecolor": SURFACE, "edgecolor": "none", "pad": 1.0})


def _sets_chart(result: dict[str, Any], path: Path, plt: Any) -> None:
    names = [name for name in DATASET_ORDER if name in result["datasets"]]
    fig, ax = plt.subplots(figsize=(8, 0.55 * len(names) + 1.6))
    fig.subplots_adjust(left=0.2, right=0.97, top=0.72, bottom=0.18)
    for row, name in enumerate(names):
        info = result["datasets"][name]
        if info["status"] != "OK":
            ax.text(0.8, row, "not loaded (gated dataset; see README)", va="center",
                    fontsize=8, color=INK_MUTED, style="italic")
            continue
        total = info.get("full_sentences", info["sentences"])
        unsupported = info.get("full_unsupported", info["unsupported"])
        share = 100 * unsupported / total if total else 0.0
        color = DATASET_COLORS.get(name, VALIDATION_COLOR)
        ax.barh(row, share, height=0.5, color=color, edgecolor=SURFACE, linewidth=1.5)
        sampled = f"   \u00b7 {info['sentences']:,} evaluated" if info["sentences"] != total else ""
        _bar_label(ax, share, row, f"{share:.1f}%   {unsupported:,} of {total:,} sentences{sampled}", 100)
    ax.set_yticks(range(len(names)), [DATASET_LABELS.get(name, name) for name in names])
    ax.set_ylim(len(names) - 0.4, -0.6)
    ax.set_xlim(0, 100)
    ax.set_xticks(range(0, 101, 25), [f"{tick}%" for tick in range(0, 101, 25)])
    _header(fig, [ax], "Share of sentences labelled unsupported",
            "Gold labels per evaluation set · grey = validation split, used only to tune thresholds")
    fig.savefig(path, dpi=200, bbox_inches="tight", pad_inches=0.25)
    plt.close(fig)


def _grouped_rows(
    ax: Any,
    categories: list[str],
    series: list[tuple[str, list[float | None]]],
    span: float,
    fmt: str,
) -> None:
    """Horizontal grouped bars: one row per category, one bar per series."""
    height = 0.8 / max(len(series), 1)
    for index, (name, values) in enumerate(series):
        offset = -0.4 + height * (index + 0.5)
        for row, value in enumerate(values):
            y = row + offset
            if value is None:
                _bar_label(ax, 0, y, "n/a", span)
                continue
            ax.barh(y, value, height=height, color=DATASET_COLORS.get(name, VALIDATION_COLOR),
                    edgecolor=SURFACE, linewidth=1.5)
            _bar_label(ax, value, y, fmt.format(value), span)
    ax.set_yticks(range(len(categories)), categories)
    ax.set_ylim(len(categories) - 0.5, -0.5)


def _legend(
    fig: Any,
    axes: Any,
    names: list[str],
    counts: dict[str, int] | None = None,
    labels: dict[str, str] | None = None,
) -> None:
    from matplotlib.patches import Patch

    labels = {**DATASET_LABELS, **(labels or {})}
    handles = [
        Patch(color=DATASET_COLORS.get(name, VALIDATION_COLOR),
              label=labels.get(name, name) + (f"  (n={counts[name]:,})" if counts else ""))
        for name in names
    ]
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    top = max(ax.get_tightbbox(renderer).transformed(fig.transFigure.inverted()).y1 for ax in axes)
    left = min(ax.get_position().x0 for ax in axes)
    fig.legend(handles=handles, loc="lower left", bbox_to_anchor=(left, top + 0.005),
               ncols=len(handles), fontsize=8.5, handlelength=1.0, handleheight=1.0,
               borderaxespad=0, columnspacing=1.6, labelcolor=INK_SECONDARY)


def _error_type_chart(result: dict[str, Any], path: Path, plt: Any) -> None:
    counts = result["error_type_counts"]
    names = [name for name in DATASET_ORDER if name in counts]
    totals = {name: sum(counts[name].values()) for name in names}
    series = [
        (name, [100 * counts[name].get(kind, 0) / max(totals[name], 1) for kind in REPORT_TYPES])
        for name in names
    ]
    fig, ax = plt.subplots(figsize=(8, 0.5 * len(REPORT_TYPES) * max(len(names), 1) * 0.6 + 2.2))
    fig.subplots_adjust(left=0.2, right=0.97, top=0.76, bottom=0.12)
    _grouped_rows(ax, list(REPORT_TYPES), series, 100, "{:.1f}%")
    ax.set_xlim(0, 100)
    ax.set_xticks(range(0, 101, 25), [f"{tick}%" for tick in range(0, 101, 25)])
    _legend(fig, [ax], names, totals)
    tagger = result.get("tagger", {}).get("status", "")
    subtitle = (
        "Share of each set's unsupported sentences · rule-based tagger only, so "
        "UNRESOLVED still needs the LLM tagger"
        if tagger == "rules only"
        else "Share of each set's unsupported sentences · rules first, then the LLM tagger"
    )
    _header(fig, [ax], "Error types among unsupported sentences", subtitle, legend=True)
    fig.savefig(path, dpi=200, bbox_inches="tight", pad_inches=0.25)
    plt.close(fig)


def _recall_chart(result: dict[str, Any], path: Path, plt: Any) -> None:
    """Heatmap per dataset: verifier rows x error-type columns, recall printed in each cell."""
    from matplotlib.colors import LinearSegmentedColormap
    from matplotlib.patches import Rectangle

    verifiers = _verifier_order(result)
    names = [name for name in DATASET_ORDER if any(name in result["metrics"][v] for v in verifiers)]
    counts = {  # identical for every verifier: they score the same examples
        name: next(result["metrics"][v][name]["error_type_counts"] for v in verifiers
                   if name in result["metrics"][v])
        for name in names
    }
    kinds = [kind for kind in REPORT_TYPES if any(counts[name].get(kind) for name in names)]
    ramp = LinearSegmentedColormap.from_list("recall", SEQUENTIAL)
    fig, axes = plt.subplots(
        1, len(names), figsize=(0.95 * len(kinds) * len(names) + 2.6, 0.34 * len(verifiers) + 2.3),
        sharey=True, squeeze=False,
    )
    axes = list(axes[0])
    fig.subplots_adjust(left=0.2, right=0.98, top=0.8, bottom=0.08, wspace=0.08)
    for ax, name in zip(axes, names, strict=True):
        ax.grid(False)
        for spine in ax.spines.values():
            spine.set_visible(False)
        for row, verifier in enumerate(verifiers):
            entry = result["metrics"][verifier].get(name)
            for col, kind in enumerate(kinds):
                value = entry["error_type_recall"][kind] if entry else None
                fill = EMPTY_CELL if value is None else ramp(value)
                ax.add_patch(Rectangle((col - 0.5, row - 0.5), 1, 1, facecolor=fill,
                                       edgecolor=SURFACE, linewidth=2))
                label = "n/a" if value is None else f"{value:.2f}"
                ink = SURFACE if value is not None and value >= 0.55 else (
                    INK_MUTED if value is None else INK)
                ax.text(col, row, label, ha="center", va="center", fontsize=7.5, color=ink)
        ax.set_xlim(-0.5, len(kinds) - 0.5)
        ax.set_ylim(len(verifiers) - 0.5, -0.5)
        ax.xaxis.tick_top()
        ax.set_xticks(range(len(kinds)),
                      [f"{kind.replace('_', ' ').title()}\nn={counts[name].get(kind, 0):,}" for kind in kinds],
                      fontsize=7.5, color=INK_SECONDARY)
        ax.set_title(DATASET_LABELS.get(name, name), loc="left", fontsize=9.5, color=INK,
                     fontweight="semibold", pad=26)
    axes[0].set_yticks(range(len(verifiers)), [_verifier_label(result, v) for v in verifiers])
    _header(fig, axes, "Verifier recall by error type",
            "Share of each type's unsupported sentences flagged \u00b7 darker = higher \u00b7 "
            "threshold tuned on RAGTruth validation" + _footnote(result, verifiers))
    fig.savefig(path, dpi=200, bbox_inches="tight", pad_inches=0.25)
    plt.close(fig)


def _accuracy_chart(result: dict[str, Any], path: Path, plt: Any) -> None:
    """Grouped bars: one group per verifier (best mean first), one bar per evaluation set.

    The chart is tall (verifiers x sets bars), so the text is sized for reading the image at
    screen width: darker and larger labels, thicker bars, a faint band behind each verifier's
    group, and the scale repeated at the top."""
    from matplotlib.patches import Patch

    verifiers = _verifier_order(result)
    names = [name for name in DATASET_ORDER if any(name in result["metrics"][v] for v in verifiers)]
    fig, ax = plt.subplots(figsize=(9, 0.23 * len(verifiers) * max(len(names), 1) + 2.4))
    fig.subplots_adjust(left=0.3, right=0.97, top=0.93, bottom=0.04)
    height = 0.84 / max(len(names), 1)
    for row in range(len(verifiers)):
        if row % 2 == 0:
            ax.axhspan(row - 0.5, row + 0.5, color=EMPTY_CELL, zorder=0, linewidth=0)
    for index, name in enumerate(names):
        offset = -0.42 + height * (index + 0.5)
        for row, verifier in enumerate(verifiers):
            value = result["metrics"][verifier].get(name, {}).get("balanced_accuracy")
            y = row + offset
            if value is None:
                ax.text(0.01, y, "n/a", va="center", fontsize=9.5, color=INK_MUTED)
                continue
            ax.barh(y, value, height=height, color=DATASET_COLORS.get(name, VALIDATION_COLOR),
                    edgecolor=SURFACE, linewidth=1.0, zorder=2)
            band = EMPTY_CELL if row % 2 == 0 else SURFACE  # label patch hides the chance line
            ax.text(value + 0.01, y, f"{value:.3f}", va="center", ha="left", fontsize=10.5, color=INK,
                    zorder=3, bbox={"facecolor": band, "edgecolor": "none", "pad": 0.6})
    ax.set_yticks(range(len(verifiers)), [_verifier_label(result, v) for v in verifiers], fontsize=12.5,
                  color=INK)
    ax.set_ylim(len(verifiers) - 0.5, -0.5)
    ax.axvline(0.5, color=INK_MUTED, linewidth=1.0, linestyle=(0, (3, 2)), zorder=2.5)
    ax.set_xlim(0, 1.08)
    ticks = [0, 0.25, 0.5, 0.75, 1]
    ax.set_xticks(ticks, ["0", "0.25", "0.50 chance", "0.75", "1"], fontsize=10.5)
    ax.tick_params(axis="x", top=True, labeltop=True, colors=INK_SECONDARY)
    ax.grid(True, axis="x", zorder=1)
    handles = [Patch(color=DATASET_COLORS.get(name, VALIDATION_COLOR), label=DATASET_LABELS.get(name, name))
               for name in names]
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    top = ax.get_tightbbox(renderer).transformed(fig.transFigure.inverted()).y1
    fig.legend(handles=handles, loc="lower left", bbox_to_anchor=(0.02, top + 0.002), ncols=2,
               fontsize=11.5, handlelength=1.2, handleheight=1.2, borderaxespad=0, columnspacing=2.0,
               labelcolor=INK)
    sample = result.get("sample", "")
    fig.canvas.draw()
    legend_top = fig.legends[0].get_window_extent(renderer).transformed(fig.transFigure.inverted()).y1
    from matplotlib.transforms import offset_copy

    for text, offset, style in (
        ("Unsupported-sentence detection, best mean first · threshold tuned on RAGTruth validation"
         + (f" · {sample}" if sample and sample != "all sentences" else "") + _footnote(result, verifiers),
         8, {"fontsize": 11, "color": INK_SECONDARY}),
        ("Balanced accuracy per verifier", 26, {"fontsize": 16, "color": INK, "fontweight": "semibold"}),
    ):
        fig.text(0.02, legend_top, text, va="bottom",
                 transform=offset_copy(fig.transFigure, fig=fig, y=offset, units="points"), **style)
    fig.savefig(path, dpi=200, bbox_inches="tight", pad_inches=0.3)
    plt.close(fig)


def _nice_limit(largest: float) -> float:
    """Axis end (percent) with room for the bar labels, rounded up to a multiple of 10."""
    return min(100.0, max(10.0, 10 * -(-largest * 1.6 // 10)))


def _percent_ticks(ax: Any, limit: float) -> None:
    step = 25 if limit > 50 else 10 if limit > 20 else 5
    ticks = [tick for tick in range(0, int(limit) + 1, step)]
    ax.set_xticks(ticks, [f"{tick}%" for tick in ticks])


def _share_rows(ax: Any, rows: list[tuple[str, str, int, int]], limit: float) -> None:
    """rows: (label, dataset key for colour, sentences, unsupported)."""
    for index, (_, key, sentences, unsupported) in enumerate(rows):
        share = 100 * unsupported / sentences if sentences else 0.0
        ax.barh(index, share, height=0.55, color=DATASET_COLORS.get(key, VALIDATION_COLOR),
                edgecolor=SURFACE, linewidth=1.5)
        _bar_label(ax, share, index, f"{share:.1f}%   {unsupported:,} of {sentences:,} sentences", limit)
    ax.set_yticks(range(len(rows)), [label for label, *_ in rows])
    ax.set_ylim(len(rows) - 0.4, -0.6)
    ax.set_xlim(0, limit)
    _percent_ticks(ax, limit)


def _tasks_chart(summary: dict[str, Any], path: Path, plt: Any) -> None:
    rows = [
        (f"RAGTruth · {task}", "ragtruth_test", c["sentences"], c["unsupported"])
        for task, c in summary["ragtruth"]["by_task"].items()
    ] + [
        (f"HaluEval · {task}", "halu_eval", c["sentences"], c["unsupported"])
        for task, c in summary["halu_eval"]["by_task"].items()
    ]
    fig, ax = plt.subplots(figsize=(8, 0.45 * len(rows) + 1.8))
    fig.subplots_adjust(left=0.24, right=0.97, top=0.74, bottom=0.14)
    _share_rows(ax, rows, 100)
    _legend(fig, [ax], ["ragtruth_test", "halu_eval"],
            labels={"ragtruth_test": "RAGTruth (train + test)", "halu_eval": "HaluEval"})
    _header(fig, [ax], "Unsupported sentences by task",
            "RAGTruth labels come from annotated spans; HaluEval pairs a correct and a "
            "hallucinated answer per item", legend=True)
    fig.savefig(path, dpi=200, bbox_inches="tight", pad_inches=0.25)
    plt.close(fig)


def _models_chart(summary: dict[str, Any], path: Path, plt: Any) -> None:
    by_model = summary["ragtruth"]["by_model"]
    rows = sorted(
        ((model, "ragtruth_test", c["sentences"], c["unsupported"]) for model, c in by_model.items()),
        key=lambda row: row[3] / max(row[2], 1),
        reverse=True,
    )
    limit = _nice_limit(max(row[3] / max(row[2], 1) for row in rows) * 100)
    fig, ax = plt.subplots(figsize=(8, 0.45 * len(rows) + 1.6))
    fig.subplots_adjust(left=0.24, right=0.97, top=0.76, bottom=0.14)
    _share_rows(ax, rows, limit)
    _header(fig, [ax], "RAGTruth: unsupported sentences by generator model",
            "Share of each model's answer sentences overlapping an annotated hallucination "
            "(train + test)")
    fig.savefig(path, dpi=200, bbox_inches="tight", pad_inches=0.25)
    plt.close(fig)


def _span_types_chart(summary: dict[str, Any], path: Path, plt: Any) -> None:
    spans = sorted(summary["ragtruth"]["span_types"].items(), key=lambda item: item[1], reverse=True)
    total = sum(count for _, count in spans) or 1
    largest = max(count for _, count in spans)
    limit = largest * 1.45
    fig, ax = plt.subplots(figsize=(8, 0.45 * len(spans) + 1.6))
    fig.subplots_adjust(left=0.24, right=0.97, top=0.76, bottom=0.14)
    for index, (_, count) in enumerate(spans):
        ax.barh(index, count, height=0.55, color=DATASET_COLORS["ragtruth_test"],
                edgecolor=SURFACE, linewidth=1.5)
        _bar_label(ax, count, index, f"{count:,}   {count / total:.1%}", limit)
    ax.set_yticks(range(len(spans)), [name for name, _ in spans])
    ax.set_ylim(len(spans) - 0.4, -0.6)
    ax.set_xlim(0, limit)
    ax.xaxis.set_major_formatter(lambda value, _: f"{value:,.0f}")
    ignored = summary["ragtruth"].get("implicit_true_spans", 0)
    _header(fig, [ax], "RAGTruth: annotated hallucination spans by type",
            f"Human span labels (train + test) · {ignored:,} spans marked implicit_true "
            "are excluded, as in Stage 1")
    fig.savefig(path, dpi=200, bbox_inches="tight", pad_inches=0.25)
    plt.close(fig)


def write_dataset_charts(summary: dict[str, Any], out_dir: Path) -> list[Path]:
    """Dataset-overview charts from the summary built by scripts/first_run/00_describe_data.py."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out_dir.mkdir(parents=True, exist_ok=True)
    charts = [
        ("chart_unsupported_by_task.png", _tasks_chart),
        ("chart_ragtruth_by_model.png", _models_chart),
        ("chart_ragtruth_span_types.png", _span_types_chart),
    ]
    written = []
    with plt.rc_context(_style()):
        for filename, draw in charts:
            draw(summary, out_dir / filename, plt)
            written.append(out_dir / filename)
    return written


def write_charts(result: dict[str, Any], run_dir: Path) -> list[Path]:
    """Write every chart the results support; verifier charts need at least one OK verifier."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    charts = [("chart_evaluation_sets.png", _sets_chart)]
    if result.get("error_type_counts"):
        charts.append(("chart_error_types.png", _error_type_chart))
    if result.get("metrics"):
        charts += [("chart_verifier_recall.png", _recall_chart),
                   ("chart_balanced_accuracy.png", _accuracy_chart)]
    written = []
    with plt.rc_context(_style()):
        for filename, draw in charts:
            draw(result, run_dir / filename, plt)
            written.append(run_dir / filename)
    return written
