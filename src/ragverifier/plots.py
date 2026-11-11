"""Stage 1 charts, written as PNG files next to metrics.json.

Colour follows the dataset in every chart; values are printed on the bars and the
same numbers are in stage1_table.md, so no reading depends on colour alone.
"""
from pathlib import Path
from typing import Any

from .schema import REPORT_TYPES

SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK_SECONDARY = "#52514e"
INK_MUTED = "#898781"
GRID = "#e1e0d9"
BASELINE = "#c3c2b7"
# Reference categorical slots 1-3 (validated all-pairs for colour-vision deficiency).
DATASET_COLORS = {
    "ragtruth_test": "#2a78d6",
    "halu_eval": "#eb6834",
    "llm_aggrefact": "#1baf7a",
}
VALIDATION_COLOR = INK_MUTED  # the tuning split is context, not an evaluation set
DATASET_LABELS = {
    "ragtruth_test": "RAGTruth test",
    "halu_eval": "HaluEval",
    "llm_aggrefact": "LLM-AggreFact",
    "ragtruth_validation": "RAGTruth validation",
}
DATASET_ORDER = ("ragtruth_test", "halu_eval", "llm_aggrefact", "ragtruth_validation")
VERIFIER_LABELS = {"alignscore": "AlignScore", "minicheck": "MiniCheck", "llm_judge": "LLM judge"}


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
        share = 100 * info["unsupported"] / info["sentences"] if info["sentences"] else 0.0
        color = DATASET_COLORS.get(name, VALIDATION_COLOR)
        ax.barh(row, share, height=0.5, color=color, edgecolor=SURFACE, linewidth=1.5)
        _bar_label(ax, share, row,
                   f"{share:.1f}%   {info['unsupported']:,} of {info['sentences']:,} sentences", 100)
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
    verifiers = list(result["metrics"])
    names = [name for name in DATASET_ORDER if any(name in result["metrics"][v] for v in verifiers)]
    fig, axes = plt.subplots(
        1, len(verifiers), figsize=(3.4 * len(verifiers) + 1.4, 0.32 * len(REPORT_TYPES) * len(names) + 2.2),
        sharey=True, squeeze=False,
    )
    axes = list(axes[0])
    fig.subplots_adjust(left=0.13, right=0.97, top=0.74, bottom=0.12, wspace=0.25)
    for ax, verifier in zip(axes, verifiers, strict=True):
        scores = result["metrics"][verifier]
        series = [  # every panel keeps every dataset so bars line up; missing -> "n/a"
            (name, [scores[name]["error_type_recall"][kind] if name in scores else None
                    for kind in REPORT_TYPES])
            for name in names
        ]
        _grouped_rows(ax, list(REPORT_TYPES), series, 1, "{:.2f}")
        ax.set_xlim(0, 1.18)
        ax.set_xticks([0, 0.25, 0.5, 0.75, 1], ["0", ".25", ".50", ".75", "1"])
        ax.set_title(VERIFIER_LABELS.get(verifier, verifier), loc="left", fontsize=9.5,
                     color=INK, fontweight="semibold", pad=6)
    _legend(fig, axes, names)
    _header(fig, axes, "Verifier recall by error type",
            "Share of each type's unsupported sentences the verifier flags · "
            "threshold tuned on RAGTruth validation", legend=True)
    fig.savefig(path, dpi=200, bbox_inches="tight", pad_inches=0.25)
    plt.close(fig)


def _accuracy_chart(result: dict[str, Any], path: Path, plt: Any) -> None:
    verifiers = list(result["metrics"])
    names = [name for name in DATASET_ORDER if any(name in result["metrics"][v] for v in verifiers)]
    series = [
        (name, [result["metrics"][v][name]["balanced_accuracy"] if name in result["metrics"][v] else None
                for v in verifiers])
        for name in names
    ]
    fig, ax = plt.subplots(figsize=(8, 0.42 * len(verifiers) * max(len(names), 1) + 2.0))
    fig.subplots_adjust(left=0.18, right=0.97, top=0.74, bottom=0.14)
    _grouped_rows(ax, [VERIFIER_LABELS.get(v, v) for v in verifiers], series, 1, "{:.3f}")
    ax.axvline(0.5, color=BASELINE, linewidth=0.8, zorder=0.8)  # behind the bars
    ax.text(0.5, -0.5, " chance", fontsize=7.5, color=INK_MUTED, va="bottom", ha="left")
    ax.set_xlim(0, 1.1)
    ax.set_xticks([0, 0.25, 0.5, 0.75, 1], ["0", ".25", ".50", ".75", "1"])
    _legend(fig, [ax], names)
    _header(fig, [ax], "Balanced accuracy per verifier",
            "Unsupported-sentence detection · threshold tuned on RAGTruth validation", legend=True)
    fig.savefig(path, dpi=200, bbox_inches="tight", pad_inches=0.25)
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
    """Dataset-overview charts from the summary built by scripts/00_describe_data.py."""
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
