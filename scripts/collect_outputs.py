"""Copy the latest charts, result files and processed data into one folder, and merge each
run's per-verifier predictions into one table (outputs/merged/)."""
import argparse
import json
import shutil
from datetime import datetime, timezone
from pathlib import Path

import yaml

from ragverifier.best import load as load_best_protocol
from ragverifier.best import write_report as write_best_report
from ragverifier.cas import write_cas_report
from ragverifier.merged import write_merged
from ragverifier.timing import write_runtime

RESULT_SUFFIXES = {".json", ".csv", ".md", ".yaml"}
OLD = Path("results_old")  # charts of the first version and reports that no paper uses


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=Path("results"))
    parser.add_argument("--data", type=Path, default=Path("data/processed"))
    parser.add_argument("--out", type=Path, default=Path("outputs"))
    parser.add_argument("--paper", type=Path, default=Path("results/paper"), help="Output of scripts/03_paper.py.")
    parser.add_argument("--screening", type=Path, help="Run copied to results/ (default: newest finished run).")
    parser.add_argument("--confirm", type=Path, help="Confirmatory run, copied to results/confirmatory/.")
    parser.add_argument("--cas", type=Path, help="Run that scored cas_nli on the screening sample "
                        "(compared with the screening run by scripts/08_cas.py).")
    parser.add_argument("--best", type=Path, help="Best-system protocol (configs/09_best.yaml); rebuilds its exam "
                        "report as scripts/09_best.py does.")
    args = parser.parse_args()

    # Newest finished run (a running one has no stage1_table.md yet) that scored more than one
    # verifier: a single-verifier add-on run, such as `--only cas_nli`, is not a screening run.
    runs = [run for run in sorted(args.results.glob("01_diagnose_*"))
            if (run / "stage1_table.md").exists()
            and len(json.loads((run / "metrics.json").read_text(encoding="utf-8"))["status"]) > 1]
    screening = args.screening or (runs[-1] if runs else None)
    sources = [args.results / "data_overview", *([screening] if screening else [])]
    groups: dict[str, list[Path]] = {"graphs": [], "results": [], "results/confirmatory": [], "data": []}
    if args.confirm:  # its charts are in the paper figures (Table 5, Figure 7)
        groups["results/confirmatory"] = sorted(p for p in args.confirm.glob("*") if p.suffix in RESULT_SUFFIXES)
    for folder in sources:
        for path in sorted(folder.glob("*")):
            if path.suffix == ".png":
                groups["graphs"].append(path)
            elif path.suffix in RESULT_SUFFIXES:
                groups["results"].append(path)
    # The paper's figures, as the white-background copies sized for the Word manuscript.
    paper_figures = args.paper / "figures" / "word"
    if paper_figures.exists():
        sources.append(paper_figures)
        groups["graphs"] += sorted(paper_figures.glob("*.png"))
    if (args.paper / "claims_check.md").exists():
        groups["results"].append(args.paper / "claims_check.md")
    groups["data"] = sorted(args.data.glob("*_sentences.*"))

    lines = [
        "# Stage 1 outputs", "",
        f"Collected {datetime.now(timezone.utc):%Y-%m-%d %H:%M} UTC by `scripts/collect_outputs.py` from "
        + ", ".join(f"`{folder.as_posix()}`" for folder in [*sources, *([args.confirm] if args.confirm else []),
                                                             args.data]) + ".",
        "Re-run that script after a new Stage 1 run to refresh this folder.", "",
    ]
    for group, paths in groups.items():
        if not paths and group == "results/confirmatory":
            continue
        target = OLD / "not_in_paper" / "graphs" if group == "graphs" else args.out / group
        shutil.rmtree(target, ignore_errors=True)  # drop files from an older run
        target.mkdir(parents=True)
        lines += [f"## {target.as_posix()}/", ""]
        for path in paths:
            shutil.copy2(path, target / path.name)
            size = path.stat().st_size
            shown = f"{size / 2**20:.1f} MB" if size >= 2**20 else f"{size / 2**10:.0f} KB"
            lines.append(f"- `{path.name}` ({shown}), from `{path.parent.as_posix()}`")
        lines.append("")
    if screening:  # run time per verifier, from the speeds measured in the score cache
        config = yaml.safe_load((screening / "config.yaml").read_text(encoding="utf-8"))
        cache = Path(config.get("score_cache", "results/score_cache.sqlite3"))
        if cache.exists():
            lines += ["## results/ (run time)", ""]
            for path in write_runtime(args.out / "results", screening, args.confirm, cache):
                lines.append(f"- `{path.name}` ({path.stat().st_size / 2**10:.0f} KB), from `scripts/07_runtime.py`")
            lines.append("")
    if screening and args.cas:  # CAS v1's verifier, scored on its own after the paper's runs
        lines += ["## results_old/not_in_paper/ (CAS verifier)", ""]
        for path in write_cas_report(OLD / "not_in_paper", screening, args.cas):
            lines.append(f"- `{path.name}` ({path.stat().st_size / 2**10:.0f} KB), from `scripts/08_cas.py` "
                         f"and `{args.cas.as_posix()}`")
        lines.append("")
    if args.best:  # the best-system exam names its own runs in its protocol
        lines += ["## results_old/not_in_paper/ (best system)", ""]
        for path in write_best_report(OLD / "not_in_paper", load_best_protocol(args.best)):
            lines.append(f"- `{path.name}` ({path.stat().st_size / 2**10:.0f} KB), from `scripts/09_best.py` "
                         f"and `{args.best.as_posix()}`")
        lines.append("")
    # One table per run: all sets, all verifiers, with the evidence documents.
    tiers = {tier: run for tier, run in (("screening", screening), ("confirmatory", args.confirm)) if run}
    if tiers:
        config = yaml.safe_load((next(iter(tiers.values())) / "config.yaml").read_text(encoding="utf-8"))
        target = args.out / "merged"
        shutil.rmtree(target, ignore_errors=True)
        lines += ["## merged/", ""]
        for path in write_merged(target, tiers, config, Path(config["data_dir"]), args.data):
            size = path.stat().st_size
            shown = f"{size / 2**20:.1f} MB" if size >= 2**20 else f"{size / 2**10:.0f} KB"
            lines.append(f"- `{path.name}` ({shown})")
        lines.append("")
    (args.out / "README.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
