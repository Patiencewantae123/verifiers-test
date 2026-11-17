"""Copy the latest charts, result files and processed data into one folder."""
import argparse
import shutil
from datetime import datetime, timezone
from pathlib import Path

RESULT_SUFFIXES = {".json", ".csv", ".md", ".yaml"}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=Path("results"))
    parser.add_argument("--data", type=Path, default=Path("data/processed"))
    parser.add_argument("--out", type=Path, default=Path("outputs"))
    parser.add_argument("--paper", type=Path, default=Path("paper"), help="Output of scripts/03_paper.py.")
    args = parser.parse_args()

    # Newest finished run (a running one has no stage1_table.md yet).
    runs = [run for run in sorted(args.results.glob("01_diagnose_*")) if (run / "stage1_table.md").exists()]
    sources = [args.results / "data_overview", *runs[-1:]]
    groups: dict[str, list[Path]] = {"graphs": [], "results": [], "data": []}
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
        + ", ".join(f"`{folder.as_posix()}`" for folder in [*sources, args.data]) + ".",
        "Re-run that script after a new Stage 1 run to refresh this folder.", "",
    ]
    for group, paths in groups.items():
        target = args.out / group
        shutil.rmtree(target, ignore_errors=True)  # drop files from an older run
        target.mkdir(parents=True)
        lines += [f"## {group}/", ""]
        for path in paths:
            shutil.copy2(path, target / path.name)
            size = path.stat().st_size
            shown = f"{size / 2**20:.1f} MB" if size >= 2**20 else f"{size / 2**10:.0f} KB"
            lines.append(f"- `{path.name}` ({shown}), from `{path.parent.as_posix()}`")
        lines.append("")
    (args.out / "README.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
