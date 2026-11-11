import argparse
import json
import sys
from pathlib import Path

from ragverifier.plots import write_charts


def main() -> None:
    parser = argparse.ArgumentParser(description="Draw Stage 1 charts from a run's metrics.json.")
    parser.add_argument(
        "run_dir", type=Path, nargs="?",
        help="Run directory (default: the most recent results/01_diagnose_* run).",
    )
    args = parser.parse_args()
    run_dir = args.run_dir
    if run_dir is None:
        runs = sorted(Path("results").glob("01_diagnose_*"))
        if not runs:
            sys.exit("No runs found in results/; run scripts/01_diagnose.py first.")
        run_dir = runs[-1]
    result = json.loads((run_dir / "metrics.json").read_text(encoding="utf-8"))
    for path in write_charts(result, run_dir):
        print(path)


if __name__ == "__main__":
    main()
