import argparse
import json
import sys
from pathlib import Path

from ragverifier.robustness import analyse, write_charts, write_report


def main() -> None:
    parser = argparse.ArgumentParser(description="Robustness checks on a Stage 1 run (no rescoring).")
    parser.add_argument("run_dir", type=Path, nargs="?",
                        help="Run directory (default: the most recent results/01_diagnose_* run).")
    parser.add_argument("--draws", type=int, default=2000, help="Bootstrap resamples (default 2000).")
    parser.add_argument("--audit", type=Path, action="append",
                        help="Human audit CSV; repeat for a second annotator (default: audit/annotations/*.csv from "
                             "app.py, else the run's tagger_audit_200.csv).")
    args = parser.parse_args()
    run_dir = args.run_dir
    if run_dir is None:
        runs = sorted(Path("results").glob("01_diagnose_*"))
        if not runs:
            sys.exit("No runs found in results/; run scripts/first_run/01_diagnose.py first.")
        run_dir = runs[-1]
    analysis = analyse(run_dir, args.draws, args.audit)
    (run_dir / "robustness.json").write_text(json.dumps(analysis, indent=2, ensure_ascii=False), encoding="utf-8")
    write_report(analysis, run_dir / "robustness.md")
    result = json.loads((run_dir / "metrics.json").read_text(encoding="utf-8"))
    for path in [run_dir / "robustness.json", run_dir / "robustness.md", *write_charts(analysis, result, run_dir)]:
        print(path)


if __name__ == "__main__":
    main()
