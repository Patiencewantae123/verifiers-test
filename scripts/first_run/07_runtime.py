"""Run-time table: measured CPU speed per verifier and set, CPU time of each run's sample, and
projected time for the complete test sets (writes runtime.md and runtime.csv)."""
import argparse
from pathlib import Path

from ragverifier.timing import write_runtime


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--screening", type=Path, required=True, help="Run with every verifier.")
    parser.add_argument("--confirm", type=Path, help="Confirmatory run (pre-specified verifiers, larger samples).")
    parser.add_argument("--cache", type=Path, default=Path("results/score_cache.sqlite3"))
    parser.add_argument("--out", type=Path, default=Path("scores/screening_run"))
    args = parser.parse_args()
    for path in write_runtime(args.out, args.screening, args.confirm, args.cache):
        print(path)


if __name__ == "__main__":
    main()
