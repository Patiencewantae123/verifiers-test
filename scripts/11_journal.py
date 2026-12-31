"""Journal-style tables, figures and a readable page from the saved reports of both tests.

    py scripts/11_journal.py

Reads results_old/not_in_paper/best_system.json and, once it exists, results_old/not_in_paper/aggrefact/aggrefact_test.json.
It recomputes nothing and scores nothing. Output goes to results_old/not_in_paper/journal, which collect_outputs.py
does not clear: results.html, figures/ (PDF, PNG and Word copies) and tables/ (CSV and LaTeX).
"""
import argparse
from pathlib import Path

from ragverifier.journal import build


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--exam", type=Path, default=Path("results_old/not_in_paper/best_system.json"))
    parser.add_argument("--new-test", type=Path, default=Path("results_old/not_in_paper/aggrefact/aggrefact_test.json"))
    parser.add_argument("--protocol", type=Path, default=Path("configs/09_best.yaml"))
    parser.add_argument("--out", type=Path, default=Path("results_old/not_in_paper/journal"))
    args = parser.parse_args()
    for path in build(args.exam, args.new_test, args.protocol, args.out):
        print(path)
    if not args.new_test.exists():
        print("The new test has no report yet, so only the exam is included.")


if __name__ == "__main__":
    main()
