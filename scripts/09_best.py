"""Best system: score what is missing, then run the exam set out in configs/09_best.yaml.

    py scripts/09_best.py --score     # compute missing verifier scores (resumable)
    py scripts/09_best.py             # run the exam and write best_system.md and best_system.json

Both steps are deterministic. Do not edit the protocol after seeing the exam: a changed design
is a new experiment and needs new exam sentences.
"""
import argparse
from pathlib import Path

from ragverifier.best import load, score_missing, write_report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--protocol", type=Path, default=Path("configs/09_best.yaml"))
    parser.add_argument("--score", action="store_true", help="Only compute the missing verifier scores.")
    parser.add_argument("--out", type=Path, default=Path("results_old/not_in_paper"))
    args = parser.parse_args()
    data = load(args.protocol)
    if args.score:
        computed = score_missing(data)
        print("Computed:", computed or "nothing, every score was already cached")
        return
    for path in write_report(args.out, data):
        print(path)


if __name__ == "__main__":
    main()
