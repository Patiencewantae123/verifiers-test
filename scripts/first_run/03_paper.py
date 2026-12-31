import argparse
from pathlib import Path

from ragverifier.paper import build


def main() -> None:
    parser = argparse.ArgumentParser(description="Journal figures, tables and key numbers from Stage 1 runs.")
    parser.add_argument("--screening", type=Path, required=True,
                        help="Run with every verifier on the screening sample (e.g. --per-class 200).")
    parser.add_argument("--confirm", type=Path, help="Run with pre-specified verifiers on large samples.")
    parser.add_argument("--out", type=Path, default=Path("results/paper"))
    parser.add_argument("--draws", type=int, default=2000, help="Bootstrap resamples (default 2000).")
    args = parser.parse_args()
    for path in build(args.screening, args.confirm, args.out, args.draws):
        print(path)


if __name__ == "__main__":
    main()
