import argparse
from pathlib import Path

from ragverifier.diagnose import run


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Stage 1: baseline diagnosis.")
    parser.add_argument("--config", type=Path, default=Path("configs/01_diagnose.yaml"))
    parser.add_argument("--debug", action="store_true", help="Limit each dataset split to 100 examples.")
    args = parser.parse_args()
    run(args.config, args.debug)


if __name__ == "__main__":
    main()
