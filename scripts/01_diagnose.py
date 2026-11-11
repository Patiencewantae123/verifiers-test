import argparse
import sys
from pathlib import Path

from ragverifier.diagnose import run


def main() -> None:
    # Consoles with a legacy code page (e.g. cp949) cannot print every character in
    # dataset text or the report; replace those instead of crashing after the run.
    sys.stdout.reconfigure(errors="replace")
    parser = argparse.ArgumentParser(description="Run Stage 1: baseline diagnosis.")
    parser.add_argument("--config", type=Path, default=Path("configs/01_diagnose.yaml"))
    parser.add_argument("--debug", action="store_true", help="Limit each dataset split to 100 examples.")
    parser.add_argument("--per-class", type=int, default=None,
                        help="Evaluate a seeded sample of N supported + N unsupported sentences per set.")
    parser.add_argument("--only", default=None,
                        help="Comma-separated verifier names from the config (default: all).")
    args = parser.parse_args()
    only = [name.strip() for name in args.only.split(",")] if args.only else None
    run(args.config, args.debug, args.per_class, only)


if __name__ == "__main__":
    main()
