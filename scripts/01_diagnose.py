import argparse
import sys
from pathlib import Path

from ragverifier.diagnose import run


def per_class(text: str) -> int | dict[str, int | str]:
    """'200' for every set, or 'default=200,ragtruth_test=1500,faithbench=all'."""
    if "=" not in text:
        return int(text)
    sizes: dict[str, int | str] = {}
    for part in text.split(","):
        name, value = (piece.strip() for piece in part.split("=", 1))
        sizes[name] = value if value == "all" else int(value)
    return sizes


def main() -> None:
    # Consoles with a legacy code page (e.g. cp949) cannot print every character in
    # dataset text or the report; replace those instead of crashing after the run.
    sys.stdout.reconfigure(errors="replace")
    parser = argparse.ArgumentParser(description="Run Stage 1: baseline diagnosis.")
    parser.add_argument("--config", type=Path, default=Path("configs/01_diagnose.yaml"))
    parser.add_argument("--debug", action="store_true", help="Limit each dataset split to 100 examples.")
    parser.add_argument("--per-class", type=per_class, default=None,
                        help="Seeded sample of N supported + N unsupported sentences per set, or per-set "
                             "sizes such as 'default=200,ragtruth_test=1500,faithbench=all'.")
    parser.add_argument("--only", default=None,
                        help="Comma-separated verifier names from the config (default: all).")
    args = parser.parse_args()
    only = [name.strip() for name in args.only.split(",")] if args.only else None
    run(args.config, args.debug, args.per_class, only)


if __name__ == "__main__":
    main()
