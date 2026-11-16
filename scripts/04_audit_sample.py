import argparse
from collections import Counter
from pathlib import Path

import yaml

from ragverifier.audit import build_sample, write_sample


def main() -> None:
    parser = argparse.ArgumentParser(description="Write the fixed, stratified human-audit sample for app.py.")
    parser.add_argument("--config", type=Path, default=Path("configs/01_diagnose.yaml"))
    parser.add_argument("--per-group", type=int, default=50)
    parser.add_argument("--out", type=Path, default=Path("audit/sample_200.csv"))
    args = parser.parse_args()
    if args.out.exists():
        raise SystemExit(f"{args.out} exists; delete it first if you really want a new sample.")
    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    rows = build_sample(config, Path(config["data_dir"]), args.per_group)
    write_sample(args.out, rows)
    print(args.out, dict(Counter(row["dataset"] for row in rows)))


if __name__ == "__main__":
    main()
