"""Test the frozen best system on LLM-AggreFact, as set out in configs/10_aggrefact.yaml.

    py scripts/10_aggrefact.py --check     # download, apply the rules, show the counts; scores nothing
    py scripts/10_aggrefact.py --score     # compute the missing verifier scores (hours; resumable)
    py scripts/10_aggrefact.py             # write aggrefact_test.md and aggrefact_test.json

Needs access to https://huggingface.co/datasets/lytang/LLM-AggreFact and `hf auth login`. The
report goes to results_old/not_in_paper/aggrefact, which collect_outputs.py does not clear. Do not edit the
protocol after seeing the report: a changed design is a new experiment and needs new claims.
"""
import argparse
from pathlib import Path

from ragverifier.aggrefact import load_test, write_report
from ragverifier.best import score_missing, singles


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--protocol", type=Path, default=Path("configs/10_aggrefact.yaml"))
    step = parser.add_mutually_exclusive_group()
    step.add_argument("--check", action="store_true", help="Only choose the claims and show the counts.")
    step.add_argument("--score", action="store_true", help="Only compute the missing verifier scores.")
    parser.add_argument("--out", type=Path, default=Path("results_old/not_in_paper/aggrefact"))
    args = parser.parse_args()
    data = load_test(args.protocol)
    print(f"Protocol SHA-256 {data['test_sha256']}\nSample SHA-256   {data['sample_sha256']}")
    if args.check:
        for source, count in sorted(data["counts"].items()):
            print(f"{source}: {count}")
        for source, part in data["exam"].items():
            print(f"sample {source}: {int(part.unsupported.sum())} unsupported + "
                  f"{int((~part.unsupported).sum())} supported, {len(set(part.passages))} documents")
        print("sample total:", sum(len(part.examples) for part in data["exam"].values()))
        for name in singles(data["protocol"]):
            print(f"missing scores {name}:",
                  sum(data["scores"].missing(name, part.examples) for part in data["exam"].values()))
    elif args.score:
        computed = score_missing(data)
        print("Computed:", computed or "nothing, every score was already cached")
    else:
        for path in write_report(args.out, data):
            print(path)


if __name__ == "__main__":
    main()
