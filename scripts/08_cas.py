"""Compare CAS v1's NLI verifier with the Stage 1 verifiers on the screening sample.

Run CAS first, on the screening sample:
    py scripts/01_diagnose.py --per-class 400 --only cas_nli
then:
    py scripts/08_cas.py --screening results/<screening run> --cas results/<that run>
"""
import argparse
from pathlib import Path

from ragverifier.cas import write_cas_report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--screening", type=Path, required=True, help="The screening run behind the paper.")
    parser.add_argument("--cas", type=Path, required=True, help="The run that scored cas_nli on the same sample.")
    parser.add_argument("--out", type=Path, default=Path("results_old/not_in_paper"))
    parser.add_argument("--draws", type=int, default=2000)
    args = parser.parse_args()
    for path in write_cas_report(args.out, args.screening, args.cas, args.draws):
        print(path)


if __name__ == "__main__":
    main()
