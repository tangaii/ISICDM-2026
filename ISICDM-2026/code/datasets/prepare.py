"""Prepare registered pairs from the authorized development splits."""

import argparse
from pathlib import Path

from generation.cta_data import SEED, prepare


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, type=Path, help="Directory with train and val subdirectories")
    parser.add_argument("--labels", required=True, type=Path, help="Private challenge label workbook")
    parser.add_argument("--run", required=True, type=Path, help="Private work directory")
    parser.add_argument("--workers", default=6, type=int)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    prepare(args.data.resolve(strict=True), args.labels.resolve(strict=True), args.run.resolve(),
            SEED, args.workers)


if __name__ == "__main__":
    main()
