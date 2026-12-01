"""Step 7: prepare Few-NERD sentences (organisations and places) for training and testing.

Usage (from the project folder):
    python scripts/07_prepare_fewnerd.py                     # train 5,000 / validation 2,000 / test 3,000
    python scripts/07_prepare_fewnerd.py --extra-train 20000 # also a 20,000-sentence training sample

Needs the three parquet files of the "supervised" configuration of
https://huggingface.co/datasets/DFKI-SLT/few-nerd in data/raw/fewnerd/
(train.parquet, validation.parquet, test.parquet).
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import load_config, setup_logging
from src.data_preparation import DataError
from src.fewnerd import run_pipeline


def main() -> int:
    parser = argparse.ArgumentParser(description="Prepare Few-NERD for PrivacyLens.")
    parser.add_argument("--extra-train", type=int, action="append", default=[], help="also write a training sample of this size")
    arguments = parser.parse_args()

    config = load_config()
    setup_logging(config)
    try:
        summary = run_pipeline(config, tuple(arguments.extra_train))
    except DataError as error:
        print(f"ERROR: {error}")
        return 1
    print("\n=== Few-NERD prepared ===")
    for split, details in summary["splits"].items():
        print(split, json.dumps({key: value for key, value in details.items() if key != "usable"}, indent=1))
    print("Full summary in reports/metrics/fewnerd_summary.json")
    return 0


if __name__ == "__main__":
    sys.exit(main())
