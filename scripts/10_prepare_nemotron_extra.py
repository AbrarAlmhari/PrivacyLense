"""Step 10: write more Nemotron-PII training documents without changing the normal splits.

Usage (from the project folder):
    python scripts/10_prepare_nemotron_extra.py --size 20000

Needs the downloaded dataset in data/raw/nemotron_pii/ (step 1). The extra documents
come from the dataset's train file and share no uid with the training or validation
documents, so validation and test stay unchanged. Result:
data/processed/nemotron_extra_train.jsonl and reports/metrics/nemotron_extra_summary.json.
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import load_config, setup_logging
from src.data_preparation import DataError, extra_training_sample


def main() -> int:
    parser = argparse.ArgumentParser(description="Write extra Nemotron-PII training documents.")
    parser.add_argument("--size", type=int, default=20000)
    arguments = parser.parse_args()
    config = load_config()
    setup_logging(config)
    try:
        summary = extra_training_sample(config, arguments.size)
    except DataError as error:
        print(f"ERROR: {error}")
        return 1
    print(json.dumps(summary, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
