"""Step 9: prepare AddressTable documents (real institution names and addresses).

Usage (from the project folder):
    python scripts/09_prepare_addresstable.py --download   # first time: fetch the needed CSV files
    python scripts/09_prepare_addresstable.py              # build the train / validation / test files

The download reads only the needed members of the 7 GB Zenodo archive
(about 54 MB) into data/raw/addresstable/. See docs/DATASETS.md, Section 4b.
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.addresstable import download, run_pipeline
from src.config import load_config, setup_logging


def main() -> int:
    parser = argparse.ArgumentParser(description="Prepare AddressTable for PrivacyLens.")
    parser.add_argument("--download", action="store_true", help="fetch the CSV files from Zenodo first")
    arguments = parser.parse_args()

    config = load_config()
    setup_logging(config)
    if arguments.download:
        download(config)
    try:
        summary = run_pipeline(config)
    except FileNotFoundError as error:
        print(f"ERROR: {error}")
        return 1
    print("\n=== AddressTable prepared ===")
    print(json.dumps({key: value for key, value in summary.items() if key != "splits"}, indent=1))
    for split, details in summary["splits"].items():
        print(split, details["documents"], "documents,", details["templates"], "templates,", details["labels"])
    print("Full summary in reports/metrics/addresstable_summary.json")
    return 0


if __name__ == "__main__":
    sys.exit(main())
