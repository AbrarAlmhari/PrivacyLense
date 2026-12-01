"""Step 8 (optional): check the ai4privacy pii-masking-200k dataset against the current model.

Usage (from the project folder):
    python scripts/08_check_ai4privacy.py

Needs english_pii_43k.jsonl from https://huggingface.co/datasets/ai4privacy/pii-masking-200k
in data/raw/ai4privacy/ (not in the repository: its licence does not allow
redistributing the data or anything derived from it).

This is an assessment only. Nothing is trained and no processed copy is saved.
It reports what the dataset contains and how the current model scores on a
random sample of 2,000 English rows. Result: reports/metrics/ai4privacy_check.json
"""

import json
import logging
import random
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.ai4privacy import convert_row, luhn_valid
from src.config import load_config, resolve_path, setup_logging
from src.evaluation import evaluate_entities, spans_from_detections, spans_from_entities
from src.file_processor import load_input
from src.ner_detector import detect_with_model, load_model_from
from src.pipeline import scan
from src.schemas import NER_CATEGORIES

RAW_FILE = "data/raw/ai4privacy/english_pii_43k.jsonl"
SAMPLE_SIZE = 2000
SEED = 7
CHECKED_RULE_CATEGORIES = ("EMAIL", "PHONE", "CREDIT_CARD", "IBAN")


def describe(rows: list[dict]) -> dict:
    """What the dataset contains (counts only, no text)."""
    labels = Counter(mask["label"] for row in rows for mask in row["privacy_mask"])
    texts = [row["source_text"] for row in rows]
    lengths = sorted(len(text) for text in texts)
    cards = [m["value"] for row in rows for m in row["privacy_mask"] if m["label"] == "CREDITCARDNUMBER"]
    glued = sum(
        1
        for row in rows
        for m in row["privacy_mask"]
        if (m["start"] > 0 and row["source_text"][m["start"] - 1].isalnum())
        or (m["end"] < len(row["source_text"]) and row["source_text"][m["end"]].isalnum())
    )
    return {
        "rows": len(rows),
        "duplicate_texts": len(texts) - len(set(texts)),
        "all_lower_case_texts": sum(1 for text in texts if text == text.lower()),
        "median_characters": lengths[len(lengths) // 2],
        "spans": sum(labels.values()),
        "spans_glued_to_a_letter_or_digit": glued,
        "distinct_labels": len(labels),
        "label_counts": dict(labels.most_common()),
        "distinct_company_names": len({m["value"] for r in rows for m in r["privacy_mask"] if m["label"] == "COMPANYNAME"}),
        "card_numbers": len(cards),
        "card_numbers_passing_checksum": sum(map(luhn_valid, cards)),
    }


def round_scores(scores: dict) -> dict:
    return {key: (round(value, 4) if isinstance(value, float) else value) for key, value in scores.items()}


def main() -> int:
    config = load_config()
    setup_logging(config)
    logging.getLogger("src").setLevel(logging.WARNING)  # 2,000 scans would fill the screen
    path = resolve_path(RAW_FILE)
    if not path.exists():
        print(f"ERROR: {RAW_FILE} not found. Download it from the dataset page first.")
        return 1
    with open(path, encoding="utf-8") as file:
        rows = [json.loads(line) for line in file if line.strip()]

    summary = describe(rows)
    documents = [convert_row(row) for row in random.Random(SEED).sample(rows, SAMPLE_SIZE)]
    loaded = load_model_from(str(resolve_path(config["model"]["output_dir"])), config["model"]["max_length"], name="current")

    gold_ai = [spans_from_entities([e for e in d["entities"] if e["label"] in NER_CATEGORIES]) for d in documents]
    predicted_ai = [
        spans_from_detections(
            detect_with_model(
                d["text"],
                loaded,
                min_confidence=float(config["ner"]["min_confidence"]),
                stride=int(config["model"]["stride"]),
                batch_size=int(config["ner"]["inference_batch_size"]),
            )
        )
        for d in documents
    ]
    ai = evaluate_entities(gold_ai, predicted_ai, NER_CATEGORIES)

    gold_rules = [spans_from_entities(d["entities"]) for d in documents]
    predicted_all = [spans_from_detections(scan(load_input(text=d["text"]), config, model=loaded).detections) for d in documents]
    rules = evaluate_entities(gold_rules, predicted_all, CHECKED_RULE_CATEGORIES)

    result = {
        "dataset": "ai4privacy/pii-masking-200k (English file)",
        "purpose": "assessment only; not used for training",
        "dataset_summary": summary,
        "sample": {"documents": SAMPLE_SIZE, "seed": SEED},
        "ai_model": {"overall": round_scores(ai["overall"]), "per_category": {k: round_scores(v) for k, v in ai["per_category"].items()}},
        "rule_layer": {"overall": round_scores(rules["overall"]), "per_category": {k: round_scores(v) for k, v in rules["per_category"].items()}},
    }
    out = resolve_path(config["evaluation"]["metrics_dir"]) / "ai4privacy_check.json"
    with open(out, "w", encoding="utf-8") as file:
        json.dump(result, file, indent=2)

    print(f"Rows {summary['rows']:,}, labels {summary['distinct_labels']}, cards passing checksum "
          f"{summary['card_numbers_passing_checksum']} of {summary['card_numbers']}")
    for title, scores in (("AI model", ai), ("Rules", rules)):
        print(f"\n{title}: F1 {scores['overall']['f1']:.3f}")
        for category, values in scores["per_category"].items():
            print(f"  {category:<12} P {values['precision']:.3f}  R {values['recall']:.3f}  F1 {values['f1']:.3f}  (n={values['support']})")
    print(f"\nSaved {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
