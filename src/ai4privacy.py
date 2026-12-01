"""Convert ai4privacy pii-masking-200k rows into PrivacyLens documents.

Used only to CHECK the dataset (scripts/08_check_ai4privacy.py). It is not used
for training: its licence does not allow distributing derivatives, and the
check showed that it does not cover what our model is missing
(see docs/DATASETS.md, Section 7.1).

The dataset labels names in pieces (FIRSTNAME, MIDDLENAME, LASTNAME) and
addresses in pieces (BUILDINGNUMBER, STREET, SECONDARYADDRESS). Our categories
cover the whole name and the whole street address, so neighbouring pieces that
are separated only by a space (or a comma, for addresses) are joined.
"""

import re

PERSON_PARTS = {"FIRSTNAME", "MIDDLENAME", "LASTNAME"}
ADDRESS_PARTS = {"BUILDINGNUMBER", "STREET", "SECONDARYADDRESS"}
SIMPLE_LABELS = {
    "COMPANYNAME": "ORG",
    "CITY": "LOCATION",
    "STATE": "LOCATION",
    "COUNTY": "LOCATION",
    "EMAIL": "EMAIL",
    "PHONENUMBER": "PHONE",
    "CREDITCARDNUMBER": "CREDIT_CARD",
    "IBAN": "IBAN",
}
# Gaps that may join two pieces of the same name or address.
PERSON_GAP = re.compile(r" ")
ADDRESS_GAP = re.compile(r"[ ,]{1,2}")


def category_of(label: str) -> str | None:
    """Our category for an ai4privacy label, or None when we do not detect it."""
    if label in PERSON_PARTS:
        return "PERSON"
    if label in ADDRESS_PARTS:
        return "ADDRESS"
    return SIMPLE_LABELS.get(label)


def convert_row(row: dict) -> dict:
    """One dataset row -> ``{"uid", "text", "entities"}`` with our categories."""
    text = row["source_text"]
    entities: list[dict] = []
    previous_kept = False  # was the span just before this one one of ours?
    for mask in sorted(row["privacy_mask"], key=lambda m: m["start"]):
        category = category_of(mask["label"])
        if category is None:
            previous_kept = False
            continue
        if previous_kept and entities[-1]["label"] == category and category in ("PERSON", "ADDRESS"):
            gap = text[entities[-1]["end"] : mask["start"]]
            pattern = PERSON_GAP if category == "PERSON" else ADDRESS_GAP
            if pattern.fullmatch(gap):
                entities[-1]["end"] = mask["end"]
                continue
        entities.append({"start": mask["start"], "end": mask["end"], "label": category})
        previous_kept = True
    return {"uid": f"ai4privacy-{row['id']}", "text": text, "entities": entities}


def luhn_valid(number: str) -> bool:
    """Bank-card checksum (the rule layer only accepts numbers that pass it)."""
    digits = [int(c) for c in number if c.isdigit()]
    total = 0
    for position, digit in enumerate(reversed(digits)):
        if position % 2:
            digit *= 2
            if digit > 9:
                digit -= 9
        total += digit
    return bool(digits) and total % 10 == 0
