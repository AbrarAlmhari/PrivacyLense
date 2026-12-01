"""Pipeline for AddressTable: real institution names and postal addresses.

AddressTable (Ahmadi et al., 2026, https://zenodo.org/records/23867804) is a table
of real postal addresses of public organisations (hospitals, universities,
schools, libraries, museums, government offices). Each record exists twice: as
found on the web ("dirty": abbreviations, typos, missing parts) and corrected
from OpenStreetMap ("clean").

The table has no sentences, so this module writes short documents around the
records with fixed templates and labels the inserted values:

    Load -> Filter -> Split names -> Fill templates -> Export -> Summary

Run it with:  ``python scripts/09_prepare_addresstable.py``

Choices (details in docs/DATASETS.md, Section 4b):

* Only organisations from English-speaking countries, and only names that
  contain a word that marks an organisation ("Hospital", "University", ...).
  This drops records whose name is a person, a place or a mislabelled shop.
* Names are split into train / validation / test first, so a test document
  never contains a name seen in training. Templates are split too.
* Half the documents use the web ("dirty") spelling of the address, so the
  model also sees "S 31St St" and "W Wisconsin Ave.".
* Labels follow Nemotron-PII: the organisation is ORG, house number + street
  is ADDRESS, city, region and country are LOCATION, postcodes are not labelled.
* The person names in the templates come from their own fictional list, not
  from the lists of the synthetic test documents, so those tests stay fair.
"""

from __future__ import annotations

import csv
import io
import json
import logging
import random
import re
import urllib.request
import zipfile
from collections import Counter
from pathlib import Path

from src.config import resolve_path

logger = logging.getLogger(__name__)

SPLITS = ("train", "validation", "test")
COLUMNS = ("uid", "domain", "document_type", "document_format", "locale", "text", "entities", "regex_entities")
FIELDS = ("name", "house_number", "road", "postcode", "locality", "region", "country")

# Words that show a name belongs to an organisation (checked as whole words, any case).
ORG_WORDS = (
    "university", "college", "school", "academy", "institute", "polytechnic", "seminary", "campus",
    "hospital", "medical", "health", "healthcare", "clinic", "infirmary", "hospice", "rehabilitation",
    "library", "museum", "gallery", "archives", "department", "office", "county", "city of", "town of",
    "village of", "court", "police", "sheriff", "agency", "authority", "commission", "board", "council",
    "ministry", "bureau", "service", "services", "foundation", "society", "association", "trust", "center",
    "centre", "church", "district", "corporation", "company", "inc", "llc", "ltd", "group", "law",
)
# Signs that the "organisation" is really a person.
PERSON_SIGNS = re.compile(r"\b(Esq|Dr|MD|DDS|Mr|Mrs|Ms|Attorney at Law)\b\.?")

# Fictional people, deliberately different from src/synthetic_data.py.
FIRST_NAMES = (
    "Hannah", "Ethan", "Grace", "Noah", "Chloe", "Ryan", "Zainab", "Tariq", "Maryam", "Bilal",
    "Rania", "Samir", "Elena", "Mateo", "Aisha", "Kofi", "Ingrid", "Tomas", "Yara", "Nadia",
)
LAST_NAMES = (
    "Carter", "Bennett", "Hughes", "Fleming", "Al-Rashid", "Barakat", "Saleh", "Qureshi", "Lindqvist",
    "Moreau", "Kowalski", "Mensah", "Ortega", "Fischer", "Al-Amri", "Darwish", "Gallagher", "Price",
)

TEMPLATES = {
    "train": [
        "Please send the signed referral form to {ORG}, {ADDR}, {CITY}, {REGION} {POSTCODE}.",
        "Dear {PERSON},\nThank you for visiting {ORG}. Our main office has moved to {ADDR}, {CITY}.\nKind regards,\nPatient Services",
        "Organisation: {ORG}\nAddress: {ADDR}\n{CITY}, {REGION} {POSTCODE}\nCountry: {COUNTRY}",
        "{ORG}\n{ADDR}\n{CITY}, {REGION} {POSTCODE}\n\nINVOICE NO. 2031\nAmount due: 450.00",
        "The applicant completed an internship at {ORG} in {CITY} between June and August.",
        "Mail the original documents to the admissions office of {ORG} at {ADDR}, {CITY}, {REGION}.",
        "Shipping address: {ADDR}, {CITY} {POSTCODE} (attn. {PERSON}, {ORG})",
        "{PERSON} was referred by {ORG} for a follow-up appointment next month.",
        "Meeting location: {ORG}, {ADDR}. Parking is available on site.",
        "Employer: {ORG}\nWork address: {ADDR}, {CITY}\nPosition: Administrative Assistant",
        "According to the letter from {ORG}, the records were sent to its {CITY} office on 3 May.",
        "Return to: {ORG} - {ADDR} - {CITY}, {REGION} {POSTCODE}",
        "We confirm that {PERSON} is registered with {ORG} ({CITY}, {REGION}) for the current year.",
        "Visitors should report to the front desk of {ORG}, located at {ADDR} in {CITY}.",
        "Previous provider: {ORG}\nCity: {CITY}\nState/Region: {REGION}",
        "From: {ORG} <info@example.org>\nSubject: Updated address\nPlease note our new address: {ADDR}, {CITY}, {REGION} {POSTCODE}, {COUNTRY}.",
    ],
    "validation": [
        "The volunteer program is run by {ORG}, {ADDR}, {CITY}.",
        "Billing contact\nName: {PERSON}\nInstitution: {ORG}\nStreet: {ADDR}\nCity: {CITY}\nPostcode: {POSTCODE}",
        "{PERSON} transferred the file to {ORG} in {CITY}, {REGION} after the review.",
    ],
    "test": [
        "Please forward all correspondence to {ORG} at {ADDR}, {CITY}, {REGION} {POSTCODE}, {COUNTRY}.",
        "Site visit report\nVenue: {ORG}\nLocation: {ADDR}\n{CITY}, {REGION}\nContact: {PERSON}",
        "The reference letter was signed by {PERSON} on behalf of {ORG}, whose offices are at {ADDR} in {CITY}.",
        "Delivery to {ADDR}, {CITY} {POSTCODE} failed because {ORG} was closed.",
        "Records request sent to {ORG} ({CITY}) by {PERSON}.",
    ],
}
SLOT_LABELS = {"ORG": "ORG", "ADDR": "ADDRESS", "CITY": "LOCATION", "REGION": "LOCATION", "COUNTRY": "LOCATION", "PERSON": "PERSON"}
SLOT = re.compile(r"\{([A-Z]+)\}")


# --------------------------------------------------------------- 0. DOWNLOAD
class _RangeFile(io.RawIOBase):
    """Read-only file over HTTP range requests, so single members of the 7 GB zip can be read."""

    def __init__(self, url: str):
        self.url, self.position = url, 0
        request = urllib.request.Request(url, method="HEAD", headers={"User-Agent": "PrivacyLens-data-script"})
        with urllib.request.urlopen(request) as response:
            self.url, self.size = response.geturl(), int(response.headers["Content-Length"])

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def tell(self) -> int:
        return self.position

    def seek(self, offset: int, whence: int = 0) -> int:
        self.position = {0: offset, 1: self.position + offset, 2: self.size + offset}[whence]
        return self.position

    def readinto(self, buffer) -> int:
        if self.position >= self.size or len(buffer) == 0:
            return 0
        end = min(self.position + len(buffer), self.size) - 1
        headers = {"Range": f"bytes={self.position}-{end}", "User-Agent": "PrivacyLens-data-script"}
        with urllib.request.urlopen(urllib.request.Request(self.url, headers=headers)) as response:
            data = response.read()
        buffer[: len(data)] = data
        self.position += len(data)
        return len(data)


def download(config: dict) -> list[Path]:
    """Copy the chosen organisation types (named, clean + dirty) from the Zenodo zip."""
    settings = config["addresstable"]
    raw_dir = resolve_path(settings["raw_dir"])
    archive = zipfile.ZipFile(io.BufferedReader(_RangeFile(settings["zip_url"]), buffer_size=1 << 20))
    written = []
    for poi in settings["poi_types"]:
        for kind in ("clean", "dirty"):
            target = raw_dir / poi / f"{kind}.csv"
            if target.exists():
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(archive.read(f"AddressTable/POIs/{poi}/named/{kind}.csv"))
            written.append(target)
            logger.info("Downloaded %s", target)
    attribution = raw_dir / "ATTRIBUTION.md"
    if not attribution.exists():
        attribution.write_bytes(archive.read("AddressTable/ATTRIBUTION.md"))
    return written


# ------------------------------------------------------------------- 1. LOAD
def _read_csv(path: Path) -> dict[str, dict]:
    with open(path, encoding="utf-8", newline="") as file:
        return {row["id"]: row for row in csv.DictReader(file)}


def load_records(config: dict) -> list[dict]:
    """One record per id: ``{"id", "poi", "country_code", "clean": {...}, "dirty": {...}}``."""
    settings = config["addresstable"]
    raw_dir = resolve_path(settings["raw_dir"])
    records = []
    for poi in settings["poi_types"]:
        clean_path = raw_dir / poi / "clean.csv"
        if not clean_path.exists():
            raise FileNotFoundError(f"{clean_path} is missing; run scripts/09_prepare_addresstable.py --download")
        clean, dirty = _read_csv(clean_path), _read_csv(raw_dir / poi / "dirty.csv")
        for record_id, row in clean.items():
            records.append({
                "id": record_id,
                "poi": poi,
                "country_code": (row.get("country_code") or "").lower(),
                "clean": {field: (row.get(field) or "").strip() for field in FIELDS},
                "dirty": {field: (dirty.get(record_id, {}).get(field) or "").strip() for field in FIELDS},
            })
    logger.info("Loaded %d AddressTable records", len(records))
    return records


# ----------------------------------------------------------------- 2. FILTER
def is_organisation_name(name: str) -> bool:
    """True when the name contains an organisation word and no sign of a person."""
    if not name or PERSON_SIGNS.search(name) or len(name) > 80:
        return False
    lowered = name.lower()
    return any(re.search(rf"(?<![a-z]){re.escape(word)}(?![a-z])", lowered) for word in ORG_WORDS)


def usable_value(value: str) -> bool:
    """Reject empty values and values that hold several entries or line breaks."""
    return bool(value) and not any(mark in value for mark in (";", "|", "\n", "\t")) and len(value) <= 60


def filter_records(records: list[dict], countries: list[str]) -> tuple[list[dict], Counter]:
    """Keep complete records of organisations in the chosen countries; count why others were dropped."""
    kept, dropped = [], Counter()
    for record in records:
        clean = record["clean"]
        if record["country_code"] not in countries:
            dropped["other country"] += 1
        elif not all(usable_value(clean[field]) for field in ("name", "house_number", "road", "locality", "region")):
            dropped["incomplete or several values"] += 1
        elif not is_organisation_name(clean["name"]):
            dropped["name is not clearly an organisation"] += 1
        else:
            kept.append(record)
    return kept, dropped


def deduplicate(records: list[dict]) -> list[dict]:
    """Keep one record per organisation name (the table repeats many entities).

    Both spellings count: a record is dropped when its corrected name OR its web
    name was already used, so no name can appear in two splits.
    """
    seen, unique = set(), []
    for record in sorted(records, key=lambda r: r["id"]):
        keys = {re.sub(r"\W+", " ", record[kind]["name"].lower()).strip() for kind in ("clean", "dirty")} - {""}
        if not keys & seen:
            seen |= keys
            unique.append(record)
    return unique


# ------------------------------------------------------------- 3. SPLIT NAMES
def split_names(records: list[dict], shares: dict, seed: int) -> dict[str, list[dict]]:
    """Random split by organisation (each name is in exactly one split)."""
    shuffled = records[:]
    random.Random(seed).shuffle(shuffled)
    n_validation = round(len(shuffled) * shares["validation"])
    n_test = round(len(shuffled) * shares["test"])
    return {
        "test": shuffled[:n_test],
        "validation": shuffled[n_test : n_test + n_validation],
        "train": shuffled[n_test + n_validation :],
    }


# ---------------------------------------------------------- 4. FILL TEMPLATES
def choose_values(record: dict, use_dirty: bool) -> dict[str, str]:
    """Slot values for one record; dirty fields fall back to clean ones when unusable."""
    clean, dirty = record["clean"], record["dirty"]

    def pick(field: str) -> str:
        value = dirty[field] if use_dirty else ""
        return value if usable_value(value) else clean[field]

    number, road = pick("house_number"), pick("road")
    if number in road or re.search(r"\d{3,}", road) or "," in road:  # parsing errors in the web version
        number, road = clean["house_number"], clean["road"]
    return {
        "ORG": pick("name"),
        "ADDR": f"{number} {road}",
        "CITY": pick("locality"),
        "REGION": pick("region"),
        "POSTCODE": pick("postcode"),
        "COUNTRY": pick("country") or clean["country"],
    }


def render(template: str, values: dict[str, str]) -> tuple[str, list[dict]]:
    """Insert the values and return the text with character-exact labels.

    Empty optional values (postcode, country) leave no stray space before a comma or bracket.
    """
    text, entities = "", []
    pieces = SLOT.split(template)  # literal, slot, literal, slot, ..., literal
    for index, piece in enumerate(pieces):
        if index % 2 == 0:  # literal text
            if piece[:1] in (",", ".", ")"):
                text = text.rstrip(" ")
            text += piece
            continue
        value = values.get(piece, "")
        if value and piece in SLOT_LABELS:
            entities.append({"start": len(text), "end": len(text) + len(value), "label": SLOT_LABELS[piece]})
        text += value
    return text, entities


def make_documents(records: list[dict], split: str, count: int, seed: int) -> list[dict]:
    """``count`` documents for one split; every name is used before any name is reused."""
    rng = random.Random(f"{seed}-{split}")
    templates = TEMPLATES[split]
    documents = []
    order = records[:]
    while len(documents) < count and order:
        rng.shuffle(order)
        for record in order:
            if len(documents) == count:
                break
            values = choose_values(record, use_dirty=rng.random() < 0.5)
            values["PERSON"] = f"{rng.choice(FIRST_NAMES)} {rng.choice(LAST_NAMES)}"
            template_index = rng.randrange(len(templates))
            text, entities = render(templates[template_index], values)
            documents.append({
                "uid": f"addresstable-{split}-{len(documents)}",
                "domain": record["poi"],
                "document_type": f"template_{split}_{template_index}",
                "document_format": "structured" if "\n" in text else "unstructured",
                "locale": record["country_code"],
                "text": text,
                "entities": entities,
                "regex_entities": [],
            })
    return documents


# ------------------------------------------------------- 5. EXPORT, 6. SUMMARY
def export(documents: list[dict], name: str, config: dict) -> Path:
    path = resolve_path(config["data"]["processed_dir"]) / name
    with open(path, "w", encoding="utf-8") as file:
        for document in documents:
            file.write(json.dumps({key: document[key] for key in COLUMNS}, ensure_ascii=False) + "\n")
    logger.info("Exported %d documents to %s", len(documents), path)
    return path


def describe(documents: list[dict]) -> dict:
    return {
        "documents": len(documents),
        "labels": dict(Counter(e["label"] for d in documents for e in d["entities"]).most_common()),
        "organisation_types": dict(Counter(d["domain"] for d in documents).most_common()),
        "countries": dict(Counter(d["locale"] for d in documents).most_common()),
        "templates": len({d["document_type"] for d in documents}),
    }


def run_pipeline(config: dict) -> dict:
    """Prepare the three files and save ``reports/metrics/addresstable_summary.json``."""
    settings = config["addresstable"]
    records = load_records(config)
    kept, dropped = filter_records(records, settings["countries"])
    unique = deduplicate(kept)
    names = split_names(unique, settings["name_shares"], settings["seed"])
    summary = {
        "source": "AddressTable v2.0 (Zenodo record 23867804), named records of: " + ", ".join(settings["poi_types"]),
        "licence": "CC BY 4.0 (Zenodo record); addresses from OpenStreetMap under ODbL 1.0, see ATTRIBUTION.md",
        "records_loaded": len(records),
        "records_dropped": dict(dropped),
        "records_kept": len(kept),
        "distinct_organisations": len(unique),
        "organisations_per_split": {split: len(names[split]) for split in SPLITS},
        "splits": {},
    }
    for split in SPLITS:
        documents = make_documents(names[split], split, settings[f"{split}_documents"], settings["seed"])
        export(documents, f"addresstable_{split}.jsonl", config)
        summary["splits"][split] = describe(documents)
    metrics_dir = resolve_path(config["evaluation"]["metrics_dir"])
    with open(metrics_dir / "addresstable_summary.json", "w", encoding="utf-8") as file:
        json.dump(summary, file, indent=2)
    return summary
