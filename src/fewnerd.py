"""Pipeline for Few-NERD, a public dataset used for organisation names.

Few-NERD (Ding et al., ACL 2021) has 188,239 Wikipedia sentences, labelled
word by word with 66 fine entity types such as ``organization-education`` or
``building-hospital``. That variety (universities, ministries, hospitals,
newspapers ...) is what our model lacks: Nemotron-PII labels mostly company
names, and the team's documents contain only company names.

Workflow (run with ``python scripts/07_prepare_fewnerd.py``):

    Load -> Validate -> Filter -> Map labels -> Rebuild text -> Sample -> Export -> Summary

Main decisions (details in docs/DATASETS.md):

* Sentences with a **person** are left out: Wikipedia names are real people,
  and the project uses no real personal data.
* Organisation types that are not useful for redaction (sports teams,
  parties, religions, bands, leagues) are left out as whole sentences, so
  the model is never told that such a name is "nothing".
* One-word nationality adjectives ("American") are not labelled as places,
  following the Nemotron-PII convention.
"""

from __future__ import annotations

import json
import logging
import random
import re
from collections import Counter
from pathlib import Path

import pandas as pd

from src.config import resolve_path
from src.data_preparation import DataError

logger = logging.getLogger(__name__)

SPLITS = ("train", "validation", "test")

# The 67 fine labels in the order of the dataset's ``fine_ner_tags`` (from its dataset card).
FINE_LABELS = [
    "O", "art-broadcastprogram", "art-film", "art-music", "art-other", "art-painting", "art-writtenart",
    "building-airport", "building-hospital", "building-hotel", "building-library", "building-other",
    "building-restaurant", "building-sportsfacility", "building-theater",
    "event-attack/battle/war/militaryconflict", "event-disaster", "event-election", "event-other",
    "event-protest", "event-sportsevent", "location-GPE", "location-bodiesofwater", "location-island",
    "location-mountain", "location-other", "location-park", "location-road/railway/highway/transit",
    "organization-company", "organization-education", "organization-government/governmentagency",
    "organization-media/newspaper", "organization-other", "organization-politicalparty",
    "organization-religion", "organization-showorganization", "organization-sportsleague",
    "organization-sportsteam", "other-astronomything", "other-award", "other-biologything",
    "other-chemicalthing", "other-currency", "other-disease", "other-educationaldegree", "other-god",
    "other-language", "other-law", "other-livingthing", "other-medical", "person-actor",
    "person-artist/author", "person-athlete", "person-director", "person-other", "person-politician",
    "person-scholar", "person-soldier", "product-airplane", "product-car", "product-food", "product-game",
    "product-other", "product-ship", "product-software", "product-train", "product-weapon",
]

# Tokens that attach to the previous word (no space before them) or to the next one.
NO_SPACE_BEFORE = {",", ".", ";", ":", "!", "?", ")", "]", "}", "%", "'s", "n't", "'", "''", "'re", "'ve", "'ll", "'d", "'m"}
NO_SPACE_AFTER = {"(", "[", "{", "$", "``"}
DEMONYM_ENDINGS = ("ian", "ese", "ish", "ean")


# ------------------------------------------------------------------ 1. LOAD
def load_split(split: str, config: dict) -> pd.DataFrame:
    """Read one parquet file of the supervised configuration."""
    path = resolve_path(config["fewnerd"]["raw_dir"]) / f"{split}.parquet"
    if not path.exists():
        raise DataError(
            f"Few-NERD file not found: {path}. Download the supervised configuration from "
            "https://huggingface.co/datasets/DFKI-SLT/few-nerd into that folder."
        )
    frame = pd.read_parquet(path, columns=["id", "tokens", "fine_ner_tags"])
    logger.info("Loaded %d Few-NERD %s sentences", len(frame), split)
    return frame


# -------------------------------------------------------------- 2. VALIDATE
def validate(frame: pd.DataFrame) -> dict:
    """Check that every sentence has one valid tag per token."""
    lengths_match = frame.apply(lambda row: len(row["tokens"]) == len(row["fine_ner_tags"]), axis=1)
    tags_valid = frame["fine_ner_tags"].map(lambda tags: all(0 <= int(tag) < len(FINE_LABELS) for tag in tags))
    texts = frame["tokens"].map(" ".join)
    report = {
        "sentences": int(len(frame)),
        "tokens_and_tags_differ": int((~lengths_match).sum()),
        "unknown_tags": int((~tags_valid).sum()),
        "empty_sentences": int((frame["tokens"].map(len) == 0).sum()),
        "duplicate_sentences": int(texts.duplicated().sum()),
    }
    if report["tokens_and_tags_differ"] or report["unknown_tags"]:
        raise DataError(f"Few-NERD data does not look as expected: {report}")
    return report


# ------------------------------------------------------- 3-5. FILTER, MAP, TEXT
def tag_runs(tags) -> list[tuple[int, int, str]]:
    """Group neighbouring tokens with the same tag: (first token, end token, fine label).

    Few-NERD uses the IO scheme, so two neighbouring names of the same type
    cannot be told apart; they become one item, as in the dataset itself.
    """
    runs, start = [], 0
    for index in range(1, len(tags) + 1):
        if index == len(tags) or tags[index] != tags[start]:
            if tags[start] != 0:
                runs.append((start, index, FINE_LABELS[int(tags[start])]))
            start = index
    return runs


def is_demonym(words: list[str], demonyms: set[str]) -> bool:
    """A one-word "place" that is really an adjective: "American", "Saudi", "Lebanese"."""
    text = " ".join(words)
    return text in demonyms or (len(words) == 1 and text.lower().endswith(DEMONYM_ENDINGS))


def build_text(tokens) -> tuple[str, list[tuple[int, int]]]:
    """Join the tokens into normal-looking text and return each token's character span.

    ``New York , USA`` becomes ``New York, USA``; the quote tokens `` and '' become ".
    """
    text, spans, previous = "", [], ""
    quote_open = False  # a plain " token opens and closes quotes in turn
    for token in tokens:
        if token in ('"', "``", "''"):
            # The dataset is not consistent (`` is sometimes a closing quote),
            # so quotes simply alternate: open, close, open, ...
            token = "''" if quote_open else "``"
            quote_open = not quote_open
        attaches = token in NO_SPACE_BEFORE or (token == "s" and previous == "'")
        if text and not attaches and previous not in NO_SPACE_AFTER:
            text += " "
        shown = '"' if token in ("``", "''") else token
        spans.append((len(text), len(text) + len(shown)))
        text += shown
        previous = token
    return text, spans


def trim_span(text: str, start: int, end: int) -> tuple[int, int]:
    """Remove a possessive ("Bremen's" -> "Bremen") and edge punctuation from a name."""
    for ending in ("'s", "'"):
        if text[start:end].endswith(ending) and end - len(ending) > start:
            end -= len(ending)
    while end > start and text[end - 1] in ",.;:\"()":
        end -= 1
    while start < end and text[start] in "\"(":
        start += 1
    return start, end


def convert_sentence(tokens, tags, settings: dict) -> dict | None:
    """Turn one Few-NERD sentence into a PrivacyLens document, or None if it is left out."""
    runs = tag_runs(tags)
    if any(label in settings["exclude_types"] for _, _, label in runs):
        return None
    tokens = [str(token) for token in tokens]
    if "&" in tokens:  # the dataset contains HTML leftovers such as "& amp ;"
        return None
    text, spans = build_text(tokens)
    demonyms = set(settings["demonyms"])
    entities = []
    for first, end, label in runs:
        if label in settings["org_types"]:
            category = "ORG"
        elif label in settings["location_types"] and not is_demonym(tokens[first:end], demonyms):
            category = "LOCATION"
        else:
            continue
        start, stop = trim_span(text, spans[first][0], spans[end - 1][1])
        if stop > start:
            entities.append({"start": start, "end": stop, "label": category})
    return {"text": text, "entities": entities, "fine_labels": sorted({label for _, _, label in runs})}


def convert_split(frame: pd.DataFrame, split: str, settings: dict, held_out_texts: set[str] = frozenset()) -> tuple[list[dict], Counter]:
    """Convert every sentence of one split; count why sentences were left out.

    Repeated sentences are kept once, and sentences in ``held_out_texts``
    (the validation and test sentences) are never used for training.
    """
    documents, reasons, seen = [], Counter(), set()
    for sentence_id, tokens, tags in zip(frame["id"], frame["tokens"], frame["fine_ner_tags"]):
        labels = {label for _, _, label in tag_runs(tags)}
        if any(label.startswith("person-") for label in labels):
            reasons["contains_a_person"] += 1
            continue
        document = convert_sentence(tokens, tags, settings)
        if document is None:
            reasons["excluded_organisation_type_or_html"] += 1
            continue
        if document["text"] in seen:
            reasons["duplicate_sentence"] += 1
            continue
        if document["text"] in held_out_texts:
            reasons["already_in_an_earlier_split"] += 1
            continue
        seen.add(document["text"])
        document.update(
            uid=f"fewnerd-{split}-{sentence_id}",
            domain="Wikipedia",
            document_type="sentence",
            document_format="unstructured",
            locale="intl",
            regex_entities=[],
        )
        documents.append(document)
    return documents, reasons


# ------------------------------------------------------------- 6. SAMPLE
def sample(documents: list[dict], size: int, share_with_org: float | None, seed: int) -> list[dict]:
    """Draw a reproducible sample; for training, most sentences contain an organisation."""
    rng = random.Random(seed)
    if share_with_org is None:
        return rng.sample(documents, min(size, len(documents)))
    with_org = [d for d in documents if any(e["label"] == "ORG" for e in d["entities"])]
    without_org = [d for d in documents if not any(e["label"] == "ORG" for e in d["entities"])]
    wanted_with_org = min(int(size * share_with_org), len(with_org))
    chosen = rng.sample(with_org, wanted_with_org) + rng.sample(without_org, min(size - wanted_with_org, len(without_org)))
    rng.shuffle(chosen)
    return chosen


# --------------------------------------------------------- 7-8. EXPORT, SUMMARY
COLUMNS = ("uid", "domain", "document_type", "document_format", "locale", "text", "entities", "regex_entities")


def export(documents: list[dict], name: str, config: dict) -> Path:
    path = resolve_path(config["data"]["processed_dir"]) / name
    with open(path, "w", encoding="utf-8") as file:
        for document in documents:
            file.write(json.dumps({key: document[key] for key in COLUMNS}, ensure_ascii=False) + "\n")
    logger.info("Exported %d documents to %s", len(documents), path)
    return path


def describe(documents: list[dict], org_types: list[str]) -> dict:
    """Counts used in the summary and in docs/DATASETS.md."""
    labels = Counter(e["label"] for d in documents for e in d["entities"])
    fine = Counter(label for d in documents for label in d["fine_labels"] if label in org_types)
    return {
        "documents": len(documents),
        "entities": dict(labels),
        "documents_with_org": sum(any(e["label"] == "ORG" for e in d["entities"]) for d in documents),
        "average_characters": round(sum(len(d["text"]) for d in documents) / max(len(documents), 1), 1),
        "sentences_per_organisation_type": dict(fine.most_common()),
    }


def run_pipeline(config: dict, extra_train_sizes: tuple[int, ...] = ()) -> dict:
    """Prepare train / validation / test files and save ``reports/metrics/fewnerd_summary.json``.

    ``extra_train_sizes`` also writes larger or smaller training samples for
    experiments, named ``fewnerd_train_<size>.jsonl``.
    """
    settings = config["fewnerd"]
    sizes = {"train": settings["train_documents"], "validation": settings["validation_documents"], "test": settings["test_documents"]}
    summary: dict = {"source": "DFKI-SLT/few-nerd (supervised configuration)", "licence": "CC BY-SA 4.0", "splits": {}}
    held_out_texts: set[str] = set()
    # Test first, then validation, then train: a sentence that is in an earlier
    # split is never used in a later one (the dataset's own files share some sentences).
    for split in ("test", "validation", "train"):
        offset = SPLITS.index(split)
        frame = load_split(split, config)                                   # 1. Load
        validation_report = validate(frame)                                 # 2. Validate
        documents, reasons = convert_split(frame, split, settings, held_out_texts)  # 3-5. Filter, map, text
        held_out_texts.update(document["text"] for document in documents)
        share = settings["share_with_org"] if split == "train" else None
        seed = settings["seed"] + offset
        chosen = sample(documents, sizes[split], share, seed)               # 6. Sample
        export(chosen, f"fewnerd_{split}.jsonl", config)                    # 7. Export
        summary["splits"][split] = {
            "validation": validation_report,
            "left_out": dict(reasons),
            "usable": describe(documents, settings["org_types"]),
            "sample": describe(chosen, settings["org_types"]),
        }
        if split == "train":
            for size in extra_train_sizes:
                extra = sample(documents, size, share, seed)
                export(extra, f"fewnerd_train_{size}.jsonl", config)
                summary["splits"][f"train_{size}"] = {"sample": describe(extra, settings["org_types"])}
    metrics_dir = resolve_path(config["evaluation"]["metrics_dir"])
    with open(metrics_dir / "fewnerd_summary.json", "w", encoding="utf-8") as file:   # 8. Summary
        json.dump(summary, file, indent=2)
    return summary
