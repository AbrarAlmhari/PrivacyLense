"""Tests for the AddressTable pipeline (src/addresstable.py)."""

import json

import pytest

from src.addresstable import (
    FIRST_NAMES,
    TEMPLATES,
    choose_values,
    deduplicate,
    filter_records,
    is_organisation_name,
    render,
    split_names,
)
from src.config import load_config, resolve_path
from src.synthetic_data import FIRST_NAMES as TEST_FIRST_NAMES


def record(name, country="us", record_id="1", **dirty):
    clean = {"name": name, "house_number": "12", "road": "Main Street", "postcode": "12345",
             "locality": "Springfield", "region": "Illinois", "country": "United States"}
    return {"id": record_id, "poi": "Hospital", "country_code": country, "clean": clean,
            "dirty": {**{key: "" for key in clean}, **dirty}}


def test_organisation_names_are_recognised():
    assert is_organisation_name("Springfield General Hospital")
    assert is_organisation_name("University of Somewhere")
    assert not is_organisation_name("Roger Lee")              # a person
    assert not is_organisation_name("Claire Scully, Esq. L.L.C.")  # a person's firm
    assert not is_organisation_name("White Plains")           # a place
    assert not is_organisation_name("Lawson Street Cafe")     # "law" must be a whole word


def test_filter_keeps_only_complete_records_from_chosen_countries():
    kept, dropped = filter_records(
        [record("A Hospital"), record("B Hospital", country="fr"), record("Roger Lee"), {**record("C Hospital"), "clean": {**record("C Hospital")["clean"], "road": "Main St;Oak St"}}],
        ["us"],
    )
    assert [r["clean"]["name"] for r in kept] == ["A Hospital"]
    assert dropped == {"other country": 1, "name is not clearly an organisation": 1, "incomplete or several values": 1}


def test_repeated_names_are_kept_once_and_splits_do_not_share_names():
    records = [record(f"Hospital {i}", record_id=str(i)) for i in range(50)] + [record("hospital 1!", record_id="x")]
    unique = deduplicate(records)
    assert len(unique) == 50
    parts = split_names(unique, {"validation": 0.1, "test": 0.2}, seed=1)
    names = [{r["clean"]["name"] for r in parts[split]} for split in ("train", "validation", "test")]
    assert sum(len(n) for n in names) == 50 and not (names[0] & names[1] or names[0] & names[2] or names[1] & names[2])


def test_dirty_spelling_is_used_unless_it_is_broken():
    values = choose_values(record("A Hospital", house_number="12", road="Main St."), use_dirty=True)
    assert values["ADDR"] == "12 Main St."
    broken = choose_values(record("A Hospital", house_number="12", road="12 Main St, Springfield"), use_dirty=True)
    assert broken["ADDR"] == "12 Main Street"


def test_render_labels_exact_spans_and_drops_empty_values():
    text, entities = render("To {ORG}, {ADDR}, {CITY}, {REGION} {POSTCODE}.", {
        "ORG": "A Hospital", "ADDR": "12 Main St", "CITY": "Springfield", "REGION": "IL", "POSTCODE": ""})
    assert text == "To A Hospital, 12 Main St, Springfield, IL."
    assert [(text[e["start"]:e["end"]], e["label"]) for e in entities] == [
        ("A Hospital", "ORG"), ("12 Main St", "ADDRESS"), ("Springfield", "LOCATION"), ("IL", "LOCATION")]


def test_templates_are_split_and_person_names_differ_from_the_test_documents():
    assert len(TEMPLATES["train"]) == 16 and len(TEMPLATES["validation"]) == 3 and len(TEMPLATES["test"]) == 5
    all_templates = TEMPLATES["train"] + TEMPLATES["validation"] + TEMPLATES["test"]
    assert len(set(all_templates)) == len(all_templates)
    assert not set(FIRST_NAMES) & set(TEST_FIRST_NAMES)


@pytest.mark.parametrize("split", ["train", "validation", "test"])
def test_prepared_files_have_exact_labels_and_unseen_test_names(split):
    folder = resolve_path(load_config()["data"]["processed_dir"])
    path = folder / f"addresstable_{split}.jsonl"
    if not path.exists():
        pytest.skip("AddressTable files not prepared")
    documents = [json.loads(line) for line in open(path, encoding="utf-8")]
    for document in documents:
        for entity in document["entities"]:
            value = document["text"][entity["start"]:entity["end"]]
            assert value == value.strip() and value
    if split != "train":
        train = [json.loads(line) for line in open(folder / "addresstable_train.jsonl", encoding="utf-8")]
        org = lambda docs: {d["text"][e["start"]:e["end"]] for d in docs for e in d["entities"] if e["label"] == "ORG"}
        assert not org(documents) & org(train)
