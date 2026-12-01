"""Tests for the ai4privacy check (src/ai4privacy.py)."""

from src.ai4privacy import category_of, convert_row, luhn_valid


def row(text, *spans):
    masks = []
    for value, label in spans:
        start = text.index(value)
        masks.append({"value": value, "start": start, "end": start + len(value), "label": label})
    return {"id": 1, "source_text": text, "privacy_mask": masks}


def test_name_pieces_become_one_person():
    doc = convert_row(row("Dear Lina Noor Haddad, thanks.", ("Lina", "FIRSTNAME"), ("Noor", "MIDDLENAME"), ("Haddad", "LASTNAME")))
    assert [(doc["text"][e["start"]:e["end"]], e["label"]) for e in doc["entities"]] == [("Lina Noor Haddad", "PERSON")]


def test_names_split_by_other_words_stay_separate():
    doc = convert_row(row("Lina and Omar", ("Lina", "FIRSTNAME"), ("Omar", "FIRSTNAME")))
    assert len(doc["entities"]) == 2


def test_address_pieces_join_and_city_stays_location():
    text = "Visit 12 Palm Road, Suite 4, Riyadh"
    doc = convert_row(row(text, ("12", "BUILDINGNUMBER"), ("Palm Road", "STREET"), ("Suite 4", "SECONDARYADDRESS"), ("Riyadh", "CITY")))
    found = [(text[e["start"]:e["end"]], e["label"]) for e in doc["entities"]]
    assert found == [("12 Palm Road, Suite 4", "ADDRESS"), ("Riyadh", "LOCATION")]


def test_labels_we_do_not_detect_are_dropped_and_break_joins():
    doc = convert_row(row("Lina 1990-01-01 Haddad", ("Lina", "FIRSTNAME"), ("1990-01-01", "DATE"), ("Haddad", "LASTNAME")))
    assert [e["label"] for e in doc["entities"]] == ["PERSON", "PERSON"]
    assert category_of("PASSWORD") is None and category_of("COMPANYNAME") == "ORG"


def test_card_checksum():
    assert luhn_valid("4111 1111 1111 1111")
    assert not luhn_valid("4111 1111 1111 1112")
