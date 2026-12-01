"""Tests for the Few-NERD pipeline (src/fewnerd.py)."""

import json

import pytest

from src.config import load_config, resolve_path
from src.fewnerd import FINE_LABELS, build_text, convert_sentence, is_demonym, tag_runs, trim_span

SETTINGS = load_config()["fewnerd"]
TAG = {label: index for index, label in enumerate(FINE_LABELS)}


def tags(*labels):
    return [TAG[label] for label in labels]


def test_label_list_has_the_67_dataset_labels():
    assert len(FINE_LABELS) == 67
    assert FINE_LABELS[8] == "building-hospital"
    assert FINE_LABELS[21] == "location-GPE"
    assert FINE_LABELS[28] == "organization-company"


def test_text_is_rebuilt_with_normal_spacing_and_correct_offsets():
    tokens = ["He", "joined", "``", "Acme", "Corp", "''", "(", "Riyadh", ")", ",", "did", "n't", "he", "?"]
    text, spans = build_text(tokens)
    assert text == 'He joined "Acme Corp" (Riyadh), didn\'t he?'
    for token, (start, end) in zip(tokens, spans):
        assert text[start:end] == {"``": '"', "''": '"'}.get(token, token)


def test_plain_quote_tokens_open_and_close():
    text, _ = build_text(['"', "Notting", "Hill", '"', "was", "95th"])
    assert text == '"Notting Hill" was 95th'


def test_mixed_quote_styles_are_spaced_correctly():
    text, _ = build_text(["``", "Notting", "Hill", '"', "was", "95th"])
    assert text == '"Notting Hill" was 95th'


def test_possessive_is_not_part_of_the_name():
    text = "Bremen's revenue"
    assert trim_span(text, 0, 8) == (0, 6)


def test_runs_follow_the_io_scheme():
    assert tag_runs(tags("O", "organization-company", "organization-company", "O", "location-GPE")) == [
        (1, 3, "organization-company"),
        (4, 5, "location-GPE"),
    ]


def test_mapping_to_privacylens_categories():
    tokens = ["Staff", "of", "King", "Fahd", "Hospital", "and", "Yale", "University", "in", "Dammam"]
    labels = ["O", "O", "building-hospital", "building-hospital", "building-hospital", "O",
              "organization-education", "organization-education", "O", "location-GPE"]
    document = convert_sentence(tokens, tags(*labels), SETTINGS)
    found = [(e["label"], document["text"][e["start"] : e["end"]]) for e in document["entities"]]
    assert found == [("ORG", "King Fahd Hospital"), ("ORG", "Yale University"), ("LOCATION", "Dammam")]


def test_nationality_adjectives_are_not_places():
    assert is_demonym(["American"], set(SETTINGS["demonyms"]))
    assert is_demonym(["Lebanese"], set())
    assert not is_demonym(["Japan"], set(SETTINGS["demonyms"]))
    document = convert_sentence(["The", "Saudi", "company"], tags("O", "location-GPE", "O"), SETTINGS)
    assert document["entities"] == []


@pytest.mark.parametrize("label", ["person-politician", "organization-sportsteam", "organization-religion"])
def test_sentences_with_people_or_unwanted_types_are_left_out(label):
    assert convert_sentence(["X", "Y"], tags(label, "O"), SETTINGS) is None


PROCESSED = resolve_path(load_config()["data"]["processed_dir"])


@pytest.mark.skipif(not (PROCESSED / "fewnerd_test.jsonl").exists(), reason="Run scripts/07_prepare_fewnerd.py first")
def test_prepared_files_do_not_share_sentences():
    def texts(name):
        with open(PROCESSED / name, encoding="utf-8") as file:
            return {json.loads(line)["text"] for line in file}

    train, validation, test = texts("fewnerd_train.jsonl"), texts("fewnerd_validation.jsonl"), texts("fewnerd_test.jsonl")
    assert not train & validation and not train & test and not validation & test
