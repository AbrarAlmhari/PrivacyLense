"""Tests for the extra Nemotron-PII training documents (scripts/10_prepare_nemotron_extra.py)."""

import json

import pytest

from src.config import load_config, resolve_path

FOLDER = resolve_path(load_config()["data"]["processed_dir"])


def uids(name):
    with open(FOLDER / name, encoding="utf-8") as file:
        return [json.loads(line)["uid"] for line in file if line.strip()]


@pytest.fixture(scope="module")
def extra():
    if not (FOLDER / "nemotron_extra_train.jsonl").exists():
        pytest.skip("extra Nemotron-PII file not prepared")
    return uids("nemotron_extra_train.jsonl")


def test_extra_documents_share_no_uid_with_the_normal_splits(extra):
    for split in ("train.jsonl", "validation.jsonl", "test.jsonl"):
        assert not set(extra) & set(uids(split)), split


def test_one_version_per_document(extra):
    assert len(extra) == len(set(extra))
