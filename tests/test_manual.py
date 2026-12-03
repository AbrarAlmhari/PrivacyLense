"""Tests for items the user adds by hand (src/manual.py)."""

import pytest

from src.manual import ManualItemError, find_manual_detections
from src.redactor import redact
from src.schemas import Detection

TEXT = "Graduated 23 October 2026.\nAlso graduated 23\nOctober 2026 in Riyadh."


def test_finds_every_occurrence_ignoring_case_and_line_breaks():
    added = find_manual_detections(TEXT, "23 october 2026", "ID_LIKE", [])
    assert [TEXT[d.start : d.end] for d in added] == ["23 October 2026", "23\nOctober 2026"]
    assert all(d.source == "manual" and d.category == "ID_LIKE" for d in added)
    assert [d.id for d in added] == ["m-0001", "m-0002"]


def test_skips_text_already_covered_and_numbers_after_existing_manual_items():
    riyadh = TEXT.index("Riyadh")
    existing = [
        Detection("n-0001", "LOCATION", "Riyadh", riyadh, riyadh + 6, "ner", 0.99),
        Detection("m-0001", "PERSON", "Graduated", 0, 9, "manual"),
    ]
    added = find_manual_detections(TEXT, "graduated", "PERSON", existing)
    assert [d.id for d in added] == ["m-0002"]  # the first one overlaps m-0001
    with pytest.raises(ManualItemError, match="already covered"):
        find_manual_detections(TEXT, "riyadh", "LOCATION", existing)


@pytest.mark.parametrize("query, message", [("", "at least"), ("x" * 201, "at most"), ("Jeddah", "does not appear")])
def test_rejects_unusable_text_with_a_clear_message(query, message):
    with pytest.raises(ManualItemError, match=message):
        find_manual_detections(TEXT, query, "LOCATION", [])


def test_manual_item_is_removed_from_a_pdf_and_passes_verification():
    from src.config import load_config, resolve_path
    from src.file_processor import load_input
    from src.pipeline import scan
    from src.redactor import redact_pdf, verify_pdf_redaction

    config = load_config()
    path = resolve_path("data/samples/sample_cv.pdf")
    load_result = load_input(file=path.read_bytes(), file_name=path.name, config=config)
    result = scan(load_result, config, use_ner=False)
    added = find_manual_detections(load_result.canonical_text, "23 October 2026", "ID_LIKE", result.detections)
    detections = result.detections + added
    selected = {d.id for d in added}
    pdf_bytes = redact_pdf(load_result, detections, selected)
    assert verify_pdf_redaction(pdf_bytes, load_result, detections, selected)["passed"]


def test_manual_items_are_redacted_like_detected_ones():
    added = find_manual_detections(TEXT, "23 October 2026", "ID_LIKE", [])
    sanitized = redact(TEXT, added, {d.id for d in added})
    assert "2026" not in sanitized
    assert sanitized.count("[REDACTED-ID_LIKE]") == 2


def test_other_category_is_accepted_and_redacted_without_changing_the_risk_score():
    from src.config import load_config
    from src.risk_analyzer import score

    added = find_manual_detections(TEXT, "23 October 2026", "OTHER", [])
    assert all(d.category == "OTHER" for d in added)
    assert redact(TEXT, added, {d.id for d in added}).startswith("Graduated [REDACTED-OTHER].")
    # "Other" has no risk weight: hiding a date must not raise or lower the score.
    assert score(added, load_config()).score == 0


def test_unknown_category_is_rejected():
    with pytest.raises(ManualItemError, match="Unknown category"):
        find_manual_detections(TEXT, "Riyadh", "DATE", [])


def test_numbers_are_not_reused_after_an_added_item_is_removed():
    # m-0001 was added and then removed by the user; m-0002 is still there.
    existing = [Detection("m-0002", "OTHER", "Riyadh", TEXT.index("Riyadh"), TEXT.index("Riyadh") + 6, "manual")]
    added = find_manual_detections(TEXT, "graduated", "OTHER", existing)
    assert [d.id for d in added] == ["m-0003", "m-0004"]
