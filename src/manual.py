"""Items the user adds by hand: text the rules and the AI model did not find.

The app asks the user to review the result and stay responsible for the final
check, so the user must also be able to hide something the scan missed. This
module turns a typed piece of text into ordinary ``Detection`` objects (source
``"manual"``), so every other module (redaction, PDF verification, risk score,
summary) treats them exactly like detected items.
"""

from __future__ import annotations

import re

from src.schemas import ALL_CATEGORIES, MANUAL_CATEGORIES, Detection

MIN_LENGTH = 2
MAX_LENGTH = 200


class ManualItemError(ValueError):
    """The typed text cannot be added (too short, too long, not found, ...)."""


def find_manual_detections(
    text: str,
    query: str,
    category: str,
    existing: list[Detection],
) -> list[Detection]:
    """Return one new detection for every occurrence of ``query`` in ``text``.

    Matching ignores upper/lower case, and any run of whitespace in ``query``
    matches any run of whitespace in the text (PDF text often breaks a phrase
    across lines). Occurrences that overlap an item that is already in
    ``existing`` are skipped: that text is already covered, and overlapping
    items would make the text redaction ambiguous.

    Raises:
        ManualItemError: with a message for the user when nothing can be added.
    """
    words = query.split()
    cleaned = " ".join(words)
    if len(cleaned) < MIN_LENGTH:
        raise ManualItemError(f"Type at least {MIN_LENGTH} characters.")
    if len(cleaned) > MAX_LENGTH:
        raise ManualItemError(f"Type at most {MAX_LENGTH} characters; add a long passage in parts.")
    if category not in ALL_CATEGORIES + MANUAL_CATEGORIES:
        raise ManualItemError(f"Unknown category: {category}")

    pattern = re.compile(r"\s+".join(re.escape(word) for word in words), re.IGNORECASE)
    matches = list(pattern.finditer(text))
    if not matches:
        raise ManualItemError(f'"{cleaned}" does not appear in this document. Check the spelling, or copy it from the preview.')

    taken = [(d.start, d.end) for d in existing]
    # One more than the highest number in use: counting the items would reuse a
    # number after the user removes an item they added.
    next_number = 1 + max((int(d.id[2:]) for d in existing if d.source == "manual" and d.id[2:].isdigit()), default=0)
    added: list[Detection] = []
    for match in matches:
        start, end = match.span()
        if any(start < taken_end and taken_start < end for taken_start, taken_end in taken):
            continue
        added.append(
            Detection(
                id=f"m-{next_number:04d}",
                category=category,
                text=match.group(0),
                start=start,
                end=end,
                source="manual",
                raw_label="added by the user",
            )
        )
        taken.append((start, end))
        next_number += 1

    if not added:
        raise ManualItemError(f'"{cleaned}" is already covered by items that were found.')
    return added
