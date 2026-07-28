from __future__ import annotations

import re

from mib_pipeline.models import OCRTextItem


CASE_PATTERN = re.compile(
    r"\bMIB[-\s]?[A-Z0-9]{4,8}\b",
    re.IGNORECASE,
)

SPONSOR_PATTERN = re.compile(
    r"\bSPN[-\s]?[A-Z0-9]{3,6}\b",
    re.IGNORECASE,
)

DATE_PATTERN = re.compile(
    r"\b20\d{2}[-/]\d{2}[-/]\d{2}\b"
)

VISA_PATTERN = re.compile(
    r"\b(?:XW[-\s]?[12]|DIP[-\s]?1|MED[-\s]?3|TRANSIT[-\s]?7)\b",
    re.IGNORECASE,
)


DOCUMENT_TERMS = {
    "case",
    "applicant",
    "species",
    "home",
    "world",
    "visa",
    "sponsor",
    "arrival",
    "purpose",
    "fee",
    "receipt",
    "registry",
    "biometric",
    "adjudicator",
    "manual",
    "note",
    "status",
}


def _meaningful(
    text: str,
) -> bool:
    text = text.strip()

    if len(text) < 2:
        return False

    alnum = sum(
        character.isalnum()
        for character in text
    )

    return (
        alnum / max(len(text), 1)
        >= 0.45
    )


def score_ocr(
    items: tuple[OCRTextItem, ...],
) -> float:
    if not items:
        return 0.0

    useful = [
        item
        for item in items
        if _meaningful(item.text)
    ]

    if not useful:
        return 0.0

    text = " ".join(
        item.text
        for item in useful
    )

    lowered = text.lower()

    avg_confidence = sum(
        item.confidence
        for item in useful
    ) / len(useful)

    good_confidence_ratio = sum(
        item.confidence >= 0.60
        for item in useful
    ) / len(useful)

    term_hits = sum(
        term in lowered
        for term in DOCUMENT_TERMS
    )

    structure_hits = sum(
        (
            bool(CASE_PATTERN.search(text)),
            bool(SPONSOR_PATTERN.search(text)),
            bool(DATE_PATTERN.search(text)),
            bool(VISA_PATTERN.search(text)),
        )
    )

    token_score = min(
        len(useful) / 25.0,
        1.0,
    )

    term_score = min(
        term_hits / 5.0,
        1.0,
    )

    structure_score = min(
        structure_hits / 2.0,
        1.0,
    )

    return (
        0.25 * avg_confidence
        + 0.20 * good_confidence_ratio
        + 0.15 * token_score
        + 0.20 * term_score
        + 0.20 * structure_score
    )