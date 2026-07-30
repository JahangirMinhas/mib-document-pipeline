from __future__ import annotations

import difflib

from mib_pipeline.models import PageType

PAGE_TYPE_HEADERS = {
    PageType.FEE_RECEIPT: "MIB FEE RECEIPT",
    PageType.REGISTRY: "PLANETARY REGISTRY EXTRACT",
    PageType.INTAKE: "FORM I-8090",
    PageType.BIOMETRIC: "FORM B-13",
    PageType.SPONSOR_ATTESTATION: "SPONSOR ATTESTATION",
    PageType.ADJUDICATOR_NOTE: "MANUAL ADJUDICATOR NOTE",
}

FUZZY_THRESHOLD = 0.75


def classify_page(text: str) -> PageType:
    text_upper = text.upper()

    # Fast path: exact match, works whenever text extraction is clean.
    for page_type, header in PAGE_TYPE_HEADERS.items():
        if header in text_upper:
            return page_type

    # Fallback: fuzzy-match just the first line against known headers, to
    # survive minor corruption (missing/swapped letters) without risking a
    # false match against unrelated body text further down the page.
    lines = text_upper.splitlines()
    first_line = lines[0] if lines else ""
    if first_line:
        best_type, best_score = None, 0.0
        for page_type, header in PAGE_TYPE_HEADERS.items():
            score = difflib.SequenceMatcher(None, first_line, header).ratio()
            if score > best_score:
                best_type, best_score = page_type, score
        if best_score >= FUZZY_THRESHOLD:
            return best_type

    return PageType.UNKNOWN