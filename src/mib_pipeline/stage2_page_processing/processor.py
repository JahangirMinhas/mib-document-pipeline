from __future__ import annotations

from mib_pipeline.models import PageData, PageResult

from .page_classifier import classify_page
from .page_router import choose_route
from .text_filter import filter_text_lines, get_usable_text
from .text_lines import build_text_lines


def process_page(page: PageData) -> PageResult:
    # Reconstruct spans into visual lines, ordered by actual position.
    text_lines = build_text_lines(page.text_items)

    # Mark lines unusable if off-page, hidden-colored, or keyword-suspicious.
    text_lines = filter_text_lines(text_lines)

    # Only usable text participates in classification, so an injected line
    # can't spoof the page type.
    usable_text = get_usable_text(text_lines)
    page_type = classify_page(usable_text)

    route = choose_route(page=page, page_type=page_type, text_lines=text_lines)

    return PageResult(
        page_number=page.page_number,
        page_type=page_type,
        route=route,
        text_lines=text_lines,
    )