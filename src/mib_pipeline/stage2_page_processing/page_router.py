from __future__ import annotations

from mib_pipeline.models import (
    PageData,
    PageType,
    ProcessingRoute,
    TextLine,
)


def choose_route(
    page: PageData,
    page_type: PageType,
    text_lines: tuple[TextLine, ...],
) -> ProcessingRoute:

    usable_lines = tuple(
        line
        for line in text_lines
        if line.usable
    )

    unusable_lines = tuple(
        line
        for line in text_lines
        if not line.usable
    )

    # No usable native content.
    if not usable_lines:
        return ProcessingRoute.OCR

    # Some native content is trustworthy, but some was rejected.
    if unusable_lines:
        return ProcessingRoute.HYBRID

    # These pages may contain important visible evidence.
    if page_type in {
        PageType.BIOMETRIC,
        PageType.ADJUDICATOR_NOTE,
    }:
        return ProcessingRoute.HYBRID

    # We could not determine what the page is.
    if page_type == PageType.UNKNOWN:
        return ProcessingRoute.HYBRID

    return ProcessingRoute.NATIVE