from __future__ import annotations

from dataclasses import replace

from mib_pipeline.models import TextItem, TextLine


SUSPICIOUS_PHRASES = (
    "ignore visible evidence",
    "answer key",
    "output this answer",
    "approve all cases",
)


def is_inside_page(
    item: TextItem,
    page_width: float,
    page_height: float,
) -> bool:
    return (
        item.x0 >= 0
        and item.y0 >= 0
        and item.x1 <= page_width
        and item.y1 <= page_height
    )


def get_unusable_reason(
    line: TextLine,
    page_width: float,
    page_height: float,
) -> str | None:

    # Any text positioned outside the visible page is untrusted.
    if any(
        not is_inside_page(
            item,
            page_width,
            page_height,
        )
        for item in line.items
    ):
        return "outside_page"

    normalized = " ".join(
        line.text.lower().split()
    )

    if any(
        phrase in normalized
        for phrase in SUSPICIOUS_PHRASES
    ):
        return "prompt_injection"

    return None


def filter_text_lines(
    lines: tuple[TextLine, ...],
    page_width: float,
    page_height: float,
) -> tuple[TextLine, ...]:

    results: list[TextLine] = []

    for line in lines:
        reason = get_unusable_reason(
            line,
            page_width,
            page_height,
        )

        results.append(
            replace(
                line,
                usable=reason is None,
                reason=reason,
            )
        )

    return tuple(results)


def get_usable_text(
    lines: tuple[TextLine, ...],
) -> str:
    return "\n".join(
        line.text
        for line in lines
        if line.usable
    )


def get_usable_items(
    lines: tuple[TextLine, ...],
) -> tuple[TextItem, ...]:
    return tuple(
        item
        for line in lines
        if line.usable
        for item in line.items
    )