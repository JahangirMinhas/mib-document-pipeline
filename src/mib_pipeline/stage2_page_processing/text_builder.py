from __future__ import annotations

from mib_pipeline.models import TextItem


def group_text_items_by_line(
    items: tuple[TextItem, ...],
) -> dict[tuple[int, int], list[TextItem]]:
    lines: dict[tuple[int, int], list[TextItem]] = {}

    for item in items:
        key = (item.block_no, item.line_no)
        lines.setdefault(key, []).append(item)

    for line_items in lines.values():
        line_items.sort(key=lambda item: item.word_no)

    return lines


def build_line_text(
    items: list[TextItem],
) -> str:
    return " ".join(
        item.text.strip()
        for item in items
        if item.text.strip()
    )


def build_page_text(
    lines: tuple,
) -> str:
    return "\n".join(
        line.text
        for line in lines
        if line.usable and line.text.strip()
    )