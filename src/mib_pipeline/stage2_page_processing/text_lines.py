from __future__ import annotations

from mib_pipeline.models import TextItem, TextLine


def build_text_lines(items: tuple[TextItem, ...]) -> tuple[TextLine, ...]:
    # PyMuPDF's own (block_no, line_no) clustering is a reliable way to group
    # spans into visual lines -- keep it for grouping. But don't trust
    # block/line/span *ordering* to match top-to-bottom, left-to-right
    # reading order: this challenge deliberately scrambles layout, and the
    # content stream order is not guaranteed to match visual order.
    grouped: dict[tuple[int, int], list[TextItem]] = {}
    for item in items:
        grouped.setdefault((item.block_no, item.line_no), []).append(item)

    lines: list[TextLine] = []
    for line_items in grouped.values():
        # Left-to-right within a line, by actual x position.
        ordered_items = tuple(sorted(line_items, key=lambda i: i.x0))
        text = " ".join(i.text.strip() for i in ordered_items if i.text.strip())
        if not text:
            continue
        lines.append(TextLine(text=text, items=ordered_items, usable=True))

    # Top-to-bottom across the page, by each line's minimum y position.
    return tuple(sorted(lines, key=lambda line: min(i.y0 for i in line.items)))