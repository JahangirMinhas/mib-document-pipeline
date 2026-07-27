from __future__ import annotations

from mib_pipeline.models import TextItem, TextLine


def build_text_lines(
    items: tuple[TextItem, ...],
) -> tuple[TextLine, ...]:
    grouped: dict[tuple[int, int], list[TextItem]] = {}

    for item in items:
        key = (item.block_no, item.line_no)
        grouped.setdefault(key, []).append(item)

    lines: list[TextLine] = []

    for key in sorted(grouped):
        line_items = sorted(
            grouped[key],
            key=lambda item: item.word_no,
        )

        text = " ".join(
            item.text.strip()
            for item in line_items
            if item.text.strip()
        )

        if not text:
            continue

        lines.append(
            TextLine(
                text=text,
                items=tuple(line_items),
                usable=True,
            )
        )

    return tuple(lines)