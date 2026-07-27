from __future__ import annotations

from mib_pipeline.models import (
    FieldItem,
    PageType,
    ReadText,
)

from .field_matcher import match_fields
from .normalizers import normalize_value


def extract_fields(
    page_number: int,
    page_type: PageType,
    text_items: tuple[ReadText, ...],
) -> tuple[FieldItem, ...]:

    matched = match_fields(text_items)

    results: list[FieldItem] = []

    for field, item in matched.items():
        results.append(
            FieldItem(
                field=field,
                value=normalize_value(
                    field,
                    item.text,
                ),
                page_number=page_number,
                page_type=page_type,
                source=item.source,
                confidence=item.confidence,
            )
        )

    return tuple(results)