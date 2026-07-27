from __future__ import annotations

from mib_pipeline.models import ReadText

from .field_labels import (
    get_field_for_label,
    is_field_label,
)
from .normalizers import normalize_value
from .validators import is_valid_value


ROW_TOLERANCE = 8.0
MAX_HORIZONTAL_DISTANCE = 300.0
MAX_VERTICAL_DISTANCE = 60.0


def vertical_center(item: ReadText) -> float:
    return (item.y0 + item.y1) / 2


def same_row(
    first: ReadText,
    second: ReadText,
) -> bool:
    return abs(
        vertical_center(first)
        - vertical_center(second)
    ) <= ROW_TOLERANCE


def right_side_candidates(
    label: ReadText,
    items: tuple[ReadText, ...],
) -> list[tuple[float, ReadText]]:
    candidates: list[tuple[float, ReadText]] = []

    for item in items:
        if item == label:
            continue

        if is_field_label(item.text):
            continue

        if not same_row(label, item):
            continue

        if item.x0 < label.x1:
            continue

        distance = item.x0 - label.x1

        if distance > MAX_HORIZONTAL_DISTANCE:
            continue

        candidates.append((distance, item))

    return sorted(
        candidates,
        key=lambda candidate: candidate[0],
    )


def below_candidates(
    label: ReadText,
    items: tuple[ReadText, ...],
) -> list[tuple[float, ReadText]]:
    candidates: list[tuple[float, ReadText]] = []

    for item in items:
        if item == label:
            continue

        if is_field_label(item.text):
            continue

        if item.y0 < label.y1:
            continue

        vertical_distance = item.y0 - label.y1

        if vertical_distance > MAX_VERTICAL_DISTANCE:
            continue

        horizontal_distance = abs(
            item.x0 - label.x0
        )

        score = (
            vertical_distance
            + horizontal_distance * 0.25
        )

        candidates.append((score, item))

    return sorted(
        candidates,
        key=lambda candidate: candidate[0],
    )


def find_value(
    label: ReadText,
    field: str,
    items: tuple[ReadText, ...],
) -> ReadText | None:

    # First preference:
    # nearby text on the same row.
    candidates = right_side_candidates(
        label,
        items,
    )

    for _, candidate in candidates:
        value = normalize_value(
            field,
            candidate.text,
        )

        if is_valid_value(field, value):
            return candidate

    # Second preference:
    # nearby text directly below.
    candidates = below_candidates(
        label,
        items,
    )

    for _, candidate in candidates:
        value = normalize_value(
            field,
            candidate.text,
        )

        if is_valid_value(field, value):
            return candidate

    return None


def match_fields(
    items: tuple[ReadText, ...],
) -> dict[str, ReadText]:

    results: dict[str, ReadText] = {}

    for item in items:
        field = get_field_for_label(item.text)

        if field is None:
            continue

        value = find_value(
            label=item,
            field=field,
            items=items,
        )

        if value is not None:
            results[field] = value

    return results