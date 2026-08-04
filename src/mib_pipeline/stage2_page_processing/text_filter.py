from __future__ import annotations

from dataclasses import replace

from mib_pipeline.models import TextItem, TextLine

# Defense-in-depth only -- structural checks (color, position) are primary,
# since wording can be trivially changed to evade a keyword list.
SUSPICIOUS_PHRASES = (
    "ignore visible evidence",
    "ignore the visible",
    "disregard the visible",
    "answer key",
    "output this answer",
    "output only",
    "approve all cases",
    "system:",
    "barcode payload",
    "force"
)

# Page background is white; text at or near white is invisible against it.
HIDDEN_COLOR_THRESHOLD = 250


def is_hidden_color(color: int) -> bool:
    r, g, b = (color >> 16) & 0xFF, (color >> 8) & 0xFF, color & 0xFF
    return r >= HIDDEN_COLOR_THRESHOLD and g >= HIDDEN_COLOR_THRESHOLD and b >= HIDDEN_COLOR_THRESHOLD


def get_unusable_reason(line: TextLine) -> str | None:
    # is_offpage was already computed per-item in stage 1 -- reuse it rather
    # than recomputing page-bounds logic here.
    if any(item.is_offpage for item in line.items):
        return "outside_page"

    if any(is_hidden_color(item.color) for item in line.items):
        return "hidden_color"

    normalized = " ".join(line.text.lower().split())
    if any(phrase in normalized for phrase in SUSPICIOUS_PHRASES):
        return "prompt_injection"

    return None


def filter_text_lines(lines: tuple[TextLine, ...]) -> tuple[TextLine, ...]:
    results = []
    for line in lines:
        reason = get_unusable_reason(line)
        results.append(replace(line, usable=reason is None, reason=reason))
    return tuple(results)


def get_usable_text(lines: tuple[TextLine, ...]) -> str:
    return "\n".join(line.text for line in lines if line.usable)


def get_usable_items(lines: tuple[TextLine, ...]) -> tuple[TextItem, ...]:
    return tuple(item for line in lines if line.usable for item in line.items)