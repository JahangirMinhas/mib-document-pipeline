from __future__ import annotations

from mib_pipeline.models import PageData, PageType, ProcessingRoute, TextLine

# A page whose largest embedded image covers most of it is effectively a
# flattened scan -- native text (if any) can't represent the visible form
# fields, regardless of how much of it looks "usable." Tune both constants
# empirically against train_labels.csv once you have ground truth to check against.
IMAGE_DOMINANT_THRESHOLD = 0.5
MIN_TRUSTWORTHY_CHARS = 40


def choose_route(page: PageData, page_type: PageType, text_lines: tuple[TextLine, ...]) -> ProcessingRoute:
    usable_lines = tuple(line for line in text_lines if line.usable)
    usable_chars = sum(len(line.text) for line in usable_lines)

    # Page is essentially one big scan -- must OCR no matter what the
    # (necessarily sparse) native text looks like.
    if page.largest_image_area_ratio >= IMAGE_DOMINANT_THRESHOLD:
        return ProcessingRoute.OCR

    # No usable native content, or too little to be worth trusting alone.
    if not usable_lines or usable_chars < MIN_TRUSTWORTHY_CHARS:
        return ProcessingRoute.OCR

    # Text extraction found content but couldn't recognize the page at all --
    # a stronger signal something's off than a few individually-rejected lines.
    if page_type == PageType.UNKNOWN:
        return ProcessingRoute.OCR

    return ProcessingRoute.NATIVE