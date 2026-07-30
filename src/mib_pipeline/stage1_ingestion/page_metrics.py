from __future__ import annotations

import pymupdf


def get_largest_image_area_ratio(page: pymupdf.Page) -> float:
    # Fraction of the page covered by its largest embedded image.
    # Near 1.0 means the page is basically a single scan (route to OCR).
    page_area = page.rect.width * page.rect.height
    if page_area <= 0:
        return 0.0

    try:
        image_infos = page.get_image_info(xrefs=True)
    except Exception:
        return 0.0  # malformed image metadata shouldn't crash ingestion

    largest_ratio = 0.0
    for info in image_infos:
        bbox = info.get("bbox")
        if not bbox or len(bbox) != 4:
            continue

        x0, y0, x1, y1 = bbox
        width = max(0.0, x1 - x0)
        height = max(0.0, y1 - y0)
        ratio = (width * height) / page_area
        largest_ratio = max(largest_ratio, ratio)

    return min(largest_ratio, 1.0)