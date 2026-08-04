# This file finds every text region on an OCR-routed page and reads each one
# independently. There's no whole-page rotation pass first: detection.py
# finds text regardless of the page's own orientation, and each region
# already gets its own 4-way rotation search in recognition.py, so a
# separate whole-page pass would just be redundant work. Input: the page's
# grayscale image. Output: OCR text items positioned in page coordinates,
# plus the page's skew angle.

from __future__ import annotations

import cv2
import numpy as np

from mib_pipeline.models import OCRTextItem

from .detection import detect_regions
from .image_ops import (
    ILLUMINATION_FIX_THRESHOLD,
    SHARPEN_THRESHOLD,
    SKEW_FIX_THRESHOLD_DEG,
    estimate_illumination_variation,
    estimate_page_skew_angle,
    mild_sharpen,
    normalize_background,
    remove_isolated_speckle,
    rotate_page,
)
from .recognition import group_words_into_lines, read_region

REGION_PAD_PX = 8  # validated: minimal padding beats larger (pulls in gridline/border noise)

MIN_REGION_SUM_CONFIDENCE = 0.3  # below this, treat the region as noise, not text

# Same text sometimes gets detected as two overlapping boxes of very
# different sizes (detection.py's own box-level dedup can't catch that --
# see its docstring), so the final OCR items get a second, item-level dedup
# pass here. Confirmed on real pages (e.g. "Declared"/"Purpose:"/"cultural"/
# "exchange" each doubled).
DEDUP_IOU_THRESHOLD = 0.5


def extract_text_items(gray: np.ndarray) -> tuple[tuple[OCRTextItem, ...], float]:
    prepped, skew_angle = _light_prep(gray)
    boxes = detect_regions(prepped)

    items: list[OCRTextItem] = []
    for x0, y0, x1, y1 in boxes:
        x_off, y_off = max(0, x0 - REGION_PAD_PX), max(0, y0 - REGION_PAD_PX)
        crop = prepped[y_off:y1 + REGION_PAD_PX, x_off:x1 + REGION_PAD_PX]
        if crop.size == 0:
            continue

        region_items = read_region(crop)
        if not region_items or _sum_confidence(region_items) < MIN_REGION_SUM_CONFIDENCE:
            continue

        items.extend(
            OCRTextItem(text=it.text, confidence=it.confidence,
                        x0=it.x0 + x_off, y0=it.y0 + y_off,
                        x1=it.x1 + x_off, y1=it.y1 + y_off)
            for it in region_items
        )

    # Row-grouped, then left-to-right within each row -- not a flat sort by
    # (y0, x0). A value's box can start a few px higher than its own label
    # (e.g. a tall value like "AQUARIAN_MANTIS" next to "Species Match:"),
    # which a flat y0 sort reads as an earlier row and puts first, silently
    # breaking stage 4's label matching (it scans items in list order and
    # grows consecutive spans, so "AQUARIAN_MANTIS Match: Species" never
    # matches "species match" -- confirmed on MIB-000146 page 4).
    deduped = _deduplicate_items(items)
    ordered = [item for line in group_words_into_lines(tuple(deduped)) for item in line]
    return tuple(ordered), skew_angle


def _light_prep(gray: np.ndarray) -> tuple[np.ndarray, float]:
    # Rotate first, then apply quality corrections -- confirmed on a real
    # page (MIB-000073 page 5): sharpening and speckle-removal are
    # edge-sensitive, and running them on the original axis-aligned render
    # and then resampling that result through rotation loses already-faint
    # content (4 regions found vs 10 when corrections run on the
    # already-rotated image instead). No orientation-correction here beyond
    # skew -- orientation itself is handled per region in
    # recognition.read_region.
    skew_angle = estimate_page_skew_angle(gray)
    corrected = gray
    if abs(skew_angle) > SKEW_FIX_THRESHOLD_DEG:
        corrected = rotate_page(corrected, skew_angle)

    if estimate_illumination_variation(corrected) > ILLUMINATION_FIX_THRESHOLD:
        corrected = normalize_background(corrected)
    corrected = remove_isolated_speckle(corrected)
    if float(cv2.Laplacian(corrected, cv2.CV_64F).var()) < SHARPEN_THRESHOLD:
        corrected = mild_sharpen(corrected)
    return corrected, skew_angle


def _deduplicate_items(items: list[OCRTextItem]) -> list[OCRTextItem]:
    kept: list[OCRTextItem] = []
    for item in sorted(items, key=lambda i: i.confidence, reverse=True):
        box = (item.x0, item.y0, item.x1, item.y1)
        if not any(_iou(box, (k.x0, k.y0, k.x1, k.y1)) > DEDUP_IOU_THRESHOLD for k in kept):
            kept.append(item)
    return kept


def _iou(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> float:
    ax0, ay0, ax1, ay1 = a
    bx0, by0, bx1, by1 = b
    ix0, iy0 = max(ax0, bx0), max(ay0, by0)
    ix1, iy1 = min(ax1, bx1), min(ay1, by1)
    if ix1 <= ix0 or iy1 <= iy0:
        return 0.0
    intersection = (ix1 - ix0) * (iy1 - iy0)
    area_a = (ax1 - ax0) * (ay1 - ay0)
    area_b = (bx1 - bx0) * (by1 - by0)
    return intersection / (area_a + area_b - intersection)


def _sum_confidence(items: tuple[OCRTextItem, ...]) -> float:
    return sum(item.confidence for item in items)
