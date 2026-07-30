from __future__ import annotations

from collections import Counter

import cv2
import numpy as np
from tesserocr import PSM

from mib_pipeline.models import OCRTextItem, RegionQuality
from .ocr_engine import DEFAULT_OCR_DPI, run_ocr

# Below this mean per-line confidence, or if the region was already flagged
# faint/blurry/noisy by assess_region_quality, a retry is worth the extra
# OCR calls. Above it, trust the first pass and move on -- retrying
# everything regardless of quality would blow the runtime budget at scale.
LOW_CONFIDENCE_THRESHOLD = 0.6

# These crops are known single lines (grouped by group_words_into_lines),
# so "treat the image as a single text line" reads them more accurately
# than the block-oriented mode used for whole-page passes.
LINE_PSM = PSM.SINGLE_LINE

PREPROCESS_VARIANTS = (
    lambda img: img,
    lambda img: cv2.adaptiveThreshold(img, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 31, 15),
    lambda img: cv2.threshold(img, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[1],
)


def needs_retry(items: tuple[OCRTextItem, ...], quality: RegionQuality) -> bool:
    if not items:
        return True
    mean_conf = sum(i.confidence for i in items) / len(items)
    return mean_conf < LOW_CONFIDENCE_THRESHOLD or quality.faint or quality.blurry or quality.noisy


def _mean_confidence(items: tuple[OCRTextItem, ...]) -> float:
    return sum(i.confidence for i in items) / len(items) if items else 0.0


def pick_best(candidates: list[tuple[OCRTextItem, ...]]) -> tuple[OCRTextItem, ...]:
    # Two different preprocessing passes agreeing on the same text is
    # stronger evidence than either pass's own self-reported confidence --
    # prefer agreement over raw confidence when they disagree.
    texts = [" ".join(i.text for i in c) for c in candidates]
    text, count = Counter(texts).most_common(1)[0]
    if count >= 2:
        return candidates[texts.index(text)]
    return max(candidates, key=_mean_confidence)


def run_with_retries(crop: np.ndarray, quality: RegionQuality) -> tuple[OCRTextItem, ...]:
    # enhance_region 2x-upscales small_text crops before they reach here --
    # the DPI hint has to track that or Tesseract's resolution assumption
    # for this crop's actual pixel density is wrong again.
    dpi = DEFAULT_OCR_DPI * 2 if quality.small_text else DEFAULT_OCR_DPI

    first_pass = run_ocr(crop, psm=LINE_PSM, dpi=dpi)

    # Not text-shaped (a photo fragment, a graphic, pure scan noise) --
    # alternate binarizations won't turn non-text into text, so don't pay
    # for the extra OCR calls chasing a better read of something unreadable.
    if not quality.likely_text:
        return first_pass

    if not needs_retry(first_pass, quality):
        return first_pass

    candidates = [first_pass]
    for variant in PREPROCESS_VARIANTS[1:]:
        candidates.append(run_ocr(variant(crop), psm=LINE_PSM, dpi=dpi))

    return pick_best(candidates)