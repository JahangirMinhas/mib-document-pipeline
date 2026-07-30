from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
from tesserocr import PSM

from mib_pipeline.models import OCRTextItem, VisualResult
from mib_pipeline.stage1_ingestion.renderer import extract_page_image

from .debug_output import save_debug_pdf
from .image_quality import tier1_preprocess
from .multi_pass_ocr import run_with_retries
from .ocr_engine import group_words_into_lines, run_ocr
from .region_quality import assess_region_quality, enhance_region

# Whole-page first pass doubles as text-region detection -- Tesseract's own
# layout analysis produces the word/line boxes, so there's no separate CV
# detector to run before OCR (and no second full-page OCR call to pay for).
# SPARSE_TEXT ("sparse text, no particular order") suits these packets:
# mostly blank pages with a handful of scattered short labels, not
# paragraph text.
WHOLE_PAGE_PSM = PSM.SPARSE_TEXT

# Minimum, not mean: one badly garbled word next to several good ones would
# otherwise average out above threshold and never get retried.
LINE_CONFIDENCE_RETRY_THRESHOLD = 0.6

# Real ceiling on retry work per page, not just debug capture -- each
# retried line costs 1-3 extra (small, single-line) OCR calls. At ~6s/PDF
# average budget on 4 vCPUs, a pathological page full of low-confidence
# lines must not be allowed to retry unboundedly; keep the original read
# for anything past this cap rather than silently dropping it.
MAX_OCR_RETRIES_PER_PAGE = 15

# A heavily corrupted page can trigger dozens of retries, each producing 3
# debug images -- cap how many get full before/after/result capture so one
# pathological file can't blow up the debug PDF size. Retry logic itself
# (actual OCR correctness) is bounded separately by MAX_OCR_RETRIES_PER_PAGE;
# this only limits debug volume.
MAX_DEBUG_RETRIES_PER_PAGE = 5

DebugSteps = list  # list[tuple[str, np.ndarray]], kept loose to avoid import cycles


def _to_bgr(img: np.ndarray) -> np.ndarray:
    return img if img.ndim == 3 else cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)


def _crop(gray: np.ndarray, x0: float, y0: float, x1: float, y1: float, pad: int = 3) -> np.ndarray:
    h, w = gray.shape[:2]
    x0i, y0i = max(0, int(x0) - pad), max(0, int(y0) - pad)
    x1i, y1i = min(w, int(x1) + pad), min(h, int(y1) + pad)
    return gray[y0i:y1i, x0i:x1i]


def _retry_line(
    gray: np.ndarray, line: list[OCRTextItem], line_index: int,
    page_number: int, debug_steps: DebugSteps | None, retry_count: int,
) -> tuple[OCRTextItem, ...]:
    x0 = min(w.x0 for w in line)
    y0 = min(w.y0 for w in line)
    x1 = max(w.x1 for w in line)
    y1 = max(w.y1 for w in line)

    crop = _crop(gray, x0, y0, x1, y1)
    if crop.size == 0:
        return tuple(line)

    quality = assess_region_quality(crop, height_px=y1 - y0)
    enhanced = enhance_region(crop, quality)

    capture_debug = debug_steps is not None and retry_count < MAX_DEBUG_RETRIES_PER_PAGE
    prefix = None
    if capture_debug:
        prefix = f"page {page_number}: retry line {line_index} ({' '.join(w.text for w in line)[:40]!r})"
        debug_steps.append((f"{prefix} -- before ({quality})", _to_bgr(crop)))
        debug_steps.append((f"{prefix} -- after enhancement", _to_bgr(enhanced)))

    retried = run_with_retries(enhanced, quality)

    if capture_debug:
        debug_steps.append((
            f"{prefix} -- OCR after retry: {' '.join(i.text for i in retried) or '(nothing read)'}",
            _to_bgr(enhanced),
        ))

    x_off, y_off = max(0, int(x0) - 3), max(0, int(y0) - 3)
    return tuple(
        OCRTextItem(
            text=item.text, confidence=item.confidence,
            x0=item.x0 + x_off, y0=item.y0 + y_off,
            x1=item.x1 + x_off, y1=item.y1 + y_off,
        )
        for item in retried
    )


def process_visual_page(
    pdf_path: Path, page_number: int, debug_path: Path,
    debug_steps: DebugSteps | None = None,
) -> VisualResult:
    # Full OCR pipeline -- only for pages stage 2 routed to OCR (no
    # trustworthy native text exists). Adjudicator-note pages routed NATIVE
    # don't need this at all: the Finding (APPROVED/DENIED/NEEDS_REVIEW) has
    # so far always been recoverable as plain native PDF text alongside any
    # colored stamp graphic, so there's nothing here for them to gain.
    #
    # Pass a list to debug_steps to capture an image at every stage
    # (original, tier1-corrected, first OCR pass, each retry's before/after,
    # final result) -- each gets appended as (title, bgr_image).
    bgr = extract_page_image(pdf_path, page_number)
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    tier1, quality = tier1_preprocess(gray)
    print(f"Quality for page {page_number}: {quality}")

    # Gated on the same debug_steps is not None check as every other debug
    # capture below -- unconditional here would mean writing a PDF per OCR
    # page even with debug visuals off (the pipeline.py default during real
    # scoring), pure wasted I/O with nothing to show for it in a --rm'd
    # container writing to a tmpfs that vanishes when it exits.
    if debug_steps is not None:
        save_debug_pdf(tier1, debug_path / f"page_{page_number:03d}_tier1.pdf")

    first_pass = run_ocr(tier1, psm=WHOLE_PAGE_PSM)
    lines = group_words_into_lines(first_pass)

    final_items: list[OCRTextItem] = []
    retries_used = 0
    for line_index, line in enumerate(lines):
        min_conf = min(item.confidence for item in line)
        text = " ".join(item.text for item in line)

        if min_conf >= LINE_CONFIDENCE_RETRY_THRESHOLD or retries_used >= MAX_OCR_RETRIES_PER_PAGE:
            print(f"[mib] page {page_number} line {line_index}: conf={min_conf:.2f} {text!r}")
            final_items.extend(line)
            continue

        retried = _retry_line(tier1, line, line_index, page_number, debug_steps, retries_used)
        retries_used += 1
        final_items.extend(retried)

        retried_text = " ".join(item.text for item in retried)
        retried_min_conf = min((item.confidence for item in retried), default=0.0)
        print(
            f"[mib] page {page_number} line {line_index}: conf={min_conf:.2f} {text!r} "
            f"-- retried -> conf={retried_min_conf:.2f} {retried_text!r}"
        )

    ocr_score = (
        sum(item.confidence for item in final_items) / len(final_items)
        if final_items else 0.0
    )

    return VisualResult(
        page_number=page_number,
        text_items=tuple(final_items),
        deskew_angle=quality.skew_angle,
        ocr_score=ocr_score,
    )