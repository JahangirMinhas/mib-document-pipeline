# PaddleOCR-based text-region detection -- finds where on the page text
# probably is, regardless of the page's own orientation. Doesn't read the
# text itself; that's recognition.py's job. Input: the page's grayscale
# image. Output: a list of region boxes.

from __future__ import annotations

import os

import cv2
import numpy as np
from paddleocr import TextDetection

# PP-OCRv5's own defaults (thresh=0.3, box_thresh=0.6, unclip_ratio=1.5) miss
# faint content in this dataset -- loosened after direct testing against
# MIB-000796 page 1's known-faint labels.
DET_MODEL_NAME = "PP-OCRv5_mobile_det"
DET_THRESH = 0.1
DET_BOX_THRESH = 0.1
DET_UNCLIP_RATIO = 2.5

# Profiled: the detection call itself is ~95% of per-page time (~4s), while
# reading every region it finds (recognition.py, all 4 rotations, retries
# included) is a rounding error (well under 0.5s even for 19 regions). The
# model's own config downscales every image to 960px on its long side
# unless overridden -- cheap, but confirmed to miss legible text (MIB-000796
# page 1's fee_status label). Native resolution recovers it but costs the
# full ~4s. Run the cheap pass first; only pay for native resolution when
# the cheap pass looks too sparse to trust -- that sparseness is exactly the
# symptom native resolution was added to fix.
#
# Raised from 2 to 4 after checking real data: surveyed 246 real OCR pages
# (cheap_vs_native comparison, see stage3 dev notes) and found no cheap-pass
# signal (gap size, box height, confidence) cleanly separates "genuinely
# under-detected" pages from "fine" ones -- count itself is about as good
# as anything else tried (needs-escalation avg 4.0 boxes vs fine avg 6.55).
# A floor of 6+ would catch more real misses (confirmed on MIB-000003 page
# 1, a 6-box page merging/dropping 3 real lines) but pushes escalation from
# 15.5% to 65.5% of OCR pages -- at ~4s/native-pass, that risks the 6s/PDF
# budget on cases with several OCR pages. 4 is a middle ground: escalates
# 38.3% of pages, catches the clearest under-detections, and was the value
# validated for both timing and score (see full-batch test results).
CHEAP_DETECTION_REGION_FLOOR = 4

# Real pages top out under 20 regions (see MAX_REGIONS_PER_PAGE below). If
# escalating to native resolution returns MORE than this, that's not real
# content -- confirmed on 23/246 surveyed pages, native resolution can
# explode to 20-129 spurious boxes (background grid lines, damage
# artifacts becoming detectable at finer resolution) with zero real text
# gain. Falling back to the cheap-pass result in that case is safer than
# either paying to OCR a page full of noise or letting garbage regions
# reach extraction.
NATIVE_NOISE_EXPLOSION_THRESHOLD = 20

# Paddle's own inference thread pool (cpu_threads) is silently capped to 1 by
# OMP_THREAD_LIMIT, which the real container sets so Tesseract's internal
# threading doesn't oversubscribe across the 4 parallel PDF workers -- OMP
# logs "Cannot form a team with N threads, using 1 instead" when this
# happens. Confirmed: raising both together cuts one detection call from
# ~3.8s to ~3.1s. Kept modest (not the fastest observed, 4) and scoped to
# only the predict() call, restoring the original limit right after, so
# Tesseract's own calls immediately following aren't affected. Not yet
# validated with all 4 workers detecting at the same moment -- real
# contention could erode some of this gain.
DET_CPU_THREADS = 2

MIN_REGION_SIZE_PX = 6  # drop slivers too small to hold a glyph

# Below this, the detector itself isn't confident the box is text -- confirmed
# on real pages this is where non-text noise (borders, stamp graphics, table
# rules) gets flagged as a region and then wastes a full rotation search.
MIN_DETECTION_CONFIDENCE = 0.67

# Defensive ceiling, not a normal-case constraint -- busiest pages seen so
# far detect under 20 regions. Keeps a pathological over-detection from
# blowing the per-page timing budget the way an unbounded retry loop would.
MAX_REGIONS_PER_PAGE = 24

# Same text sometimes gets detected as two overlapping boxes -- keep only the
# higher-scoring one when two boxes substantially overlap, confirmed on real
# pages (e.g. "Declared"/"Purpose:"/"cultural"/"exchange" each doubled).
DEDUP_IOU_THRESHOLD = 0.5

_detector: TextDetection | None = None


def detect_regions(gray: np.ndarray) -> list[tuple[int, int, int, int]]:
    # OMP locks in its thread count at first initialization, not per call --
    # this has to wrap detector construction too, not just predict(), or the
    # raised limit never actually takes effect (confirmed: scoping only
    # predict() still logged "Cannot form a team with 2 threads").
    original_limit = os.environ.get("OMP_THREAD_LIMIT")
    os.environ["OMP_THREAD_LIMIT"] = str(DET_CPU_THREADS)
    try:
        global _detector
        if _detector is None:
            _detector = TextDetection(
                model_name=DET_MODEL_NAME, enable_mkldnn=False, cpu_threads=DET_CPU_THREADS,
                thresh=DET_THRESH, box_thresh=DET_BOX_THRESH, unclip_ratio=DET_UNCLIP_RATIO,
            )

        h, w = gray.shape
        bgr = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)

        boxes = _run_detection(bgr)
        if len(boxes) <= CHEAP_DETECTION_REGION_FLOOR:
            native_boxes = _run_detection(bgr, limit_side_len=max(h, w))
            if len(native_boxes) <= NATIVE_NOISE_EXPLOSION_THRESHOLD:
                boxes = native_boxes
    finally:
        if original_limit is None:
            os.environ.pop("OMP_THREAD_LIMIT", None)
        else:
            os.environ["OMP_THREAD_LIMIT"] = original_limit

    # Highest detection confidence first: if a page over-detects past the
    # cap, keep the boxes the model itself trusts most as real text.
    boxes.sort(key=lambda b: b[0], reverse=True)
    deduped = _deduplicate_boxes(boxes)
    return [box for _, box in deduped[:MAX_REGIONS_PER_PAGE]]


def warm_up() -> None:
    # Forces model-graph load now instead of on first real page -- call once
    # per worker process at startup.
    detect_regions(np.full((100, 100), 255, dtype=np.uint8))


def _run_detection(
    bgr: np.ndarray, limit_side_len: int | None = None,
) -> list[tuple[float, tuple[int, int, int, int]]]:
    # No limit_side_len: the model's own config (960px on the long side).
    kwargs = {} if limit_side_len is None else {"limit_side_len": limit_side_len, "limit_type": "max"}
    result = list(_detector.predict(bgr, **kwargs))[0]

    boxes = []
    for poly, score in zip(result["dt_polys"], result["dt_scores"]):
        if score < MIN_DETECTION_CONFIDENCE:
            continue
        xs, ys = poly[:, 0], poly[:, 1]
        x0, y0, x1, y1 = int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())
        if (x1 - x0) < MIN_REGION_SIZE_PX or (y1 - y0) < MIN_REGION_SIZE_PX:
            continue
        boxes.append((score, (x0, y0, x1, y1)))
    return boxes


def _deduplicate_boxes(
    boxes: list[tuple[float, tuple[int, int, int, int]]],
) -> list[tuple[float, tuple[int, int, int, int]]]:
    # Greedy NMS: boxes arrive sorted by score, so each box only needs
    # checking against what's already been kept.
    kept: list[tuple[float, tuple[int, int, int, int]]] = []
    for score, box in boxes:
        if not any(_iou(box, kept_box) > DEDUP_IOU_THRESHOLD for _, kept_box in kept):
            kept.append((score, box))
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
