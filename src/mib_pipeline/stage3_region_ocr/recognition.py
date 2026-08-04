# Tesseract-based text recognition -- reads whatever text is inside a
# detected region (detection.py finds the boxes; this reads what's in
# them). Each region gets its own 4-way rotation search, since the page's
# own orientation doesn't tell you a region's individual orientation, plus
# quality-based enhancement and a retry pass with alternate binarizations
# for anything that reads back low-confidence. Input: one region's cropped
# image. Output: the OCR text items read from it.

from __future__ import annotations

import contextlib
import os
from collections import Counter
from dataclasses import replace

import cv2
import numpy as np
from PIL import Image
from tesserocr import PSM, RIL, PyTessBaseAPI, iterate_level

from mib_pipeline.models import OCRTextItem, RegionQuality

from .image_ops import estimate_skew_angle, estimate_speckle, remove_isolated_speckle, rotate_image

ROTATIONS = (None, cv2.ROTATE_90_CLOCKWISE, cv2.ROTATE_180, cv2.ROTATE_90_COUNTERCLOCKWISE)

# Most detected regions hold only a word or two (PP-OCRv5 boxes single words
# as often as full lines), so a sum-confidence bar sized for multi-word lines
# almost never fires and every region pays for all 4 rotations regardless.
# Mean confidence isn't scale-dependent, but on its own it's exactly what let
# a single lucky misread glyph beat a real answer before -- the minimum
# length requirement is what makes stopping early safe again.
EARLY_EXIT_MIN_CONFIDENCE = 0.85
EARLY_EXIT_MIN_TEXT_LENGTH = 4

FAINT_CONTRAST_THRESHOLD = 25

# Laplacian variance scales with edge density, and a tightly-cropped single
# text line packs far more edge per pixel than a whole page -- reusing a
# page-scale threshold (50) here meant almost nothing ever qualified as
# "blurry" (empirically, only 3/173 real line crops from data/train/
# MIB-000078/79/80/81/82/83/84/85/547/548/014 scored below 50; the actual
# distribution's 10th percentile alone is ~281). 300 sits just below that
# 10th percentile -- flags the genuinely-in-the-tail crops instead of firing
# on essentially nothing. Revisit against train_labels.csv once more
# examples are available.
BLUR_VARIANCE_THRESHOLD = 300

# Same units bug as image_ops.estimate_speckle used to have doesn't apply
# here (that's already fixed), but the FRACTION scale is different at crop
# size vs. page size -- a crop's small pixel count makes the fraction far
# noisier/higher for the same underlying noise level. Empirically, real line
# crops from an 11-PDF sample (data/train/MIB-000078/79/80/81/82/83/84/85/
# 547/548/014) range 0.0 (bottom half of crops have literally zero anomalous
# pixels) up to ~0.11, with the 75th percentile at ~0.029 -- 0.03 flags
# roughly the top quartile as "worth escalating to alternate binarization
# variants" in needs_retry(). Removal itself (remove_isolated_speckle) runs
# unconditionally regardless of this flag, so getting it slightly wrong
# costs retry-budget efficiency, not correctness. Revisit against
# train_labels.csv once more examples are available.
NOISY_SPECKLE_THRESHOLD = 0.03
SMALL_TEXT_HEIGHT_PX = 15  # below this, upscale before retrying OCR

# A rotated stamp or biometric slip can be tilted independent of the page's
# own (already-corrected) skew -- same threshold the page-level pass uses.
LOCAL_SKEW_FIX_THRESHOLD_DEG = 0.3

# Below this fraction of foreground pixels sitting in glyph-shaped connected
# components, treat the crop as unlikely to be real text (a photo/graphic
# fragment or pure scan noise) rather than degraded text. Retrying OCR on it
# would just spend the retry budget on something no preprocessing fixes.
TEXT_LIKELIHOOD_THRESHOLD = 0.15

# Glyph shape bounds, relative to the line's own bbox height (known from
# Tesseract's own box) -- covers everything from 'i'/'l' slivers to 'm'/'w'.
GLYPH_MIN_HEIGHT_RATIO = 0.25
GLYPH_MAX_HEIGHT_RATIO = 1.4
GLYPH_MIN_ASPECT = 0.08
GLYPH_MAX_ASPECT = 4.0

# A crop's border margin is background, not glyph -- if that background
# reads dark, Tesseract (which assumes dark text on a light background)
# needs the crop inverted first.
INVERTED_BORDER_BRIGHTNESS_THRESHOLD = 110.0

# Below this mean per-line confidence, or if the region was already flagged
# faint/blurry/noisy, a retry is worth the extra OCR calls. Above it, trust
# the first pass and move on -- retrying everything regardless of quality
# would blow the runtime budget at scale.
LOW_CONFIDENCE_THRESHOLD = 0.6

LINE_PSM = PSM.SINGLE_LINE  # these crops are one line -- block-oriented modes read them worse
SPARSE_PSM = PSM.SPARSE_TEXT  # tried alongside LINE_PSM per rotation; occasionally wins on multi-word crops

PREPROCESS_VARIANTS = (
    lambda img: img,
    lambda img: cv2.adaptiveThreshold(img, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 31, 15),
    lambda img: cv2.threshold(img, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[1],
)

DEFAULT_PSM = PSM.SINGLE_BLOCK

# Must match the DPI the caller's image was actually rendered/scaled at.
# Tesseract's own DPI auto-detection is not just imprecise but can flat-out
# fail -- confirmed on a real sample page where omitting an explicit DPI
# hint silently produced ZERO OCR results on perfectly legible text, while
# the only difference between working and broken calls was this. Always set
# it explicitly rather than trusting the heuristic.
DEFAULT_OCR_DPI = 200

# tesserocr's WORD-level BoundingBox() occasionally returns a box that bleeds
# into where the next word on the same line starts -- confirmed on real data
# where a word's reported x1 exactly matched a *later* word's x1 on the same
# line (e.g. a mis-segmented leading punctuation glyph). Left uncorrected,
# the corrupted word looks far wider than its own text and silently breaks
# any spatial matching keyed off word extents. Enforce the invariant
# directly: a word's box must never overlap where the next word on its line
# begins.
LINE_OVERLAP_GAP = 1.0

# One persistent, warm PyTessBaseAPI per worker process instead of shelling
# out to the tesseract CLI on every call. Measured on real sample pages: a
# blank 30x100 crop costs ~as much as a blank full 1700x2200 page (~0.07s vs
# ~0.10s) -- per-call subprocess spawn + engine/language-data init dominates
# the cost almost entirely, regardless of image size. Module-level singleton
# is safe here: ProcessPoolExecutor gives each worker its own process (and
# therefore its own module state), and a worker processes one job at a time,
# so there's no concurrent access to the same instance to guard against.
_api: PyTessBaseAPI | None = None


def read_region(crop: np.ndarray) -> tuple[OCRTextItem, ...]:
    # Full quality+retry treatment at each rotation, not a cheap pre-scoring
    # pass before one full treatment -- validated: cheap single-PSM scoring
    # either returns no signal on small crops or gets fooled by a short,
    # lucky, high-confidence misread beating a real multi-word answer.
    best_items: tuple[OCRTextItem, ...] = ()
    best_score = -1.0
    for rot in ROTATIONS:
        img = crop if rot is None else cv2.rotate(crop, rot)
        quality = assess_region_quality(img, height_px=img.shape[0])
        enhanced = enhance_region(img, quality)

        pre_retry = run_ocr(enhanced, psm=SPARSE_PSM)
        retried = run_with_retries(enhanced, quality)
        chosen = retried if _sum_confidence(retried) >= _sum_confidence(pre_retry) else pre_retry

        score = _sum_confidence(chosen)
        if score > best_score:
            best_score, best_items = score, chosen

        text_length = sum(len(item.text) for item in best_items)
        mean_confidence = best_score / len(best_items) if best_items else 0.0
        if mean_confidence >= EARLY_EXIT_MIN_CONFIDENCE and text_length >= EARLY_EXIT_MIN_TEXT_LENGTH:
            break

    return best_items


def assess_region_quality(crop: np.ndarray, height_px: float) -> RegionQuality:
    if crop.size == 0:
        return RegionQuality(
            faint=False, blurry=False, noisy=False, small_text=False,
            inverted=False, skew_angle=0.0, likely_text=True,
        )

    return RegionQuality(
        faint=float(crop.std()) < FAINT_CONTRAST_THRESHOLD,
        blurry=float(cv2.Laplacian(crop, cv2.CV_64F).var()) < BLUR_VARIANCE_THRESHOLD,
        noisy=estimate_speckle(crop) > NOISY_SPECKLE_THRESHOLD,
        small_text=height_px < SMALL_TEXT_HEIGHT_PX,
        inverted=_is_inverted(crop),
        skew_angle=estimate_skew_angle(crop),
        likely_text=_text_likelihood(crop, height_px) >= TEXT_LIKELIHOOD_THRESHOLD,
    )


def enhance_region(crop: np.ndarray, quality: RegionQuality) -> np.ndarray:
    result = crop

    if quality.inverted:
        result = cv2.bitwise_not(result)

    if abs(quality.skew_angle) > LOCAL_SKEW_FIX_THRESHOLD_DEG:
        result = rotate_image(result, quality.skew_angle)

    if quality.faint:
        clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(4, 4))
        result = clahe.apply(result)

    # Unconditional -- see remove_isolated_speckle's own docstring for why
    # gating isn't needed.
    result = remove_isolated_speckle(result)

    if quality.blurry:
        sharpen_kernel = np.array([[0, -1, 0], [-1, 5, -1], [0, -1, 0]])
        result = cv2.filter2D(result, -1, sharpen_kernel)

    if quality.small_text:
        result = cv2.resize(result, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)

    return result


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


def needs_retry(items: tuple[OCRTextItem, ...], quality: RegionQuality) -> bool:
    if not items:
        return True
    mean_conf = sum(i.confidence for i in items) / len(items)
    return mean_conf < LOW_CONFIDENCE_THRESHOLD or quality.faint or quality.blurry or quality.noisy


def pick_best(candidates: list[tuple[OCRTextItem, ...]]) -> tuple[OCRTextItem, ...]:
    # Two different preprocessing passes agreeing on the same text is
    # stronger evidence than either pass's own self-reported confidence --
    # prefer agreement over raw confidence when they disagree.
    texts = [" ".join(i.text for i in c) for c in candidates]
    text, count = Counter(texts).most_common(1)[0]
    if count >= 2:
        return candidates[texts.index(text)]
    return max(candidates, key=_mean_confidence)


def run_ocr(image: np.ndarray, psm: PSM = DEFAULT_PSM, dpi: int = DEFAULT_OCR_DPI) -> tuple[OCRTextItem, ...]:
    api = _get_api()
    api.SetPageSegMode(psm)
    api.SetVariable("user_defined_dpi", str(dpi))

    items: list[OCRTextItem] = []
    with _suppress_native_stderr():
        api.SetImage(Image.fromarray(image))
        api.Recognize()

        iterator = api.GetIterator()
        if iterator is None:
            return tuple(items)

        for word in iterate_level(iterator, RIL.WORD):
            try:
                text = (word.GetUTF8Text(RIL.WORD) or "").strip()
                if not text:
                    continue
                conf = word.Confidence(RIL.WORD)
                if conf < 0:  # tesseract uses -1 for non-text regions
                    continue
                x0, y0, x1, y1 = word.BoundingBox(RIL.WORD)
            except RuntimeError:
                # tesserocr raises rather than returning empty/None for some
                # degenerate iterator entries (seen on tiny retry crops) --
                # pytesseract's equivalent call just returns an empty string
                # for the same case, so treat it the same way here: skip.
                continue
            items.append(OCRTextItem(
                text=text, x0=float(x0), y0=float(y0), x1=float(x1), y1=float(y1),
                confidence=conf / 100.0,
            ))
    return _clip_overlapping_boxes(tuple(items))


@contextlib.contextmanager
def _suppress_native_stderr():
    # Leptonica (tesseract's underlying image library) writes malformed/
    # degenerate-box diagnostics ("box outside rectangle", "invalid box")
    # straight to the process's stderr via a C-level fprintf, bypassing
    # Python's stdio entirely -- a try/except around the tesserocr calls
    # can't catch or suppress it. These fire on pathologically small/thin
    # crops (single-glyph regions, 2x-upscaled small_text variants) that
    # tesseract's own internal layout analysis chokes on; they're cosmetic
    # (the call still returns whatever it can, or an empty iterator, which
    # the caller already handles) so redirect the OS-level fd around the
    # native call rather than trying to prevent every degenerate crop shape
    # upstream. Safe here since each worker process runs one OCR call at a
    # time -- no concurrent thread expects normal stderr mid-call.
    stderr_fd = 2
    saved_fd = os.dup(stderr_fd)
    devnull_fd = os.open(os.devnull, os.O_WRONLY)
    try:
        os.dup2(devnull_fd, stderr_fd)
        yield
    finally:
        os.dup2(saved_fd, stderr_fd)
        os.close(devnull_fd)
        os.close(saved_fd)


def group_words_into_lines(items: tuple[OCRTextItem, ...]) -> list[list[OCRTextItem]]:
    # OCRTextItem carries no line reference, so group by vertical overlap --
    # same principle as stage 2's row-pairing, applied to OCR output here.
    lines: list[list[OCRTextItem]] = []
    for item in sorted(items, key=lambda i: (i.y0, i.x0)):
        placed = False
        for line in lines:
            line_y0 = min(w.y0 for w in line)
            line_y1 = max(w.y1 for w in line)
            overlap = min(item.y1, line_y1) - max(item.y0, line_y0)
            min_height = min(item.y1 - item.y0, line_y1 - line_y0)
            if min_height > 0 and overlap > 0.5 * min_height:
                line.append(item)
                placed = True
                break
        if not placed:
            lines.append([item])

    for line in lines:
        line.sort(key=lambda w: w.x0)
    return lines


def warm_up() -> None:
    # Forces engine + language-data load now instead of on first run_ocr()
    # call -- call once per worker process at startup.
    _get_api()


def _text_likelihood(crop: np.ndarray, height_px: float) -> float:
    if height_px <= 0:
        return 0.0

    binary = cv2.threshold(crop, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)[1]
    num_labels, _, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
    if num_labels <= 1:
        return 0.0

    glyph_like = 0
    for i in range(1, num_labels):
        w, h = stats[i, cv2.CC_STAT_WIDTH], stats[i, cv2.CC_STAT_HEIGHT]
        if h == 0:
            continue
        height_ratio = h / height_px
        aspect = w / h
        if (GLYPH_MIN_HEIGHT_RATIO <= height_ratio <= GLYPH_MAX_HEIGHT_RATIO
                and GLYPH_MIN_ASPECT <= aspect <= GLYPH_MAX_ASPECT):
            glyph_like += 1

    return glyph_like / (num_labels - 1)


def _is_inverted(crop: np.ndarray) -> bool:
    h, w = crop.shape[:2]
    margin = max(1, min(h, w) // 8)
    border = np.concatenate([
        crop[:margin, :].ravel(),
        crop[-margin:, :].ravel(),
        crop[:, :margin].ravel(),
        crop[:, -margin:].ravel(),
    ])
    return float(border.mean()) < INVERTED_BORDER_BRIGHTNESS_THRESHOLD


def _get_api() -> PyTessBaseAPI:
    global _api
    if _api is None:
        _api = PyTessBaseAPI(psm=DEFAULT_PSM)
    return _api


def _clip_overlapping_boxes(items: tuple[OCRTextItem, ...]) -> tuple[OCRTextItem, ...]:
    fixed: list[OCRTextItem] = []
    for line in group_words_into_lines(items):
        for i, word in enumerate(line):
            if i + 1 < len(line) and word.x1 > line[i + 1].x0:
                word = replace(word, x1=max(word.x0, line[i + 1].x0 - LINE_OVERLAP_GAP))
            fixed.append(word)
    return tuple(fixed)


def _sum_confidence(items: tuple[OCRTextItem, ...]) -> float:
    return sum(item.confidence for item in items)


def _mean_confidence(items: tuple[OCRTextItem, ...]) -> float:
    return sum(item.confidence for item in items) / len(items) if items else 0.0
