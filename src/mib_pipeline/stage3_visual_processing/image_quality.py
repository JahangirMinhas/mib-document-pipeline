from __future__ import annotations

import cv2
import numpy as np
import pytesseract

from mib_pipeline.models import ImageQuality

# Skew
SKEW_FIX_THRESHOLD_DEG = 0.3

# Uneven illumination
ILLUMINATION_FIX_THRESHOLD = 15.0

# Sharpness (Laplacian variance)
SHARPEN_THRESHOLD = 50.0

# Speckle -- see estimate_speckle()'s comment for why this is a per-pixel
# intensity threshold, not a fraction-of-page threshold. 40 (out of 255)
# requires a genuinely anomalous pixel, not just "differs from its neighbor
# by 1 gray level" (which is true of almost every text edge in the image).
SPECKLE_PIXEL_DIFF_THRESHOLD = 40

# remove_isolated_speckle() parameters. A real character stroke, even at
# small font sizes, is a connected run of many pixels; genuine salt-and-
# pepper noise is a handful of isolated pixels with nothing else nearby.
# max_blob_area alone can't tell noise from punctuation (a period or the
# dot of an 'i' is also tiny) -- the isolation check (no other candidate
# pixels within isolation_radius_px beyond isolation_density_threshold) is
# what separates "isolated speck in blank space" from "part of a text
# line." Tuned against 16 real OCR-routed sample pages (data/train/
# MIB-000078/79/80/81/82/83/84/85/547/548) plus the MIB-000014 case that
# first surfaced this bug: on MIB-000014's "Case ID: MIB-000014" line,
# blanket cv2.medianBlur(page, 3) dropped OCR confidence 0.83 -> 0.48;
# this isolation-checked removal instead reads 0.88.
SPECKLE_MAX_BLOB_AREA_PX = 4
SPECKLE_ISOLATION_RADIUS_PX = 12
SPECKLE_ISOLATION_DENSITY_THRESHOLD = 6

# Orientation (Tesseract OSD) -- pages that are mostly blank or have very
# little real text give OSD too little signal to work with; below this
# confidence a wrong "confident" correction is worse than leaving it alone.
# Tuned against one packet's 4 OCR-routed pages (MIB-100377): a genuine
# 90-degree rotation scored 0.73, an upright page with sparse text scored
# 0.21, and a text-dense upright page scored 1.25. Revisit against
# train_labels.csv once more rotated examples are available.
ORIENTATION_MIN_CONFIDENCE = 0.5


def estimate_skew_angle(gray: np.ndarray) -> float:
    # Standard minAreaRect approach: threshold foreground, fit a rotated
    # rect around it, read off the angle.
    thresh = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)[1]
    coords = np.column_stack(np.where(thresh > 0))
    if coords.shape[0] < 50:
        return 0.0

    angle = cv2.minAreaRect(coords)[-1]
    if angle < -45:
        angle = -(90 + angle)
    else:
        angle = -angle
    return float(angle)


def estimate_speckle(gray: np.ndarray) -> float:
    # Fraction of pixels that differ meaningfully from their local 3x3
    # median. This used to compare against a threshold of 0.01 on a 0-255
    # image -- since diff is integer-valued, `diff > 0.01` is true for any
    # pixel that differs from its neighbors AT ALL, which is nearly every
    # text edge, table line, and stamp border in the image, not just real
    # noise. Confirmed on real sample pages: under that comparison, a
    # visibly clean page (MIB-000083 p3) scored HIGHER (0.130) than a
    # visibly noisy one (MIB-000079 p2, 0.066) -- the ranking was
    # essentially inverted. A real per-pixel threshold fixes that.
    median = cv2.medianBlur(gray, 3)
    diff = cv2.absdiff(gray, median)
    return float(np.mean(diff > SPECKLE_PIXEL_DIFF_THRESHOLD))


def remove_isolated_speckle(
    gray: np.ndarray,
    pixel_diff_threshold: int = SPECKLE_PIXEL_DIFF_THRESHOLD,
    max_blob_area: int = SPECKLE_MAX_BLOB_AREA_PX,
    isolation_radius: int = SPECKLE_ISOLATION_RADIUS_PX,
    isolation_density_threshold: int = SPECKLE_ISOLATION_DENSITY_THRESHOLD,
) -> np.ndarray:
    # Surgical replacement for blanket cv2.medianBlur(gray, 3): only
    # overwrite pixels that are both (a) part of a tiny connected component
    # and (b) have no other anomalous pixels nearby -- i.e. an isolated
    # speck sitting in otherwise-clean space, not a stroke of a small
    # character or a legitimate period/dot. Blanket blur can't tell those
    # apart and measurably damaged small text (see module docstring
    # constants above); this only ever touches pixels that pass both checks,
    # so it's safe to run unconditionally rather than gating on a
    # page-level threshold.
    h, w = gray.shape
    median = cv2.medianBlur(gray, 3)
    diff = cv2.absdiff(gray, median)
    candidate_mask = (diff > pixel_diff_threshold).astype(np.uint8)

    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(candidate_mask, connectivity=8)
    if num_labels <= 1:
        return gray.copy()

    areas = stats[1:, cv2.CC_STAT_AREA]
    small = areas <= max_blob_area
    if not small.any():
        return gray.copy()

    idx = np.nonzero(small)[0] + 1  # +1: stats[1:] dropped the background row
    xs = stats[idx, cv2.CC_STAT_LEFT]
    ys = stats[idx, cv2.CC_STAT_TOP]
    ws = stats[idx, cv2.CC_STAT_WIDTH]
    hs = stats[idx, cv2.CC_STAT_HEIGHT]
    blob_areas = stats[idx, cv2.CC_STAT_AREA]

    x0 = np.clip(xs - isolation_radius, 0, w)
    y0 = np.clip(ys - isolation_radius, 0, h)
    x1 = np.clip(xs + ws + isolation_radius, 0, w)
    y1 = np.clip(ys + hs + isolation_radius, 0, h)

    # Integral image gives the candidate-pixel count in each blob's padded
    # window in O(1) per blob (fully vectorized across all blobs at once)
    # instead of re-scanning a window per blob.
    integral = cv2.integral(candidate_mask).astype(np.int64)
    window_sum = integral[y1, x1] - integral[y0, x1] - integral[y1, x0] + integral[y0, x0]
    surrounding = window_sum - blob_areas

    keep_ids = idx[surrounding <= isolation_density_threshold]
    if keep_ids.size == 0:
        return gray.copy()

    remove_mask = np.isin(labels, keep_ids)
    result = gray.copy()
    result[remove_mask] = median[remove_mask]
    return result


def assess_image_quality(gray: np.ndarray) -> ImageQuality:
    return ImageQuality(
        brightness=float(gray.mean()),
        illumination_variation=estimate_illumination_variation(gray),
        sharpness=float(cv2.Laplacian(gray, cv2.CV_64F).var()),
        speckle=estimate_speckle(gray),
        skew_angle=estimate_skew_angle(gray),
        orientation=estimate_orientation(gray),
    )


def estimate_orientation(gray: np.ndarray) -> int:
    # Tesseract's OSD reads its own text-orientation model rather than
    # guessing from raw pixel counts, so it isn't fooled by non-text scan
    # artifacts (ruling lines, speckle) the way a morphology-based heuristic
    # is -- and it can tell apart all four rotations, not just 0 vs 90.
    # "rotate" is already the degrees to rotate clockwise to make the page
    # upright, matching correct_orientation()'s convention.
    try:
        osd = pytesseract.image_to_osd(gray, output_type=pytesseract.Output.DICT)
    except pytesseract.TesseractError:
        # Too little text to determine orientation (e.g. a near-blank page)
        # -- assume upright rather than fail the page.
        return 0

    if osd["orientation_conf"] < ORIENTATION_MIN_CONFIDENCE:
        return 0

    return int(osd["rotate"])


def estimate_illumination_variation(gray: np.ndarray) -> float:
    background = cv2.GaussianBlur(
        gray,
        (0, 0),
        sigmaX=30,
        sigmaY=30,
    )
    return float(background.std())


def rotate_image(gray: np.ndarray, angle: float) -> np.ndarray:
    h, w = gray.shape[:2]
    center = (w / 2, h / 2)
    matrix = cv2.getRotationMatrix2D(center, angle, 1.0)
    return cv2.warpAffine(
        gray, matrix, (w, h),
        flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE,
    )

def correct_orientation(gray: np.ndarray, orientation: int) -> np.ndarray:
    if orientation == 0:
        return gray

    if orientation == 90:
        return cv2.rotate(gray, cv2.ROTATE_90_CLOCKWISE)

    if orientation == 180:
        return cv2.rotate(gray, cv2.ROTATE_180)

    if orientation == 270:
        return cv2.rotate(gray, cv2.ROTATE_90_COUNTERCLOCKWISE)

    raise ValueError(f"Invalid orientation: {orientation}")


def tier1_preprocess(
    gray: np.ndarray,
) -> tuple[np.ndarray, ImageQuality]:

    quality = assess_image_quality(gray)
    corrected = gray.copy()

    # Coarse: 0 / 90 / 180 / 270
    if quality.orientation != 0:
        corrected = correct_orientation(
            corrected,
            quality.orientation,
        )

    # Fine: e.g. 5.16 degrees
    skew_angle = estimate_skew_angle(corrected)

    if abs(skew_angle) > SKEW_FIX_THRESHOLD_DEG:
        corrected = rotate_image(
            corrected,
            skew_angle,
        )

    if quality.illumination_variation > ILLUMINATION_FIX_THRESHOLD:
        corrected = normalize_background(corrected)

    # Unconditional, not gated on quality.speckle -- remove_isolated_speckle
    # only ever touches pixels that are both tiny and isolated (see its own
    # docstring), so it's cheap (~15ms/page) and safe to always run rather
    # than needing a fragile "is this page noisy enough" threshold.
    corrected = remove_isolated_speckle(corrected)

    if quality.sharpness < SHARPEN_THRESHOLD:
        corrected = mild_sharpen(corrected)

    return corrected, quality


def normalize_background(gray: np.ndarray) -> np.ndarray:
    background = cv2.GaussianBlur(
        gray,
        (0, 0),
        sigmaX=30,
        sigmaY=30,
    )

    return cv2.divide(
        gray,
        background,
        scale=255,
    )


def mild_sharpen(gray: np.ndarray) -> np.ndarray:
    blurred = cv2.GaussianBlur(gray, (0, 0), 1.0)

    return cv2.addWeighted(
        gray,
        1.5,
        blurred,
        -0.5,
        0,
    )