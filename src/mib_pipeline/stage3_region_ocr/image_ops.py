# Low-level image-processing primitives shared by both page-level prep
# (region_ocr.py) and region-level quality assessment (recognition.py).
# Corrections only -- no assessment/scoring lives here.

from __future__ import annotations

import cv2
import numpy as np

# Skew
SKEW_FIX_THRESHOLD_DEG = 0.3

# estimate_page_skew_angle() -- Hough line detection, not minAreaRect over
# every foreground pixel. A page's own ruled lines/border give a far more
# reliable skew signal than a rect fit around every dark pixel, which a
# single large non-text blob (a border, a photo box, a damage artifact) can
# dominate and throw off entirely (confirmed on MIB-000073 page 5: an
# unfiltered fit locked onto a border component spanning nearly the whole
# page instead of the actual text). Validated independently against page 5
# with this exact approach before integrating it here.
PAGE_SKEW_CANNY_LOW = 40
PAGE_SKEW_CANNY_HIGH = 130
PAGE_SKEW_HOUGH_THRESHOLD = 55
PAGE_SKEW_MAX_LINE_GAP_PX = 35
PAGE_SKEW_MIN_LINE_LENGTH_PX = 100
PAGE_SKEW_MAX_ANGLE_DEG = 18.0  # steeper than this isn't a page-skew line
PAGE_SKEW_MIN_ANGLE_DEG = 1.5  # near-perfectly-horizontal lines need no correction
PAGE_SKEW_ANGLE_BIN_DEG = 0.75
PAGE_SKEW_CLUSTER_TOLERANCE_DEG = 1.5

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


def estimate_skew_angle(gray: np.ndarray) -> float:
    # Region-scale only (see estimate_page_skew_angle for whole-page use).
    # Standard minAreaRect approach: threshold foreground, fit a rotated
    # rect around it, read off the angle -- a small region crop is already
    # tightly bounded, so it isn't at risk of a large non-text blob
    # dominating the fit the way a whole page is.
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


def _weighted_median(values: np.ndarray, weights: np.ndarray) -> float:
    order = np.argsort(values)
    values, weights = values[order], weights[order]
    cumulative = np.cumsum(weights)
    midpoint = cumulative[-1] / 2
    return float(values[np.searchsorted(cumulative, midpoint)])


def estimate_page_skew_angle(gray: np.ndarray) -> float:
    blurred = cv2.GaussianBlur(gray, (3, 3), 0)
    edges = cv2.Canny(blurred, PAGE_SKEW_CANNY_LOW, PAGE_SKEW_CANNY_HIGH)
    lines = cv2.HoughLinesP(
        edges, rho=1, theta=np.pi / 1800, threshold=PAGE_SKEW_HOUGH_THRESHOLD,
        minLineLength=max(120, gray.shape[1] // 7), maxLineGap=PAGE_SKEW_MAX_LINE_GAP_PX,
    )
    if lines is None:
        return 0.0

    angles, weights = [], []
    for x1, y1, x2, y2 in lines.reshape(-1, 4):
        length = float(np.hypot(x2 - x1, y2 - y1))
        if length < PAGE_SKEW_MIN_LINE_LENGTH_PX:
            continue
        angle = float(np.degrees(np.arctan2(y2 - y1, x2 - x1)))
        if not (-PAGE_SKEW_MAX_ANGLE_DEG <= angle <= PAGE_SKEW_MAX_ANGLE_DEG):
            continue
        if abs(angle) < PAGE_SKEW_MIN_ANGLE_DEG:
            continue
        angles.append(angle)
        weights.append(length)
    if not angles:
        return 0.0

    # Cluster by angle (longer lines count more), then take the weighted
    # median within whichever cluster has the most total line length --
    # the page's own dominant ruled-line/border angle.
    bins: dict[int, float] = {}
    for angle, weight in zip(angles, weights):
        b = round(angle / PAGE_SKEW_ANGLE_BIN_DEG)
        bins[b] = bins.get(b, 0.0) + weight
    target = max(bins, key=bins.get) * PAGE_SKEW_ANGLE_BIN_DEG

    selected = [(a, w) for a, w in zip(angles, weights) if abs(a - target) <= PAGE_SKEW_CLUSTER_TOLERANCE_DEG]
    selected_angles, selected_weights = zip(*selected)
    return _weighted_median(np.array(selected_angles), np.array(selected_weights))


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


def estimate_illumination_variation(gray: np.ndarray) -> float:
    background = cv2.GaussianBlur(gray, (0, 0), sigmaX=30, sigmaY=30)
    return float(background.std())


def rotate_image(gray: np.ndarray, angle: float) -> np.ndarray:
    # Region-scale only (see rotate_page for whole-page use). Keeps the
    # same canvas size -- a region crop is already tightly bounded around
    # its own content, so there's nothing outside it worth preserving.
    h, w = gray.shape[:2]
    center = (w / 2, h / 2)
    matrix = cv2.getRotationMatrix2D(center, angle, 1.0)
    return cv2.warpAffine(
        gray, matrix, (w, h),
        flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE,
    )


def rotate_page(gray: np.ndarray, angle: float) -> np.ndarray:
    # Pairs with estimate_page_skew_angle. Expands the canvas to fit the
    # whole rotated page instead of cropping corners against the original
    # frame, and pads with white rather than replicating edge pixels.
    # LINEAR, not CUBIC -- confirmed on a real page (MIB-000073 page 5,
    # angle validated correct via Hough line visualization) that CUBIC
    # still dilutes already-faint text enough to lose it from detection
    # (4 regions vs 10 with LINEAR, matching/beating the unrotated
    # baseline of 9 -- see region_ocr._light_prep for why this also has
    # to run before speckle-removal/sharpening, not after).
    h, w = gray.shape[:2]
    center = (w / 2, h / 2)
    matrix = cv2.getRotationMatrix2D(center, angle, 1.0)

    cos, sin = abs(matrix[0, 0]), abs(matrix[0, 1])
    new_w = int(h * sin + w * cos)
    new_h = int(h * cos + w * sin)
    matrix[0, 2] += new_w / 2 - center[0]
    matrix[1, 2] += new_h / 2 - center[1]

    return cv2.warpAffine(
        gray, matrix, (new_w, new_h),
        flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=255,
    )


def normalize_background(gray: np.ndarray) -> np.ndarray:
    background = cv2.GaussianBlur(gray, (0, 0), sigmaX=30, sigmaY=30)
    return cv2.divide(gray, background, scale=255)


def mild_sharpen(gray: np.ndarray) -> np.ndarray:
    blurred = cv2.GaussianBlur(gray, (0, 0), 1.0)
    return cv2.addWeighted(gray, 1.5, blurred, -0.5, 0)
