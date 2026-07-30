from __future__ import annotations

import cv2
import numpy as np

from mib_pipeline.models import RegionQuality
from .image_quality import estimate_skew_angle, estimate_speckle, remove_isolated_speckle, rotate_image

FAINT_CONTRAST_THRESHOLD = 25

# Laplacian variance scales with edge density, and a tightly-cropped single
# text line packs far more edge per pixel than a whole page -- reusing
# image_quality.SHARPEN_THRESHOLD's page-scale value (50) here meant almost
# nothing ever qualified as "blurry" (empirically, only 3/173 real line
# crops from data/train/MIB-000078/79/80/81/82/83/84/85/547/548/014 scored
# below 50; the actual distribution's 10th percentile alone is ~281). 300
# sits just below that 10th percentile -- flags the genuinely-in-the-tail
# crops instead of firing on essentially nothing. Revisit against
# train_labels.csv once more examples are available.
BLUR_VARIANCE_THRESHOLD = 300

# Same units bug as image_quality.estimate_speckle used to have doesn't
# apply here (that's already fixed), but the FRACTION scale is different at
# crop size vs. page size -- a crop's small pixel count makes the fraction
# far noisier/higher for the same underlying noise level. Empirically, real
# line crops from the same 11-PDF sample above range 0.0 (bottom half of
# crops have literally zero anomalous pixels) up to ~0.11, with the 75th
# percentile at ~0.029 -- 0.03 flags roughly the top quartile as "worth
# escalating to alternate binarization variants" in needs_retry(). Removal
# itself (remove_isolated_speckle, below) runs unconditionally regardless
# of this flag, so getting it slightly wrong costs retry-budget efficiency,
# not correctness. Revisit against train_labels.csv once more examples are
# available.
NOISY_SPECKLE_THRESHOLD = 0.03
SMALL_TEXT_HEIGHT_PX = 15  # below this, upscale before retrying OCR

# A rotated stamp or biometric slip can be tilted independent of the page's
# own (already-corrected) skew -- same threshold tier1 uses for the page.
LOCAL_SKEW_FIX_THRESHOLD_DEG = 0.3

# Below this fraction of foreground pixels sitting in glyph-shaped connected
# components, treat the crop as unlikely to be real text (a photo/graphic
# fragment or pure scan noise) rather than degraded text. Retrying OCR on
# it would just spend the retry budget on something no preprocessing fixes.
TEXT_LIKELIHOOD_THRESHOLD = 0.15

# Glyph shape bounds, relative to the line's own bbox height (known from
# Tesseract's own box) -- covers everything from 'i'/'l' slivers to 'm'/'w'.
GLYPH_MIN_HEIGHT_RATIO = 0.25
GLYPH_MAX_HEIGHT_RATIO = 1.4
GLYPH_MIN_ASPECT = 0.08
GLYPH_MAX_ASPECT = 4.0

# A crop's border margin is background, not glyph (see processor._crop's
# padding) -- if that background reads dark, Tesseract (which assumes dark
# text on a light background) needs the crop inverted first.
INVERTED_BORDER_BRIGHTNESS_THRESHOLD = 110.0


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

    # Unconditional, like tier1's page-level pass -- see
    # remove_isolated_speckle's docstring for why gating isn't needed.
    result = remove_isolated_speckle(result)

    if quality.blurry:
        sharpen_kernel = np.array([[0, -1, 0], [-1, 5, -1], [0, -1, 0]])
        result = cv2.filter2D(result, -1, sharpen_kernel)

    if quality.small_text:
        result = cv2.resize(result, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)

    return result
