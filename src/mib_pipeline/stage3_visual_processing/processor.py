from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from mib_pipeline.models import (
    OCRTextItem,
    VisualResult,
)
from mib_pipeline.stage1_ingestion.renderer import (
    render_page,
)

from .ocr import run_ocr
from .preprocess import (
    deskew,
    detect_skew_angle,
    enhance_contrast,
    rotate_image,
    to_grayscale,
)
from .quality import score_ocr
from .region_detector import detect_text_regions


GOOD_SCORE = 0.78
ACCEPTABLE_SCORE = 0.68
BAD_SCORE = 0.50


@dataclass(frozen=True)
class OCRAttempt:
    items: tuple[OCRTextItem, ...]
    score: float
    method: str
    rotation: int = 0


def attempt(
    image: np.ndarray,
    *,
    psm: int,
    method: str,
    thresholding_method: int | None = None,
    rotation: int = 0,
) -> OCRAttempt:

    items = run_ocr(
        image,
        psm=psm,
        thresholding_method=thresholding_method,
    )

    return OCRAttempt(
        items=items,
        score=score_ocr(items),
        method=method,
        rotation=rotation,
    )


def merge_items(
    first: tuple[OCRTextItem, ...],
    second: tuple[OCRTextItem, ...],
) -> tuple[OCRTextItem, ...]:

    output = list(first)

    for candidate in second:
        duplicate = False

        candidate_x = (
            candidate.x0 + candidate.x1
        ) / 2

        candidate_y = (
            candidate.y0 + candidate.y1
        ) / 2

        for existing in output:
            existing_x = (
                existing.x0 + existing.x1
            ) / 2

            existing_y = (
                existing.y0 + existing.y1
            ) / 2

            close = (
                abs(candidate_x - existing_x) < 20
                and
                abs(candidate_y - existing_y) < 12
            )

            same_text = (
                candidate.text.lower()
                ==
                existing.text.lower()
            )

            if close and same_text:
                duplicate = True
                break

        if not duplicate:
            output.append(candidate)

    return tuple(output)


def orientation_fallback(
    image: np.ndarray,
) -> OCRAttempt:

    # Downsample orientation tests.
    # We don't need full resolution merely to determine direction.
    height, width = image.shape[:2]

    scale = min(
        1.0,
        1400.0 / max(height, width),
    )

    if scale < 1.0:
        import cv2

        probe = cv2.resize(
            image,
            None,
            fx=scale,
            fy=scale,
            interpolation=cv2.INTER_AREA,
        )
    else:
        probe = image

    best: OCRAttempt | None = None

    for rotation in (
        0,
        90,
        180,
        270,
    ):
        rotated = rotate_image(
            probe,
            rotation,
        )

        gray = to_grayscale(
            rotated
        )

        result = attempt(
            gray,
            psm=11,
            method=f"orientation_{rotation}",
            rotation=rotation,
        )

        if (
            best is None
            or result.score > best.score
        ):
            best = result

    assert best is not None

    # Re-run only the winning orientation
    # at full resolution.
    full_image = rotate_image(
        image,
        best.rotation,
    )

    full_gray = to_grayscale(
        full_image
    )

    return attempt(
        full_gray,
        psm=11,
        method="orientation_fallback",
        rotation=best.rotation,
    )


def region_fallback(
    image: np.ndarray,
) -> tuple[OCRTextItem, ...]:

    gray = to_grayscale(
        image
    )

    regions = detect_text_regions(
        gray,
        max_regions=6,
    )

    combined: tuple[
        OCRTextItem, ...
    ] = ()

    for x, y, width, height in regions:

        crop = gray[
            y:y + height,
            x:x + width,
        ]

        items = run_ocr(
            crop,
            psm=6,
            x_offset=x,
            y_offset=y,
        )

        combined = merge_items(
            combined,
            items,
        )

    return combined


def process_visual_page(
    pdf_path: Path,
    page_number: int,
) -> VisualResult:

    # -------------------------
    # Render
    # -------------------------

    image = render_page(
        pdf_path=pdf_path,
        page_number=page_number,
        dpi=300,
    )

    if not isinstance(
        image,
        np.ndarray,
    ):
        raise TypeError(
            "render_page() must return "
            f"numpy.ndarray, got {type(image).__name__}"
        )

    gray = to_grayscale(
        image
    )

    # -------------------------
    # Attempt 1
    # Normal Tesseract
    # -------------------------

    baseline = attempt(
        gray,
        psm=3,
        method="baseline_psm3",
    )

    if baseline.score >= GOOD_SCORE:
        return _finish(
            page_number,
            baseline,
            0.0,
        )

    # -------------------------
    # Deskew
    # -------------------------

    skew_angle = detect_skew_angle(
        gray
    )

    working_image = image

    if 0.3 <= abs(skew_angle) <= 7.0:
        working_image = deskew(
            image,
            skew_angle,
        )
    else:
        skew_angle = 0.0

    working_gray = to_grayscale(
        working_image
    )

    # -------------------------
    # Attempt 2
    # Deskew + form layout
    # -------------------------

    deskewed = attempt(
        working_gray,
        psm=6,
        method="deskew_psm6",
    )

    best = max(
        baseline,
        deskewed,
        key=lambda result: result.score,
    )

    if best.score >= GOOD_SCORE:
        return _finish(
            page_number,
            best,
            skew_angle,
        )

    # -------------------------
    # Attempt 3
    # Tesseract thresholding
    #
    # Verify thresholding_method
    # values against your installed
    # Tesseract build.
    # -------------------------

    threshold_attempt = attempt(
        working_gray,
        psm=11,
        method="threshold_psm11",
        thresholding_method=2,
    )

    if threshold_attempt.score > best.score:
        best = threshold_attempt

    if best.score >= ACCEPTABLE_SCORE:
        return _finish(
            page_number,
            best,
            skew_angle,
        )

    # -------------------------
    # Attempt 4
    # CLAHE
    # -------------------------

    contrast = enhance_contrast(
        working_gray
    )

    contrast_attempt = attempt(
        contrast,
        psm=11,
        method="clahe_psm11",
    )

    if contrast_attempt.score > best.score:
        best = contrast_attempt

    if best.score >= ACCEPTABLE_SCORE:
        return _finish(
            page_number,
            best,
            skew_angle,
        )

    # -------------------------
    # Attempt 5
    # Orientation
    # -------------------------

    if best.score < BAD_SCORE:

        oriented = orientation_fallback(
            working_image
        )

        if oriented.score > best.score:
            best = oriented

    # -------------------------
    # Attempt 6
    # Dynamic regions
    # -------------------------

    if best.score < ACCEPTABLE_SCORE:

        oriented_image = rotate_image(
            working_image,
            best.rotation,
        )

        region_items = region_fallback(
            oriented_image
        )

        combined = merge_items(
            best.items,
            region_items,
        )

        combined_score = score_ocr(
            combined
        )

        if combined_score > best.score:
            best = OCRAttempt(
                items=combined,
                score=combined_score,
                method="regions",
                rotation=best.rotation,
            )

    return _finish(
        page_number,
        best,
        skew_angle,
    )


def _finish(
    page_number: int,
    result: OCRAttempt,
    skew_angle: float,
) -> VisualResult:

    print(
        f"[ocr] best={result.method} "
        f"rotation={result.rotation} "
        f"deskew={skew_angle:.2f} "
        f"score={result.score:.3f}"
    )

    return VisualResult(
        page_number=page_number,
        text_items=result.items,
        rotation_applied=result.rotation,
        deskew_angle=skew_angle,
    )