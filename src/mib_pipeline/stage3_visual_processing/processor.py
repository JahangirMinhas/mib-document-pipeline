from __future__ import annotations

from pathlib import Path

import cv2

from mib_pipeline.models import OCRTextItem, VisualResult
from mib_pipeline.stage1_ingestion.renderer import render_page

from .debug_output import draw_regions, save_debug_pdf
from .image_analysis import analyze_image, analyze_region, detect_horizontal_bands
from .ocr import run_ocr
from .ocr_quality import score_ocr
from .preprocess import deskew, mild_contrast, preprocess_region, to_grayscale, correct_horizontal_band_displacement
from .regions import detect_text_regions
from mib_pipeline.stage3_visual_processing import regions


GOOD_OCR_SCORE = 0.75
REGION_RETRY_SCORE = 0.55


def merge_items(
    first: tuple[OCRTextItem, ...],
    second: tuple[OCRTextItem, ...],
) -> tuple[OCRTextItem, ...]:

    output = list(first)

    for candidate in second:
        duplicate = False

        cx = (candidate.x0 + candidate.x1) / 2
        cy = (candidate.y0 + candidate.y1) / 2

        for existing in output:
            ex = (existing.x0 + existing.x1) / 2
            ey = (existing.y0 + existing.y1) / 2

            if (
                candidate.text.lower() == existing.text.lower()
                and abs(cx - ex) < 20
                and abs(cy - ey) < 15
            ):
                duplicate = True
                break

        if not duplicate:
            output.append(candidate)

    return tuple(output)


def process_visual_page(
    pdf_path: Path,
    page_number: int,
    debug_dir: Path | None = None,
) -> VisualResult:

    image = render_page(pdf_path, page_number, dpi=300)
    gray = to_grayscale(image)

    page_quality = analyze_image(gray)
    working_image = image

    bands = detect_horizontal_bands(gray)

    for band in bands:
        print(band)

    corrected = correct_horizontal_band_displacement(gray, bands)
    
    if debug_dir is not None:

        debug_path = (
            debug_dir
            / f"{pdf_path.stem}_page_{page_number}_visual_debug.pdf"
        )

        save_debug_pdf(
            [
                ("1 - Original rendered page", image),
                ("2 - Corrected Bands page", corrected),
            ],
            debug_path,
        )
    return

    # Deskew only when the detected angle is meaningful but still plausible
    if 0.3 <= abs(page_quality.skew_angle) <= 7.0:
        working_image = deskew(image, page_quality.skew_angle)

    working_gray = to_grayscale(working_image)
    normalized = mild_contrast(working_gray)

    # Run cheap whole-page OCR first
    whole_items = run_ocr(normalized, psm=3)
    whole_score = score_ocr(whole_items)

    regions = detect_text_regions(normalized)

    combined_items = whole_items
    processed_preview = working_image.copy()

    # Only run more expensive region OCR when whole-page OCR is weak
    if whole_score < GOOD_OCR_SCORE:
        for region in regions:
            crop = working_gray[
                region.y : region.y + region.height,
                region.x : region.x + region.width,
            ]

            quality = analyze_region(crop)
            processed = preprocess_region(crop, quality)

            # PSM 6 is suited to discovered text blocks
            region_items = run_ocr(
                processed,
                psm=6,
                x_offset=region.x,
                y_offset=region.y,
            )

            region_score = score_ocr(region_items)

            # Retry weak regions using sparse-text mode on the original crop
            if region_score < REGION_RETRY_SCORE:
                retry_items = run_ocr(
                    crop,
                    psm=11,
                    x_offset=region.x,
                    y_offset=region.y,
                )

                retry_score = score_ocr(retry_items)

                if retry_score > region_score:
                    region_items = retry_items

            combined_items = merge_items(combined_items, region_items)

            # Put the processed crop back into the debug preview
            debug_crop = processed

            if debug_crop.ndim == 2:
                debug_crop = cv2.cvtColor(debug_crop, cv2.COLOR_GRAY2BGR)

            debug_crop = cv2.resize(
                debug_crop,
                (region.width, region.height),
            )

            processed_preview[
                region.y : region.y + region.height,
                region.x : region.x + region.width,
            ] = debug_crop

    final_score = score_ocr(combined_items)

    if debug_dir is not None:
        region_view = draw_regions(working_image, regions)

        debug_path = (
            debug_dir
            / f"{pdf_path.stem}_page_{page_number}_visual_debug.pdf"
        )

        save_debug_pdf(
            [
                ("1 - Original rendered page", image),
                ("2 - Deskewed page", working_image),
                ("3 - Mild contrast normalization", normalized),
                ("4 - Automatically detected text regions", region_view),
                ("5 - Region-adaptive preprocessing", processed_preview),
            ],
            debug_path,
        )

    return VisualResult(
        page_number=page_number,
        text_items=combined_items,
        rotation_applied=0,
        deskew_angle=page_quality.skew_angle,
        ocr_score=final_score,
    )