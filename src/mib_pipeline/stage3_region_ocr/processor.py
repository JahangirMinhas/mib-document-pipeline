# This is the entry point for stage 3 -- it takes one OCR-routed page and
# returns every text item found on it, positioned in page coordinates.

from __future__ import annotations

from pathlib import Path

import cv2

from mib_pipeline.models import VisualResult
from mib_pipeline.stage1_ingestion.renderer import extract_page_image

from .region_ocr import extract_text_items


def process_visual_page(pdf_path: Path, page_number: int) -> VisualResult:
    bgr = extract_page_image(pdf_path, page_number)
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)

    text_items, skew_angle = extract_text_items(gray)
    ocr_score = (
        sum(item.confidence for item in text_items) / len(text_items)
        if text_items else 0.0
    )

    return VisualResult(
        page_number=page_number,
        text_items=text_items,
        deskew_angle=skew_angle,
        ocr_score=ocr_score,
    )
