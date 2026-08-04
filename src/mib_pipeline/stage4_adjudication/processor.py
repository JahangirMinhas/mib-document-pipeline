# This is the entry point for stage 4 -- it takes one case's pages (from
# pipeline.py) and will turn them into a final adjudication. Input: the
# case's PDF path and its pages (each page's stage2 result plus its OCR
# words, if it has any). Output: not finished yet -- for now, the case_id
# and each page's own extracted data (fields, plus registry_status,
# adjudicator_finding, packet_receipt_date -- whichever apply) tagged by
# page type, which is what merge.py will need next to drop decoy pages and
# resolve conflicts between pages.

from __future__ import annotations

from pathlib import Path

from mib_pipeline.models import OCRTextItem, PageResult, PageType

from .extraction import extract_field_value


# The main function for this file.
def process_case(
    pdf_path: Path,
    pages: list[tuple[PageResult, tuple[OCRTextItem, ...] | None]],
) -> tuple[str, list[tuple[PageType, dict[str, str]]]]:
    case_id = Path(pdf_path).stem
    page_fields = [
        (page_result.page_type, extract_field_value(pdf_path, page_result, ocr_items))
        for page_result, ocr_items in pages
    ]
    return case_id, page_fields
