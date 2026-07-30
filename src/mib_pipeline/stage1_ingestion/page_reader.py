from __future__ import annotations

from pathlib import Path

import pymupdf

from mib_pipeline.models import PacketData, PageData, TextItem
from mib_pipeline.stage1_ingestion.page_metrics import get_largest_image_area_ratio


class PacketReadError(Exception):
    """Raised when a PDF can't be opened or parsed.
    Callers should catch this per-job and skip the case (missing-case
    penalty) rather than let one bad file crash the whole batch."""


def _is_offpage(x0: float, y0: float, x1: float, y1: float, width: float, height: float, tolerance: float = 1.0) -> bool:
    # Text positioned outside the visible page rect is untrusted per the field manual
    return x0 < -tolerance or y0 < -tolerance or x1 > width + tolerance or y1 > height + tolerance


def _extract_text_items(page: pymupdf.Page) -> tuple[TextItem, ...]:
    # get_text("dict") gives span-level color + font size, which "words" does not --
    # needed to spot white-on-white / hidden text downstream. Granularity drops from
    # word to span, but line-level label matching in stage 4 doesn't need word bboxes.
    width, height = page.rect.width, page.rect.height
    items: list[TextItem] = []

    page_dict = page.get_text("dict")
    for block_no, block in enumerate(page_dict.get("blocks", [])):
        if block.get("type") != 0:  # 0 = text, 1 = image
            continue
        for line_no, line in enumerate(block.get("lines", [])):
            for span_no, span in enumerate(line.get("spans", [])):
                text = span.get("text", "")
                if not text.strip():
                    continue
                x0, y0, x1, y1 = span["bbox"]
                items.append(
                    TextItem(
                        text=text,
                        x0=float(x0),
                        y0=float(y0),
                        x1=float(x1),
                        y1=float(y1),
                        block_no=block_no,
                        line_no=line_no,
                        span_no=span_no,
                        color=int(span.get("color", 0)),
                        font_size=float(span.get("size", 0.0)),
                        is_offpage=_is_offpage(x0, y0, x1, y1, width, height),
                    )
                )
    return tuple(items)


def _read_page(page: pymupdf.Page) -> PageData:
    native_text = page.get_text("text") or ""
    images = page.get_images(full=True)

    return PageData(
        page_number=page.number + 1,
        width=float(page.rect.width),
        height=float(page.rect.height),
        rotation=int(page.rotation),
        native_text=native_text,
        native_text_chars=len(native_text),
        word_count=len(native_text.split()),
        image_count=len(images),
        largest_image_area_ratio=get_largest_image_area_ratio(page),
        text_items=_extract_text_items(page),
    )


def read_packet(pdf_path: Path) -> PacketData:
    try:
        doc = pymupdf.open(pdf_path)
    except Exception as exc:
        raise PacketReadError(f"Failed to open {pdf_path.name}: {exc}") from exc

    try:
        pages: list[PageData] = []
        for page in doc:
            try:
                pages.append(_read_page(page))
            except Exception as exc:
                raise PacketReadError(
                    f"Failed to read page {page.number + 1} of {pdf_path.name}: {exc}"
                ) from exc

        return PacketData(
            filename=pdf_path.name,
            pdf_path=pdf_path,
            page_count=len(pages),
            pages=tuple(pages),
        )
    finally:
        doc.close()