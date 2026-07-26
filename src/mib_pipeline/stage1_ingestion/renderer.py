from __future__ import annotations

from pathlib import Path

import pymupdf


def render_page(pdf_path: Path, page_number: int, dpi: int = 150) -> bytes:
    
    if dpi <= 0:
        raise ValueError("dpi must be greater than 0")

    with pymupdf.open(pdf_path) as doc:
        if page_number < 1 or page_number > len(doc):
            raise ValueError(
                f"Page {page_number} does not exist in {pdf_path.name}. "
                f"PDF contains {len(doc)} page(s)."
            )

        page = doc[page_number - 1]

        pixmap = page.get_pixmap(
            dpi=dpi,
            alpha=False,
        )

        return pixmap.tobytes("png")