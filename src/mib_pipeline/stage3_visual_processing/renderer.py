from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pymupdf


def render_page(
    pdf_path: Path,
    page_number: int,
    dpi: int = 250,
) -> np.ndarray:

    with pymupdf.open(pdf_path) as doc:
        page = doc[page_number - 1]

        pix = page.get_pixmap(
            dpi=dpi,
            alpha=False,
        )

        image = np.frombuffer(
            pix.samples,
            dtype=np.uint8,
        )

        image = image.reshape(
            pix.height,
            pix.width,
            pix.n,
        )

        # PyMuPDF gives RGB; OpenCV expects BGR.
        if pix.n == 3:
            image = cv2.cvtColor(
                image,
                cv2.COLOR_RGB2BGR,
            )

        elif pix.n == 4:
            image = cv2.cvtColor(
                image,
                cv2.COLOR_RGBA2BGR,
            )

        return image