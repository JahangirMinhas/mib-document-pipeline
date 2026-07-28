from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pymupdf


# Render a specific page of a PDF to an image using PyMuPDF
def render_page(pdf_path: Path, page_number: int, dpi: int = 300) -> np.ndarray:

    with pymupdf.open(pdf_path) as doc:
        # Get the specific page (page_number is 1-based)
        page = doc[page_number - 1]

        # Get the pixmap of the page at the specified DPI
        pix = page.get_pixmap(dpi=dpi, alpha=False, colorspace=pymupdf.csRGB)

        # Convert the pixmap to a NumPy array with 3 channels (RGB)
        image = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, pix.n)

        # Convert the image to BGR format for OpenCV compatibility
        if pix.n == 3:
            image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)

        # If the image has an alpha channel (4 channels), convert it to BGR format
        elif pix.n == 4:
            image = cv2.cvtColor(image, cv2.COLOR_RGBA2BGR)

        return np.ascontiguousarray(image)