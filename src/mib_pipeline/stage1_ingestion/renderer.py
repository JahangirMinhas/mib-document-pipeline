from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pymupdf


# Pages routed to OCR are, in this packet format, a single embedded raster
# XObject covering the full page, with the page's footer (and in adversarial
# packets, injected instruction text) added on top as a *separate* vector
# text layer. Rasterizing the whole page (e.g. via PyMuPDF's get_pixmap)
# would flatten both together, mixing that always-upright footer in with
# whatever rotation the scanned content actually has -- there's no single
# page-level rotation that fixes the scan without also breaking the
# (already-correct) footer. Pulling the embedded image out directly
# sidesteps that: orientation detection/correction then only ever sees the
# actual scan, and OCR never sees the footer/injection text at all.
#
# dpi=200, not 300: pixel count (and therefore every downstream OpenCV/OCR
# op's cost) scales with dpi^2, so 300->200 cuts compute by more than half
# (2.25x fewer pixels). At 200 dpi an 8pt label (the smallest font size seen
# in these packets) still renders ~22px tall, comfortably above the ~20px
# floor OCR engines generally need. Validate empirically against
# train_labels.csv before trusting this on the full dataset -- if extraction
# accuracy drops meaningfully at 200 vs 300, raise it back up for the
# specific page types/fields that need it rather than globally.
def extract_page_image(pdf_path: Path, page_number: int, dpi: int = 200) -> np.ndarray:
    with pymupdf.open(pdf_path) as doc:
        page = doc[page_number - 1]
        images = page.get_images(full=True)
        if not images:
            raise ValueError(f"page {page_number} of {pdf_path.name} has no embedded image")

        # A page can carry more than one image (e.g. a small stamp graphic
        # dropped onto an otherwise-native page) -- the one we want is
        # whichever is actually the scanned page content, so pick the
        # largest by placed area rather than assuming images[0].
        xref, bbox = max(
            ((img[0], page.get_image_bbox(img)) for img in images),
            key=lambda pair: pair[1].get_area(),
        )

        raw = np.frombuffer(doc.extract_image(xref)["image"], dtype=np.uint8)
        image = cv2.imdecode(raw, cv2.IMREAD_COLOR)

        # Extracted at the image's native embedded resolution, not `dpi` --
        # rescale onto the ~200dpi pixel grid every downstream threshold/
        # kernel size in stage 3 is tuned around.
        target_w = round(bbox.width * dpi / 72)
        target_h = round(bbox.height * dpi / 72)
        if (image.shape[1], image.shape[0]) != (target_w, target_h):
            image = cv2.resize(image, (target_w, target_h), interpolation=cv2.INTER_CUBIC)

        return np.ascontiguousarray(image)