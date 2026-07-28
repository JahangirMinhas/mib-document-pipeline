from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pymupdf

from mib_pipeline.models import (
    TextRegion,
)


def draw_regions(
    image: np.ndarray,
    regions: tuple[TextRegion, ...],
) -> np.ndarray:

    output = image.copy()

    for index, region in enumerate(
        regions,
        start=1,
    ):
        cv2.rectangle(
            output,
            (
                region.x,
                region.y,
            ),
            (
                region.x
                + region.width,
                region.y
                + region.height,
            ),
            (0, 0, 255),
            3,
        )

        cv2.putText(
            output,
            str(index),
            (
                region.x,
                max(
                    20,
                    region.y - 5,
                ),
            ),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 0, 255),
            2,
        )

    return output


def save_debug_pdf(
    images: list[
        tuple[str, np.ndarray]
    ],
    output_path: Path,
) -> None:

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    document = pymupdf.open()

    for title, image in images:

        if image.ndim == 2:
            encoded_image = image
        else:
            encoded_image = image

        success, buffer = cv2.imencode(
            ".png",
            encoded_image,
        )

        if not success:
            continue

        pixmap = pymupdf.Pixmap(
            buffer.tobytes()
        )

        page = document.new_page(
            width=pixmap.width,
            height=pixmap.height + 50,
        )

        page.insert_text(
            (20, 30),
            title,
            fontsize=18,
        )

        page.insert_image(
            pymupdf.Rect(
                0,
                50,
                pixmap.width,
                pixmap.height + 50,
            ),
            pixmap=pixmap,
        )

    document.save(
        output_path
    )

    document.close()