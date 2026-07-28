from __future__ import annotations

import cv2
import numpy as np

from mib_pipeline.models import TextRegion


def detect_text_regions(
    gray: np.ndarray,
    max_regions: int = 12,
) -> tuple[TextRegion, ...]:

    detection_image = (
        cv2.createCLAHE(
            clipLimit=1.5,
            tileGridSize=(8, 8),
        ).apply(gray)
    )

    binary = cv2.adaptiveThreshold(
        detection_image,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV,
        31,
        15,
    )

    # Join characters into words/lines.
    kernel = (
        cv2.getStructuringElement(
            cv2.MORPH_RECT,
            (21, 3),
        )
    )

    connected = cv2.dilate(
        binary,
        kernel,
        iterations=1,
    )

    contours, _ = cv2.findContours(
        connected,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE,
    )

    page_height, page_width = (
        gray.shape
    )

    page_area = (
        page_height
        * page_width
    )

    boxes: list[
        TextRegion
    ] = []

    for contour in contours:
        x, y, w, h = (
            cv2.boundingRect(
                contour
            )
        )

        area = w * h

        if area < 700:
            continue

        if area > page_area * 0.50:
            continue

        if w < 40 or h < 10:
            continue

        padding = 15

        x0 = max(
            0,
            x - padding,
        )

        y0 = max(
            0,
            y - padding,
        )

        x1 = min(
            page_width,
            x + w + padding,
        )

        y1 = min(
            page_height,
            y + h + padding,
        )

        boxes.append(
            TextRegion(
                x=x0,
                y=y0,
                width=x1 - x0,
                height=y1 - y0,
            )
        )

    boxes.sort(
        key=lambda region:
        region.width
        * region.height,
        reverse=True,
    )

    return tuple(
        boxes[:max_regions]
    )