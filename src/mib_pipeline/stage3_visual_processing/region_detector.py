from __future__ import annotations

import cv2
import numpy as np


Box = tuple[int, int, int, int]


def detect_text_regions(
    gray: np.ndarray,
    max_regions: int = 6,
) -> tuple[Box, ...]:

    binary = cv2.adaptiveThreshold(
        gray,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV,
        31,
        15,
    )

    kernel = cv2.getStructuringElement(
        cv2.MORPH_RECT,
        (25, 3),
    )

    connected = cv2.morphologyEx(
        binary,
        cv2.MORPH_CLOSE,
        kernel,
    )

    contours, _ = cv2.findContours(
        connected,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE,
    )

    height, width = gray.shape
    page_area = height * width

    regions: list[Box] = []

    for contour in contours:
        x, y, w, h = cv2.boundingRect(
            contour
        )

        area = w * h

        if area < 1000:
            continue

        if area > page_area * 0.70:
            continue

        if w < 50 or h < 12:
            continue

        padding = 20

        x0 = max(0, x - padding)
        y0 = max(0, y - padding)

        x1 = min(
            width,
            x + w + padding,
        )

        y1 = min(
            height,
            y + h + padding,
        )

        regions.append(
            (
                x0,
                y0,
                x1 - x0,
                y1 - y0,
            )
        )

    regions.sort(
        key=lambda box: box[2] * box[3],
        reverse=True,
    )

    return tuple(
        regions[:max_regions]
    )