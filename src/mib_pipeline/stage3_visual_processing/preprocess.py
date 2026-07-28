from __future__ import annotations

import cv2
import numpy as np

from mib_pipeline.models import (
    BorderFragment,
    RegionQuality,
)


def to_grayscale(
    image: np.ndarray,
) -> np.ndarray:

    if not isinstance(
        image,
        np.ndarray,
    ):
        raise TypeError(
            f"Expected ndarray, got "
            f"{type(image).__name__}"
        )

    if image.ndim == 2:
        return image

    return cv2.cvtColor(
        image,
        cv2.COLOR_BGR2GRAY,
    )


def mild_contrast(
    gray: np.ndarray,
) -> np.ndarray:

    clahe = cv2.createCLAHE(
        clipLimit=1.5,
        tileGridSize=(8, 8),
    )

    return clahe.apply(gray)


def strong_contrast(
    gray: np.ndarray,
) -> np.ndarray:

    clahe = cv2.createCLAHE(
        clipLimit=3.0,
        tileGridSize=(8, 8),
    )

    return clahe.apply(gray)


def upscale(
    image: np.ndarray,
    factor: float = 1.5,
) -> np.ndarray:

    return cv2.resize(
        image,
        None,
        fx=factor,
        fy=factor,
        interpolation=cv2.INTER_CUBIC,
    )


def remove_speckles(
    gray: np.ndarray,
) -> np.ndarray:

    binary = cv2.threshold(
        gray,
        0,
        255,
        cv2.THRESH_BINARY_INV
        + cv2.THRESH_OTSU,
    )[1]

    count, labels, stats, _ = (
        cv2.connectedComponentsWithStats(
            binary,
            connectivity=8,
        )
    )

    cleaned = binary.copy()

    for index in range(1, count):
        area = stats[
            index,
            cv2.CC_STAT_AREA,
        ]

        # Extremely conservative.
        if area <= 3:
            cleaned[
                labels == index
            ] = 0

    return cv2.bitwise_not(
        cleaned
    )


def remove_gridlines(
    gray: np.ndarray,
) -> np.ndarray:

    binary = cv2.threshold(
        gray,
        0,
        255,
        cv2.THRESH_BINARY_INV
        + cv2.THRESH_OTSU,
    )[1]

    height, width = gray.shape

    horizontal_kernel = (
        cv2.getStructuringElement(
            cv2.MORPH_RECT,
            (
                max(40, width // 8),
                1,
            ),
        )
    )

    vertical_kernel = (
        cv2.getStructuringElement(
            cv2.MORPH_RECT,
            (
                1,
                max(40, height // 8),
            ),
        )
    )

    horizontal = cv2.morphologyEx(
        binary,
        cv2.MORPH_OPEN,
        horizontal_kernel,
    )

    vertical = cv2.morphologyEx(
        binary,
        cv2.MORPH_OPEN,
        vertical_kernel,
    )

    lines = cv2.bitwise_or(
        horizontal,
        vertical,
    )

    cleaned = cv2.subtract(
        binary,
        lines,
    )

    return cv2.bitwise_not(
        cleaned
    )


def deskew(
    image: np.ndarray,
    angle: float,
) -> np.ndarray:

    if abs(angle) < 0.3:
        return image

    height, width = image.shape[:2]

    matrix = (
        cv2.getRotationMatrix2D(
            (
                width / 2,
                height / 2,
            ),
            -angle,
            1.0,
        )
    )

    return cv2.warpAffine(
        image,
        matrix,
        (width, height),
        flags=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=255,
    )


def preprocess_region(
    gray: np.ndarray,
    quality: RegionQuality,
) -> np.ndarray:

    result = gray.copy()

    if quality.faint:
        result = strong_contrast(
            result
        )

    if quality.noisy:
        result = remove_speckles(
            result
        )


    if quality.small_text:
        result = upscale(
            result,
            factor=1.5,
        )

    return result

def correct_horizontal_band_displacement(
    gray: np.ndarray,
    fragments: tuple[BorderFragment, ...],
) -> np.ndarray:
    if not fragments:
        return gray.copy()

    reference_x = float(np.median([fragment.x for fragment in fragments]))
    corrected = gray.copy()

    for fragment in fragments:
        dx = int(round(reference_x - fragment.x))

        y0 = fragment.y0
        y1 = fragment.y1 + 1

        band = gray[y0:y1, :]
        shifted = np.full_like(band, 255)

        if dx > 0:
            shifted[:, dx:] = band[:, :-dx]

        elif dx < 0:
            shift = abs(dx)
            shifted[:, :-shift] = band[:, shift:]

        else:
            shifted = band.copy()

        corrected[y0:y1, :] = shifted

    return corrected