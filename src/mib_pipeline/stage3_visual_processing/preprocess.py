from __future__ import annotations

import cv2
import numpy as np


def to_grayscale(
    image: np.ndarray,
) -> np.ndarray:
    if not isinstance(image, np.ndarray):
        raise TypeError(
            f"Expected numpy.ndarray, got {type(image).__name__}"
        )

    if image.ndim == 2:
        return image

    if image.ndim != 3:
        raise ValueError(
            f"Unexpected image shape: {image.shape}"
        )

    return cv2.cvtColor(
        image,
        cv2.COLOR_BGR2GRAY,
    )


def enhance_contrast(
    gray: np.ndarray,
) -> np.ndarray:
    clahe = cv2.createCLAHE(
        clipLimit=2.0,
        tileGridSize=(8, 8),
    )

    return clahe.apply(gray)


def detect_skew_angle(gray: np.ndarray) -> float:
    """
    Estimate small page skew from near-horizontal lines.

    Returns the angle that the document appears skewed by.
    """

    height, width = gray.shape

    # Downscale only for skew detection to save time.
    scale = min(
        1.0,
        1400.0 / max(height, width),
    )

    if scale < 1.0:
        small = cv2.resize(
            gray,
            None,
            fx=scale,
            fy=scale,
            interpolation=cv2.INTER_AREA,
        )
    else:
        small = gray

    edges = cv2.Canny(
        small,
        50,
        150,
        apertureSize=3,
    )

    lines = cv2.HoughLinesP(
        edges,
        rho=1,
        theta=np.pi / 180,
        threshold=80,
        minLineLength=max(
            80,
            small.shape[1] // 5,
        ),
        maxLineGap=20,
    )

    if lines is None:
        return 0.0

    # Works whether OpenCV gives:
    # (N, 1, 4) or (N, 4)
    lines = np.asarray(lines).reshape(-1, 4)

    angles: list[float] = []

    for x1, y1, x2, y2 in lines:
        angle = float(
            np.degrees(
                np.arctan2(
                    y2 - y1,
                    x2 - x1,
                )
            )
        )

        # Only small horizontal skew.
        if -7.0 <= angle <= 7.0:
            angles.append(angle)

    # Don't rotate based on one accidental line.
    if len(angles) < 3:
        return 0.0

    return float(np.median(angles))


def deskew(
    image: np.ndarray,
    angle: float,
) -> np.ndarray:
    if abs(angle) < 0.3:
        return image

    height, width = image.shape[:2]

    matrix = cv2.getRotationMatrix2D(
        (width / 2.0, height / 2.0),
        -angle,
        1.0,
    )

    return cv2.warpAffine(
        image,
        matrix,
        (width, height),
        flags=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=255,
    )

def rotate_image(
    image: np.ndarray,
    degrees: int,
) -> np.ndarray:
    if degrees == 0:
        return image

    if degrees == 90:
        return cv2.rotate(
            image,
            cv2.ROTATE_90_CLOCKWISE,
        )

    if degrees == 180:
        return cv2.rotate(
            image,
            cv2.ROTATE_180,
        )

    if degrees == 270:
        return cv2.rotate(
            image,
            cv2.ROTATE_90_COUNTERCLOCKWISE,
        )

    raise ValueError(
        f"Unsupported rotation: {degrees}"
    )