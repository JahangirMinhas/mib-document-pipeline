from __future__ import annotations
from pathlib import Path

import cv2
import numpy as np

from mib_pipeline.models import BorderFragment, HorizontalBand, ImageQuality, RegionQuality
from mib_pipeline.stage3_visual_processing.debug_output import save_debug_pdf


def brightness_score(gray: np.ndarray) -> float:
    return float(np.mean(gray) / 255.0)


def contrast_score(gray: np.ndarray) -> float:
    return float(np.std(gray) / 128.0)


def blur_score(gray: np.ndarray) -> float:
    # Higher Laplacian variance generally means a sharper image
    variance = cv2.Laplacian(gray, cv2.CV_64F).var()

    return float(min(variance / 1000.0, 1.0))


def speckle_score(gray: np.ndarray) -> float:
    # Isolate dark components that may represent small speckles or noise
    _, binary = cv2.threshold(
        gray,
        0,
        255,
        cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU,
    )

    count, _, stats, _ = cv2.connectedComponentsWithStats(
        binary,
        connectivity=8,
    )

    if count <= 1:
        return 0.0

    tiny = 0

    for index in range(1, count):
        area = stats[index, cv2.CC_STAT_AREA]

        if 2 <= area <= 20:
            tiny += 1

    # Normalize speckle count relative to the image size
    page_area = gray.shape[0] * gray.shape[1]
    density = tiny / max(page_area / 10000, 1)

    return float(min(density / 20.0, 1.0))


def line_scores(gray: np.ndarray) -> tuple[float, float]:

    _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

    height, width = gray.shape

    # Use long, thin kernels to isolate horizontal and vertical structures
    horizontal_kernel = cv2.getStructuringElement(
        cv2.MORPH_RECT,
        (max(30, width // 15), 1),
    )

    vertical_kernel = cv2.getStructuringElement(
        cv2.MORPH_RECT,
        (1, max(30, height // 15)),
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

    total = max(float(height * width), 1.0)

    horizontal_score = np.count_nonzero(horizontal) / total
    vertical_score = np.count_nonzero(vertical) / total

    return (
        float(min(horizontal_score * 50, 1.0)),
        float(min(vertical_score * 50, 1.0)),
    )


def detect_skew_angle(gray: np.ndarray) -> float:

    height, width = gray.shape

    # Downscale large images to make line detection cheaper
    scale = min(1.0, 1400.0 / max(height, width))

    if scale < 1:
        probe = cv2.resize(
            gray,
            None,
            fx=scale,
            fy=scale,
            interpolation=cv2.INTER_AREA,
        )
    else:
        probe = gray

    edges = cv2.Canny(
        probe,
        50,
        150,
    )

    lines = cv2.HoughLinesP(
        edges,
        1,
        np.pi / 180,
        threshold=80,
        minLineLength=max(80, probe.shape[1] // 5),
        maxLineGap=20,
    )

    if lines is None:
        return 0.0

    lines = np.asarray(lines).reshape(-1, 4)

    angles: list[float] = []

    # Only near-horizontal lines are useful for estimating page skew
    for x1, y1, x2, y2 in lines:
        angle = float(
            np.degrees(
                np.arctan2(
                    y2 - y1,
                    x2 - x1,
                )
            )
        )

        if -8 <= angle <= 8:
            angles.append(angle)

    if len(angles) < 3:
        return 0.0

    return float(np.median(angles))


def analyze_image(gray: np.ndarray) -> ImageQuality:

    horizontal, vertical = line_scores(gray)

    return ImageQuality(
        brightness=brightness_score(gray),
        contrast=contrast_score(gray),
        blur=blur_score(gray),
        speckle=speckle_score(gray),
        skew_angle=detect_skew_angle(gray),
    )


def analyze_region(gray: np.ndarray) -> RegionQuality:

    quality = analyze_image(gray)
    height = gray.shape[0]

    # Convert continuous quality scores into preprocessing flags
    return RegionQuality(
        faint=quality.contrast < 0.35 or quality.brightness > 0.90,
        blurry=quality.blur < 0.12,
        noisy=quality.speckle > 0.45,
        small_text=height < 100,
    )


def _enhance_contrast(gray: np.ndarray, alpha: float, beta: float) -> np.ndarray:
    enhanced = gray.astype(np.float32) * alpha + beta
    return np.clip(enhanced, 0, 255).astype(np.uint8)


def _find_white_runs(row: np.ndarray) -> list[tuple[int, int]]:
    indexes = np.flatnonzero(row == 255)

    if indexes.size == 0:
        return []

    runs: list[tuple[int, int]] = []
    start = int(indexes[0])
    previous = int(indexes[0])

    for index in indexes[1:]:
        index = int(index)

        if index > previous + 1:
            runs.append((start, previous))
            start = index

        previous = index

    runs.append((start, previous))
    return runs


def _find_border_x_by_y(
    gray: np.ndarray,
    side: str,
    search_ratio: float = 0.25,
    contrast_alpha: float = 1.3,
    contrast_beta: float = -20.0,
    threshold: int = 120,
    min_run_width: int = 5,
    max_run_width: int = 16,
) -> np.ndarray:
    if gray.ndim != 2:
        raise ValueError("Expected a grayscale image.")

    page_height, page_width = gray.shape
    search_width = int(page_width * search_ratio)

    if side == "left":
        roi = gray[:, :search_width]
        x_offset = 0
    elif side == "right":
        roi = gray[:, page_width - search_width:]
        x_offset = page_width - search_width
    else:
        raise ValueError("side must be 'left' or 'right'.")

    enhanced = _enhance_contrast(roi, contrast_alpha, contrast_beta)
    _, mask = cv2.threshold(enhanced, threshold, 255, cv2.THRESH_BINARY_INV)

    x_by_y = np.full(page_height, np.nan, dtype=np.float32)
    previous_x: float | None = None

    for y in range(page_height):
        runs = _find_white_runs(mask[y])
        candidates: list[tuple[float, float, float]] = []

        for x0, x1 in runs:
            run_width = x1 - x0 + 1

            if not min_run_width <= run_width <= max_run_width:
                continue

            pixels = roi[y, x0:x1 + 1]
            median_intensity = float(np.median(pixels))
            center_x = ((x0 + x1) / 2.0) + x_offset
            candidates.append((center_x, float(run_width), median_intensity))

        if not candidates:
            continue

        if previous_x is None:
            candidates.sort(key=lambda item: item[0] if side == "left" else -item[0])
        else:
            candidates.sort(key=lambda item: (abs(item[0] - previous_x), item[2]))

        chosen_x = candidates[0][0]
        x_by_y[y] = chosen_x
        previous_x = chosen_x

    return x_by_y


def _fill_short_gaps(
    values: np.ndarray,
    max_gap_rows: int = 12,
    max_x_difference: float = 4.0,
) -> np.ndarray:
    result = values.copy()
    height = len(result)
    y = 0

    while y < height:
        if not np.isnan(result[y]):
            y += 1
            continue

        gap_start = y

        while y < height and np.isnan(result[y]):
            y += 1

        gap_end = y - 1
        gap_size = gap_end - gap_start + 1
        before = gap_start - 1
        after = y

        if before < 0 or after >= height:
            continue

        if gap_size > max_gap_rows:
            continue

        x_before = float(result[before])
        x_after = float(result[after])

        if abs(x_before - x_after) > max_x_difference:
            continue

        for i, row_y in enumerate(range(gap_start, gap_end + 1), start=1):
            ratio = i / (gap_size + 1)
            result[row_y] = x_before + (x_after - x_before) * ratio

    return result


def _rolling_median(values: np.ndarray, window: int = 3) -> np.ndarray:
    result = values.copy()
    radius = window // 2

    for y in range(len(values)):
        y0 = max(0, y - radius)
        y1 = min(len(values), y + radius + 1)
        local = values[y0:y1]
        local = local[~np.isnan(local)]

        if local.size:
            result[y] = float(np.median(local))

    return result


def _find_change_points(
    x_by_y: np.ndarray,
    window: int = 4,
    min_shift: float = 2.5,
    max_window_spread: float = 3.0,
    cluster_distance: int = 6,
) -> list[tuple[int, float]]:
    candidates: list[tuple[int, float]] = []
    height = len(x_by_y)

    for y in range(window, height - window):
        before = x_by_y[y - window:y]
        after = x_by_y[y:y + window]

        before = before[~np.isnan(before)]
        after = after[~np.isnan(after)]

        if before.size < max(2, window // 2):
            continue

        if after.size < max(2, window // 2):
            continue

        before_median = float(np.median(before))
        after_median = float(np.median(after))
        before_spread = float(np.max(before) - np.min(before))
        after_spread = float(np.max(after) - np.min(after))

        if before_spread > max_window_spread:
            continue

        if after_spread > max_window_spread:
            continue

        shift = after_median - before_median

        if abs(shift) >= min_shift:
            candidates.append((y, shift))

    if not candidates:
        return []

    clusters: list[list[tuple[int, float]]] = []
    current = [candidates[0]]

    for candidate in candidates[1:]:
        if candidate[0] - current[-1][0] <= cluster_distance:
            current.append(candidate)
        else:
            clusters.append(current)
            current = [candidate]

    clusters.append(current)

    return [max(cluster, key=lambda item: abs(item[1])) for cluster in clusters]


def _merge_change_points(
    left_points: list[tuple[int, float]],
    right_points: list[tuple[int, float]],
    merge_distance: int = 6,
) -> list[int]:
    all_points: list[tuple[int, str, float]] = []

    for y, shift in left_points:
        all_points.append((y, "left", shift))

    for y, shift in right_points:
        all_points.append((y, "right", shift))

    all_points.sort(key=lambda item: item[0])

    if not all_points:
        return []

    clusters: list[list[tuple[int, str, float]]] = []
    current = [all_points[0]]

    for point in all_points[1:]:
        if point[0] - current[-1][0] <= merge_distance:
            current.append(point)
        else:
            clusters.append(current)
            current = [point]

    clusters.append(current)

    merged: list[int] = []

    for cluster in clusters:
        left = [item for item in cluster if item[1] == "left"]
        right = [item for item in cluster if item[1] == "right"]

        if left and right:
            strongest_left = max(left, key=lambda item: abs(item[2]))
            strongest_right = max(right, key=lambda item: abs(item[2]))
            y = int(round((strongest_left[0] + strongest_right[0]) / 2))
        else:
            strongest = max(cluster, key=lambda item: abs(item[2]))
            y = strongest[0]

        merged.append(y)

    return merged


def _fit_reference_line(xs: np.ndarray) -> tuple[float, float]:
    ys = np.arange(len(xs), dtype=np.float32)
    valid = ~np.isnan(xs)

    if np.count_nonzero(valid) < 2:
        return 0.0, float(np.nanmedian(xs))

    slope, intercept = np.polyfit(ys[valid], xs[valid], 1)
    return float(slope), float(intercept)


def _median_in_range(values: np.ndarray, y0: int, y1: int) -> float | None:
    section = values[y0:y1 + 1]
    section = section[~np.isnan(section)]

    if section.size == 0:
        return None

    return float(np.median(section))


def detect_horizontal_bands(gray: np.ndarray) -> tuple[HorizontalBand, ...]:
    page_height, _ = gray.shape

    left_x = _find_border_x_by_y(gray, "left")
    right_x = _find_border_x_by_y(gray, "right")

    left_x = _fill_short_gaps(left_x)
    right_x = _fill_short_gaps(right_x)

    left_x = _rolling_median(left_x, window=3)
    right_x = _rolling_median(right_x, window=3)

    left_points = _find_change_points(left_x)
    right_points = _find_change_points(right_x)

    change_points = _merge_change_points(left_points, right_points)
    change_points = sorted(set(point for point in change_points if 0 < point < page_height))

    boundaries = [0] + change_points + [page_height]

    left_slope, left_intercept = _fit_reference_line(left_x)
    right_slope, right_intercept = _fit_reference_line(right_x)

    bands: list[HorizontalBand] = []

    for index in range(len(boundaries) - 1):
        y0 = boundaries[index]
        y1 = boundaries[index + 1] - 1

        if y1 < y0:
            continue

        middle_y = (y0 + y1) / 2.0

        left_observed = _median_in_range(left_x, y0, y1)
        right_observed = _median_in_range(right_x, y0, y1)

        expected_left = left_slope * middle_y + left_intercept
        expected_right = right_slope * middle_y + right_intercept

        left_dx = expected_left - left_observed if left_observed is not None else None
        right_dx = expected_right - right_observed if right_observed is not None else None

        if left_dx is not None and right_dx is not None:
            disagreement = abs(left_dx - right_dx)

            if disagreement <= 4.0:
                dx = (left_dx + right_dx) / 2.0
                confidence = 1.0
            elif disagreement <= 10.0:
                dx = (left_dx + right_dx) / 2.0
                confidence = 0.75
            else:
                dx = float(np.median([left_dx, right_dx]))
                confidence = 0.4

        elif left_dx is not None:
            dx = left_dx
            confidence = 0.6

        elif right_dx is not None:
            dx = right_dx
            confidence = 0.6

        else:
            dx = 0.0
            confidence = 0.0

        width = None

        if left_observed is not None and right_observed is not None:
            width = right_observed - left_observed

        bands.append(
            HorizontalBand(
                y0=y0,
                y1=y1,
                left_x=left_observed,
                right_x=right_observed,
                width=width,
                dx=dx,
                confidence=confidence,
            )
        )

    return tuple(bands)


def shift_horizontal_band(
    band: np.ndarray,
    dx: int,
    fill_value: int = 255,
) -> np.ndarray:
    shifted = np.full_like(band, fill_value)

    if dx > 0:
        if dx < band.shape[1]:
            shifted[:, dx:] = band[:, :-dx]

    elif dx < 0:
        amount = abs(dx)

        if amount < band.shape[1]:
            shifted[:, :-amount] = band[:, amount:]

    else:
        shifted[:] = band

    return shifted


def correct_horizontal_band_displacement(
    gray: np.ndarray,
    bands: tuple[HorizontalBand, ...],
) -> np.ndarray:
    corrected = gray.copy()

    for band in bands:
        y0 = band.y0
        y1 = band.y1 + 1
        dx = int(round(band.dx))

        source = gray[y0:y1, :]
        corrected[y0:y1, :] = shift_horizontal_band(source, dx)

    return corrected