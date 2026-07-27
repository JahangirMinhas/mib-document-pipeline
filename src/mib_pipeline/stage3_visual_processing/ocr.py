from __future__ import annotations

import numpy as np
import pytesseract
from pytesseract import Output

from mib_pipeline.models import OCRTextItem


def run_ocr(
    image: np.ndarray,
    *,
    psm: int = 3,
    thresholding_method: int | None = None,
    x_offset: int = 0,
    y_offset: int = 0,
) -> tuple[OCRTextItem, ...]:

    config = (
        f"--oem 1 "
        f"--psm {psm} "
        "-c preserve_interword_spaces=1"
    )

    if thresholding_method is not None:
        config += (
            f" -c thresholding_method="
            f"{thresholding_method}"
        )

    data = pytesseract.image_to_data(
        image,
        output_type=Output.DICT,
        config=config,
    )

    items: list[OCRTextItem] = []

    for i, raw_text in enumerate(data["text"]):
        text = str(raw_text).strip()

        if not text:
            continue

        try:
            confidence = float(
                data["conf"][i]
            )
        except (TypeError, ValueError):
            continue

        if confidence < 0:
            continue

        x = int(data["left"][i]) + x_offset
        y = int(data["top"][i]) + y_offset

        width = int(data["width"][i])
        height = int(data["height"][i])

        items.append(
            OCRTextItem(
                text=text,
                x0=float(x),
                y0=float(y),
                x1=float(x + width),
                y1=float(y + height),
                confidence=confidence / 100.0,
            )
        )

    return tuple(items)