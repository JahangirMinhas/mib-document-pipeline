from __future__ import annotations

import numpy as np
from PIL import Image
from tesserocr import PSM, RIL, PyTessBaseAPI, iterate_level

from mib_pipeline.models import OCRTextItem

DEFAULT_PSM = PSM.SINGLE_BLOCK

# Must match the DPI the caller's image was actually rendered/scaled at.
# Tesseract's own DPI auto-detection is not just imprecise but can flat-out
# fail -- confirmed on a real sample page where omitting an explicit DPI
# hint silently produced ZERO OCR results on perfectly legible text, while
# the only difference between working and broken calls was this. Always set
# it explicitly rather than trusting the heuristic.
DEFAULT_OCR_DPI = 200

# One persistent, warm PyTessBaseAPI per worker process instead of shelling
# out to the tesseract CLI on every call (pytesseract's approach, which this
# module used to use). Measured on real sample pages: a blank 30x100 crop
# costs ~as much as a blank full 1700x2200 page (~0.07s vs ~0.10s) --
# per-call subprocess spawn + engine/language-data init dominates the cost
# almost entirely, regardless of image size. A page needing a dozen retried
# lines was paying that fixed cost 20-30+ times over. Module-level singleton
# is safe here: ProcessPoolExecutor gives each worker its own process (and
# therefore its own module state), and a worker processes one job at a time,
# so there's no concurrent access to the same instance to guard against.
_api: PyTessBaseAPI | None = None


def _get_api() -> PyTessBaseAPI:
    global _api
    if _api is None:
        _api = PyTessBaseAPI(psm=DEFAULT_PSM)
    return _api


def warm_up() -> None:
    # Forces engine + language-data load now instead of on first run_ocr()
    # call -- call once per worker process at startup.
    _get_api()


def close_api() -> None:
    # Not required for correctness (process exit reclaims it regardless) --
    # available for callers that want a clean shutdown, e.g. worker teardown.
    global _api
    if _api is not None:
        _api.End()
        _api = None


def run_ocr(image: np.ndarray, psm: PSM = DEFAULT_PSM, dpi: int = DEFAULT_OCR_DPI) -> tuple[OCRTextItem, ...]:
    api = _get_api()
    api.SetPageSegMode(psm)
    api.SetVariable("user_defined_dpi", str(dpi))
    api.SetImage(Image.fromarray(image))
    api.Recognize()

    items: list[OCRTextItem] = []
    iterator = api.GetIterator()
    if iterator is None:
        return tuple(items)

    for word in iterate_level(iterator, RIL.WORD):
        try:
            text = (word.GetUTF8Text(RIL.WORD) or "").strip()
            if not text:
                continue
            conf = word.Confidence(RIL.WORD)
            if conf < 0:  # tesseract uses -1 for non-text regions
                continue
            x0, y0, x1, y1 = word.BoundingBox(RIL.WORD)
        except RuntimeError:
            # tesserocr raises rather than returning empty/None for some
            # degenerate iterator entries (seen on tiny retry crops) --
            # pytesseract's equivalent call just returns an empty string
            # for the same case, so treat it the same way here: skip.
            continue
        items.append(OCRTextItem(
            text=text, x0=float(x0), y0=float(y0), x1=float(x1), y1=float(y1),
            confidence=conf / 100.0,
        ))
    return tuple(items)


def group_words_into_lines(items: tuple[OCRTextItem, ...]) -> list[list[OCRTextItem]]:
    # OCRTextItem carries no line reference, so group by vertical overlap --
    # same principle as stage 2's row-pairing, applied to OCR output here.
    lines: list[list[OCRTextItem]] = []
    for item in sorted(items, key=lambda i: (i.y0, i.x0)):
        placed = False
        for line in lines:
            line_y0 = min(w.y0 for w in line)
            line_y1 = max(w.y1 for w in line)
            overlap = min(item.y1, line_y1) - max(item.y0, line_y0)
            min_height = min(item.y1 - item.y0, line_y1 - line_y0)
            if min_height > 0 and overlap > 0.5 * min_height:
                line.append(item)
                placed = True
                break
        if not placed:
            lines.append([item])

    for line in lines:
        line.sort(key=lambda w: w.x0)
    return lines
