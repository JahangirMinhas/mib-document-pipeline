from __future__ import annotations

import re
from pathlib import Path

import cv2
from PIL import Image
import numpy as np

# Full working resolution isn't needed just to eyeball what happened.
DEBUG_MAX_WIDTH = 1000
JPEG_QUALITY = 80


def _downscale_for_preview(image: np.ndarray, max_width: int = DEBUG_MAX_WIDTH) -> np.ndarray:
    h, w = image.shape[:2]
    if w <= max_width:
        return image
    scale = max_width / w
    return cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)


def _safe_filename(text: str, max_len: int = 80) -> str:
    text = re.sub(r"[^\w\-. ]", "_", text)
    return text[:max_len].strip("_ ") or "untitled"


def save_debug_html_report(images: list[tuple[str, np.ndarray]], output_dir: Path) -> Path | None:
    # Writes each (title, image) as its own small JPEG plus an index.html
    # that shows them all in order with captions. Deliberately NOT a PDF:
    # PyMuPDF's Pixmap only stores decoded pixels, so routing pre-compressed
    # JPEG bytes through it (via page.insert_image(..., pixmap=pixmap))
    # silently re-embeds them uncompressed -- confirmed by inspecting a real
    # debug PDF's own image XObject (Width x Height x 3 bytes, no DCTDecode
    # filter at all). Writing JPEG bytes straight to disk sidesteps that
    # entire failure mode, and a folder of small files + one HTML index is
    # also just easier to browse than paging through dozens of PDF pages.
    if not images:
        return None

    output_dir.mkdir(parents=True, exist_ok=True)
    html_rows = []

    for i, (title, image) in enumerate(images, start=1):
        preview = _downscale_for_preview(image)
        ok, buffer = cv2.imencode(".jpg", preview, [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])
        if not ok:
            continue

        filename = f"{i:03d}_{_safe_filename(title)}.jpg"
        (output_dir / filename).write_bytes(buffer.tobytes())
        html_rows.append(
            f'<div style="margin-bottom:24px">'
            f'<p style="font-family:monospace;font-size:13px">{title}</p>'
            f'<img src="{filename}" style="max-width:100%;border:1px solid #ccc" loading="lazy">'
            f'</div>'
        )

    index_path = output_dir / "index.html"
    index_path.write_text(
        "<html><body style='font-family:sans-serif;max-width:1100px;margin:20px auto'>"
        + "".join(html_rows)
        + "</body></html>",
        encoding="utf-8",
    )
    return index_path


def save_debug_pdf(image: np.ndarray, output_path: Path) -> Path:
    """
    Save a single OpenCV image as a single-page PDF.

    Args:
        image: OpenCV image (BGR, BGRA, or grayscale).
        output_path: Destination PDF path.

    Returns:
        Path to the generated PDF.
    """
    output_path.parent.mkdir(parents=True, exist_ok=True)
    print(f"[mib] saving debug PDF: {output_path}")

    if image.ndim == 2:
        # Grayscale
        pil_image = Image.fromarray(image)

    elif image.shape[2] == 4:
        # OpenCV BGRA -> RGBA
        rgba = cv2.cvtColor(image, cv2.COLOR_BGRA2RGBA)
        pil_image = Image.fromarray(rgba).convert("RGB")

    else:
        # OpenCV BGR -> RGB
        rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        pil_image = Image.fromarray(rgb)

    pil_image.save(output_path, "PDF")