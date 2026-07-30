from __future__ import annotations

from dataclasses import dataclass
from enum import Enum, auto
from pathlib import Path


class PageType(Enum):
    FEE_RECEIPT = auto()
    REGISTRY = auto()
    INTAKE = auto()
    BIOMETRIC = auto()
    SPONSOR_ATTESTATION = auto()
    ADJUDICATOR_NOTE = auto()
    UNKNOWN = auto()


class ProcessingRoute(Enum):
    NATIVE = auto()
    OCR = auto()


class TextSource(Enum):
    NATIVE = auto()
    OCR = auto()


@dataclass(frozen=True)
class CaseJob:
    filename: str
    pdf_path: Path


# Stage 1 — PDF Ingestion
@dataclass(frozen=True)
class TextItem:
    text: str
    x0: float
    y0: float
    x1: float
    y1: float
    block_no: int
    line_no: int
    span_no: int
    color: int          # packed RGB from the PDF span, needed to spot white-on-white text
    font_size: float
    is_offpage: bool     # bbox falls outside the visible page rect -> untrusted per manual


@dataclass(frozen=True)
class PageData:
    page_number: int
    width: float
    height: float
    rotation: int

    native_text: str
    native_text_chars: int
    word_count: int

    image_count: int
    largest_image_area_ratio: float

    text_items: tuple[TextItem, ...]


@dataclass(frozen=True)
class PacketData:
    filename: str
    pdf_path: Path
    page_count: int
    pages: tuple[PageData, ...]


# Stage 2 — Page Processing
@dataclass(frozen=True)
class TextLine:
    text: str
    items: tuple[TextItem, ...]
    usable: bool
    reason: str | None = None


@dataclass(frozen=True)
class PageResult:
    page_number: int
    page_type: PageType
    route: ProcessingRoute
    text_lines: tuple[TextLine, ...]


# Stage 3 — Visual Processing
@dataclass(frozen=True)
class OCRTextItem:
    text: str
    x0: float
    y0: float
    x1: float
    y1: float
    confidence: float


@dataclass(frozen=True)
class ImageQuality:
    brightness: float
    illumination_variation: float
    sharpness: float
    speckle: float
    skew_angle: float
    orientation: int



@dataclass(frozen=True)
class RegionQuality:
    faint: bool
    blurry: bool
    noisy: bool
    small_text: bool
    inverted: bool       # light text on dark background -> needs bitwise_not before OCR
    skew_angle: float    # local tilt independent of the page's own deskew (e.g. a rotated stamp)
    likely_text: bool    # connected-component shape check -- False means don't spend retry budget here


@dataclass(frozen=True)
class VisualResult:
    page_number: int
    text_items: tuple[OCRTextItem, ...]
    deskew_angle: float
    ocr_score: float


# Stage 4 — Field Extraction
@dataclass(frozen=True)
class ReadText:
    text: str
    x0: float
    y0: float
    x1: float
    y1: float
    source: TextSource
    confidence: float | None = None


@dataclass(frozen=True)
class FieldItem:
    field: str
    value: str
    page_number: int
    page_type: PageType
    source: TextSource
    confidence: float | None = None