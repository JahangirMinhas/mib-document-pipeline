from __future__ import annotations

from dataclasses import dataclass
from enum import Enum, auto
from pathlib import Path


# Enums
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
    HYBRID = auto()


class TextSource(Enum):
    NATIVE = auto()
    OCR = auto()


# Stage 0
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
    word_no: int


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
class VisualResult:
    page_number: int
    text_items: tuple[OCRTextItem, ...]
    rotation_applied: int
    deskew_angle: float
    ocr_score: float


@dataclass(frozen=True)
class ImageQuality:
    brightness: float
    contrast: float
    blur: float
    speckle: float
    skew_angle: float


@dataclass(frozen=True)
class TextRegion:
    x: int
    y: int
    width: int
    height: int


@dataclass(frozen=True)
class RegionQuality:
    faint: bool
    blurry: bool
    noisy: bool
    small_text: bool


@dataclass(frozen=True)
class BorderFragment:
    x: float
    y0: int
    y1: int
    width: float
    height: int
    median_intensity: float


@dataclass(frozen=True)
class HorizontalBand:
    y0: int
    y1: int
    left_x: float | None
    right_x: float | None
    width: float | None
    dx: float
    confidence: float


# Stage 4 — Field Extraction
@dataclass(frozen=True)
class ReadText:
    """
    Common text representation used by field extraction.

    Native text and OCR text will both eventually be converted
    into this structure.
    """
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