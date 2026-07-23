from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class CaseJob:
    filename: str
    pdf_path: Path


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


@dataclass(frozen=True)
class PacketData:
    filename: str
    pdf_path: Path
    page_count: int
    pages: tuple[PageData, ...]