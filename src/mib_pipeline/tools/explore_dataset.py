from __future__ import annotations

import argparse
import csv
import json
import statistics
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable

import fitz  # PyMuPDF


MIN_NATIVE_TEXT_CHARS = 40
SCAN_IMAGE_AREA_RATIO = 0.70


@dataclass
class PageProfile:
    page_number: int
    width: float
    height: float
    rotation: int
    native_text_chars: int
    native_word_count: int
    embedded_image_count: int
    largest_image_area_ratio: float
    likely_scanned: bool


@dataclass
class PDFProfile:
    filename: str
    path: str
    page_count: int
    native_text_chars: int
    native_word_count: int
    embedded_image_count: int
    pages_with_native_text: int
    likely_scanned_pages: int
    rotated_pages: int
    has_native_text: bool
    likely_scanned_pdf: bool
    mixed_pdf: bool
    page_profiles: list[PageProfile]


def safe_ratio(numerator: float, denominator: float) -> float:
    if denominator <= 0:
        return 0.0
    return numerator / denominator


def get_largest_image_area_ratio(page: fitz.Page) -> float:
    """
    Estimate how much of a page is occupied by the largest embedded image.

    This is only a heuristic. A full-page image often indicates a scanned page.
    """
    page_area = page.rect.width * page.rect.height

    if page_area <= 0:
        return 0.0

    largest_ratio = 0.0

    for image_info in page.get_image_info(xrefs=True):
        bbox = image_info.get("bbox")

        if not bbox or len(bbox) != 4:
            continue

        x0, y0, x1, y1 = bbox
        image_width = max(0.0, x1 - x0)
        image_height = max(0.0, y1 - y0)
        image_area = image_width * image_height

        ratio = safe_ratio(image_area, page_area)
        largest_ratio = max(largest_ratio, ratio)

    return min(largest_ratio, 1.0)


def profile_page(page: fitz.Page) -> PageProfile:
    text = page.get_text("text") or ""
    words = page.get_text("words") or []

    native_text_chars = len(text.strip())
    native_word_count = len(words)

    images = page.get_images(full=True)
    embedded_image_count = len(images)

    largest_image_area_ratio = get_largest_image_area_ratio(page)

    likely_scanned = (
        native_text_chars < MIN_NATIVE_TEXT_CHARS
        and largest_image_area_ratio >= SCAN_IMAGE_AREA_RATIO
    )

    return PageProfile(
        page_number=page.number + 1,
        width=round(page.rect.width, 2),
        height=round(page.rect.height, 2),
        rotation=page.rotation,
        native_text_chars=native_text_chars,
        native_word_count=native_word_count,
        embedded_image_count=embedded_image_count,
        largest_image_area_ratio=round(largest_image_area_ratio, 4),
        likely_scanned=likely_scanned,
    )


def profile_pdf(pdf_path: Path) -> PDFProfile:
    try:
        document = fitz.open(pdf_path)
    except Exception as exc:
        raise RuntimeError(f"Could not open PDF: {pdf_path}") from exc

    page_profiles: list[PageProfile] = []

    try:
        for page in document:
            page_profiles.append(profile_page(page))
    finally:
        document.close()

    native_text_chars = sum(p.native_text_chars for p in page_profiles)
    native_word_count = sum(p.native_word_count for p in page_profiles)
    embedded_image_count = sum(p.embedded_image_count for p in page_profiles)

    pages_with_native_text = sum(
        1
        for p in page_profiles
        if p.native_text_chars >= MIN_NATIVE_TEXT_CHARS
    )

    likely_scanned_pages = sum(
        1
        for p in page_profiles
        if p.likely_scanned
    )

    rotated_pages = sum(
        1
        for p in page_profiles
        if p.rotation % 360 != 0
    )

    page_count = len(page_profiles)

    has_native_text = pages_with_native_text > 0

    likely_scanned_pdf = (
        page_count > 0
        and likely_scanned_pages / page_count >= 0.80
    )

    mixed_pdf = (
        page_count > 0
        and 0 < likely_scanned_pages < page_count
        and pages_with_native_text > 0
    )

    return PDFProfile(
        filename=pdf_path.name,
        path=str(pdf_path.resolve()),
        page_count=page_count,
        native_text_chars=native_text_chars,
        native_word_count=native_word_count,
        embedded_image_count=embedded_image_count,
        pages_with_native_text=pages_with_native_text,
        likely_scanned_pages=likely_scanned_pages,
        rotated_pages=rotated_pages,
        has_native_text=has_native_text,
        likely_scanned_pdf=likely_scanned_pdf,
        mixed_pdf=mixed_pdf,
        page_profiles=page_profiles,
    )


def find_pdfs(input_dir: Path) -> list[Path]:
    return sorted(
        path
        for path in input_dir.rglob("*")
        if path.is_file() and path.suffix.lower() == ".pdf"
    )


def write_jsonl(profiles: Iterable[PDFProfile], output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with output_path.open("w", encoding="utf-8") as handle:
        for profile in profiles:
            handle.write(json.dumps(asdict(profile), ensure_ascii=False))
            handle.write("\n")


def write_csv(profiles: Iterable[PDFProfile], output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)

    fieldnames = [
        "filename",
        "path",
        "page_count",
        "native_text_chars",
        "native_word_count",
        "embedded_image_count",
        "pages_with_native_text",
        "likely_scanned_pages",
        "rotated_pages",
        "has_native_text",
        "likely_scanned_pdf",
        "mixed_pdf",
    ]

    with output_path.open(
        "w",
        encoding="utf-8",
        newline="",
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()

        for profile in profiles:
            row = asdict(profile)
            row.pop("page_profiles", None)
            writer.writerow(row)


def print_summary(profiles: list[PDFProfile]) -> None:
    if not profiles:
        print("No PDFs were profiled.")
        return

    total_pdfs = len(profiles)
    total_pages = sum(p.page_count for p in profiles)

    page_counts = [p.page_count for p in profiles]

    with_native_text = sum(p.has_native_text for p in profiles)
    scanned_pdfs = sum(p.likely_scanned_pdf for p in profiles)
    mixed_pdfs = sum(p.mixed_pdf for p in profiles)
    rotated_pdfs = sum(p.rotated_pages > 0 for p in profiles)

    scanned_pages = sum(p.likely_scanned_pages for p in profiles)

    print()
    print("=" * 60)
    print("DATASET PROFILE SUMMARY")
    print("=" * 60)

    print(f"PDFs:                     {total_pdfs}")
    print(f"Pages:                    {total_pages}")
    print(f"Average pages/PDF:        {total_pages / total_pdfs:.2f}")
    print(f"Median pages/PDF:         {statistics.median(page_counts):.1f}")
    print(f"Minimum pages/PDF:        {min(page_counts)}")
    print(f"Maximum pages/PDF:        {max(page_counts)}")

    print()
    print(
        f"PDFs with native text:    "
        f"{with_native_text} "
        f"({with_native_text / total_pdfs:.1%})"
    )

    print(
        f"Likely scanned PDFs:      "
        f"{scanned_pdfs} "
        f"({scanned_pdfs / total_pdfs:.1%})"
    )

    print(
        f"Mixed PDFs:               "
        f"{mixed_pdfs} "
        f"({mixed_pdfs / total_pdfs:.1%})"
    )

    print(
        f"PDFs with rotated pages:  "
        f"{rotated_pdfs} "
        f"({rotated_pdfs / total_pdfs:.1%})"
    )

    if total_pages:
        print(
            f"Likely scanned pages:     "
            f"{scanned_pages} "
            f"({scanned_pages / total_pages:.1%})"
        )

    print("=" * 60)
    print()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Profile the MIB training PDF dataset."
    )

    parser.add_argument(
        "input_dir",
        type=Path,
        help="Directory containing PDFs.",
    )

    parser.add_argument(
        "--jsonl",
        type=Path,
        default=Path("reports/dataset_profile.jsonl"),
        help="Path for detailed JSONL output.",
    )

    parser.add_argument(
        "--csv",
        type=Path,
        default=Path("reports/dataset_profile.csv"),
        help="Path for summary CSV output.",
    )

    return parser.parse_args()


def main() -> None:
    args = parse_args()

    input_dir: Path = args.input_dir

    if not input_dir.exists():
        raise SystemExit(f"Input directory does not exist: {input_dir}")

    if not input_dir.is_dir():
        raise SystemExit(f"Input path is not a directory: {input_dir}")

    pdf_paths = find_pdfs(input_dir)

    if not pdf_paths:
        raise SystemExit(f"No PDFs found under: {input_dir}")

    print(f"Found {len(pdf_paths)} PDFs.")

    profiles: list[PDFProfile] = []
    failures: list[tuple[Path, str]] = []

    for index, pdf_path in enumerate(pdf_paths, start=1):
        print(
            f"[{index}/{len(pdf_paths)}] "
            f"Profiling {pdf_path.name}"
        )

        try:
            profile = profile_pdf(pdf_path)
            profiles.append(profile)
        except Exception as exc:
            failures.append((pdf_path, str(exc)))
            print(f"  ERROR: {exc}")

    write_jsonl(profiles, args.jsonl)
    write_csv(profiles, args.csv)

    print_summary(profiles)

    print(f"Detailed JSONL: {args.jsonl}")
    print(f"Summary CSV:    {args.csv}")

    if failures:
        print()
        print(f"Failed PDFs: {len(failures)}")

        for path, error in failures[:20]:
            print(f"  {path.name}: {error}")

        if len(failures) > 20:
            print(f"  ...and {len(failures) - 20} more.")


if __name__ == "__main__":
    main()