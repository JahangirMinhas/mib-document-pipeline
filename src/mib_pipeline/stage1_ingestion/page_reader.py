import pymupdf
from pathlib import Path

from mib_pipeline.models import PacketData, PageData
from mib_pipeline.pdf.page_analysis import get_largest_image_area_ratio


def read_packet(pdf_path: Path) -> PacketData:
    with pymupdf.open(pdf_path) as doc:
        pages: list[PageData] = []

        for page in doc:
            native_text = page.get_text("text") or ""
            words = page.get_text("words") or []
            images = page.get_images(full=True)

            pages.append(
                PageData(
                    page_number=page.number + 1,
                    width=float(page.rect.width),
                    height=float(page.rect.height),
                    rotation=int(page.rotation),
                    native_text=native_text,
                    native_text_chars=len(native_text),
                    word_count=len(words),
                    image_count=len(images),
                    largest_image_area_ratio=get_largest_image_area_ratio(page)
                )
            )

        return PacketData(
            filename=pdf_path.name,
            pdf_path=pdf_path,
            page_count=len(pages),
            pages=tuple(pages),
        )