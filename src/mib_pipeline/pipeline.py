from __future__ import annotations

from pathlib import Path

from mib_pipeline.models import CaseJob, ProcessingRoute
from mib_pipeline.stage1_ingestion.page_reader import read_packet
from mib_pipeline.stage2_page_processing.processor import process_page
from mib_pipeline.stage3_visual_processing.processor import process_visual_page


def discover_jobs(input_dir: Path) -> list[CaseJob]:
    return [
        CaseJob(
            filename=pdf.name,
            pdf_path=pdf,
        )
        for pdf in sorted(input_dir.glob("*.pdf"))
        if pdf.is_file()
    ]


def run_pipeline(
    input_dir: Path,
    output_path: Path,
) -> None:
    jobs = discover_jobs(input_dir)

    print(f"[mib] Found {len(jobs)} PDF(s) in {input_dir}")

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    # Temporary: test only first few PDFs.
    for job in jobs[:3]:
        print(f"\n[mib] Processing: {job.filename}")

        # -------------------------
        # Stage 1 — PDF Ingestion
        # -------------------------
        packet = read_packet(job.pdf_path)

        print(
            f"[stage1] {packet.filename}: "
            f"{packet.page_count} page(s)"
        )

        for page in packet.pages:

            # -------------------------
            # Stage 2 — Page Processing
            # -------------------------
            page_result = process_page(page)

            print(
                f"[stage2] page={page_result.page_number} "
                f"type={page_result.page_type.name} "
                f"route={page_result.route.name}"
            )

            for line in page_result.text_lines:
                status = (
                    "USE"
                    if line.usable
                    else f"IGNORE ({line.reason})"
                )

                print(f"    [{status}] {line.text}")

            # -------------------------
            # Stage 3 — Visual Processing
            # -------------------------
            if page_result.route in {
                ProcessingRoute.OCR,
                ProcessingRoute.HYBRID,
            }:
                visual_result = process_visual_page(
                    pdf_path=packet.pdf_path,
                    page_number=page.page_number,
                )

                print(
                    f"[stage3] page={visual_result.page_number} "
                    f"rotation={visual_result.rotation_applied} "
                    f"deskew={visual_result.deskew_angle}"
                )

                print("    OCR:")

                for item in visual_result.text_items:
                    print(
                        f"      {item.text:<25} "
                        f"conf={item.confidence:.2f}"
                    )

            else:
                print(
                    f"[stage3] page={page.page_number} "
                    "SKIPPED (native route)"
                )