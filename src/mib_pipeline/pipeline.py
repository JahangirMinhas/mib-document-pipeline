from __future__ import annotations
from pathlib import Path

from mib_pipeline.models import CaseJob, PacketData
from mib_pipeline.pdf.reader import read_packet


def discover_jobs(input_dir: Path) -> list[CaseJob]:
    pdf_files = sorted(path for path in input_dir.glob("*.pdf") if path.is_file())

    return [CaseJob(filename=pdf.name, pdf_path=pdf) for pdf in pdf_files]


def run_pipeline(input_dir: Path, output_path: Path) -> None:
    jobs = discover_jobs(input_dir)

    print(f"[mib] Found {len(jobs)} PDF(s) in {input_dir}")

    output_path.parent.mkdir(parents=True, exist_ok=True)

    count = 0
    for job in jobs:
        if count == 3:
            break
        print(f"[mib] Queued: {job.filename}")

        packet = read_packet(job.pdf_path)
        print(packet)
        count += 1


