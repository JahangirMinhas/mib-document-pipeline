from __future__ import annotations

import json
import os
import time
from concurrent.futures import ProcessPoolExecutor, TimeoutError as FutureTimeoutError
from pathlib import Path

import numpy as np

from mib_pipeline.models import CaseJob, ProcessingRoute
from mib_pipeline.stage1_ingestion.page_reader import read_packet, PacketReadError
from mib_pipeline.stage2_page_processing.processor import process_page
from mib_pipeline.stage3_visual_processing.processor import process_visual_page
from mib_pipeline.stage3_visual_processing.debug_output import save_debug_html_report
from mib_pipeline.stage3_visual_processing.ocr_engine import warm_up as warm_up_tesseract

# Container gives us 4 vCPU -- match worker count to that. More workers than
# cores just adds context-switch overhead, not real throughput.
MAX_WORKERS = 4

# 30,000s hard cap / 5000 PDFs = 6s/PDF average if fully serial. With 4-way
# parallelism that budget is really ~24s of CPU-time per PDF on average, so
# this leaves real margin above that for a genuinely slow (not hung) file
# while still bounding a pathological one. Tune once you've measured real
# per-file times against train/validation data.
PER_JOB_TIMEOUT_SECONDS = 45

# Off by default: the real scoring container runs with a read-only root
# filesystem (DOCKER_SUBMISSION.md), so writing anywhere other than /tmp or
# /output would crash the run. Set MIB_DEBUG_VISUALS=1 for local debugging
# only -- never in the submitted image's default config.
DEBUG_VISUALS = os.environ.get("MIB_DEBUG_VISUALS", "0") == "1"
DEBUG_DIR = Path(os.environ.get("MIB_DEBUG_DIR", "/tmp/debug_visuals"))

# Fields required by the submission schema (schemas/submission.schema.json,
# scripts/validate_submission.py's FIELDNAMES) that stage 4 doesn't produce
# yet. Field extraction + adjudication rules are still TODO -- until then,
# every case gets this conservative placeholder rather than being silently
# omitted: NEEDS_REVIEW with low confidence scores real (if partial) credit
# under EVALUATION.md's classification rubric on any case that isn't truly
# APPROVED/DENIED, and a low confidence keeps the Brier calibration penalty
# small either way. Omitting cases entirely is also valid per the rules but
# scores strictly worse than this on every case that isn't a clean approval
# or denial. Replace this with real stage 4 field/adjudication output once
# it's wired in.
UNKNOWN_FIELD_VALUE = "unknown"
FALLBACK_PREDICTION_FIELDS = {
    "applicant_name": UNKNOWN_FIELD_VALUE,
    "species_code": UNKNOWN_FIELD_VALUE,
    "home_world": UNKNOWN_FIELD_VALUE,
    "visa_class": UNKNOWN_FIELD_VALUE,
    "sponsor_id": "SPN-0000",
    "arrival_date": "1900-01-01",
    "declared_purpose": UNKNOWN_FIELD_VALUE,
    "risk_flags": "none",
    "fee_status": "unknown",
    "adjudication": "NEEDS_REVIEW",
    "confidence": 0.01,
}


def _init_worker() -> None:
    # Each worker also runs tesseract's internal threads. Cap that so
    # MAX_WORKERS x internal-threads doesn't oversubscribe the 4 cores we
    # actually have.
    os.environ.setdefault("OMP_THREAD_LIMIT", "1")
    os.environ.setdefault("OMP_NUM_THREADS", "1")

    # Load the tesseract engine + language data once per worker here rather
    # than lazily on first use -- moves that latency to worker startup
    # instead of onto whichever job happens to run first.
    warm_up_tesseract()


def discover_jobs(input_dir: Path) -> list[CaseJob]:
    return [
        CaseJob(filename=pdf.name, pdf_path=pdf)
        for pdf in sorted(input_dir.glob("*.pdf"))
        if pdf.is_file()
    ]


def process_job(job: CaseJob) -> dict:
    # Runs inside a worker process -- returns a plain (picklable) dict rather
    # than printing directly, since prints from multiple processes interleave
    # unpredictably. The parent process reports status once results arrive.
    try:
        packet = read_packet(job.pdf_path)
    except PacketReadError as exc:
        return {"filename": job.filename, "status": "failed", "reason": str(exc)}

    pages_processed = 0
    page_failures = []
    debug_steps: list[tuple[str, np.ndarray]] = []
    steps_arg = debug_steps if DEBUG_VISUALS else None

    for page in packet.pages:
        try:
            page_result = process_page(page)
        except Exception as exc:
            page_failures.append((page.page_number, f"stage2: {exc}"))
            continue
        if page_result.route == ProcessingRoute.OCR:
            try:
                process_visual_page(
                    pdf_path=packet.pdf_path,
                    page_number=page.page_number,
                    debug_path=DEBUG_DIR,
                    debug_steps=steps_arg,
                )
            except Exception as exc:
                page_failures.append((page.page_number, f"stage3: {exc}"))
                continue

        pages_processed += 1

    debug_index_path = None
    if DEBUG_VISUALS and debug_steps:
        debug_index_path = save_debug_html_report(debug_steps, DEBUG_DIR / job.filename)

    # TODO: stage 4 (field extraction + adjudication) still needs to run
    # here and feed real field/adjudication values into run_pipeline's
    # prediction row for this case, replacing FALLBACK_PREDICTION_FIELDS.
    return {
        "filename": job.filename,
        "status": "ok",
        "pages_processed": pages_processed,
        "page_failures": page_failures,
        "debug_index_path": str(debug_index_path) if debug_index_path else None,
    }


def run_pipeline(input_dir: Path, output_path: Path) -> None:
    jobs = discover_jobs(input_dir)
    print(f"[mib] Found {len(jobs)} PDF(s) in {input_dir}")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    if DEBUG_VISUALS:
        try:
            DEBUG_DIR.mkdir(parents=True, exist_ok=True)
        except OSError as exc:
            raise SystemExit(
                f"[mib] MIB_DEBUG_VISUALS=1 but couldn't create debug dir "
                f"{DEBUG_DIR.resolve()}: {exc}"
            ) from exc
        print(f"[mib] Debug visuals enabled -- writing to: {DEBUG_DIR.resolve()}")

    failed_jobs: list[str] = []
    started = time.monotonic()

    # Not using "with pool:" deliberately -- its default shutdown(wait=True)
    # blocks until every submitted job finishes, which would silently defeat
    # the per-job timeout below if one job hangs. Explicit shutdown at the
    # end, with wait=False, lets us move on without waiting on a stuck job.
    pool = ProcessPoolExecutor(max_workers=MAX_WORKERS, initializer=_init_worker)
    futures = [pool.submit(process_job, job) for job in jobs]

    # Submission-order iteration, not as_completed(): calling result(timeout=X)
    # on an already-finished future is a no-op regardless of X, so
    # as_completed() would make this timeout meaningless. Iterating in
    # submission order and calling result(timeout=X) per future correctly
    # bounds the wait for THAT job specifically, while jobs on other workers
    # keep running concurrently in the background regardless of what order
    # we collect results in.
    for job, future in zip(jobs, futures):
        try:
            result = future.result(timeout=PER_JOB_TIMEOUT_SECONDS)
        except FutureTimeoutError:
            print(f"[mib] SKIPPED {job.filename}: exceeded {PER_JOB_TIMEOUT_SECONDS}s timeout")
            failed_jobs.append(job.filename)
            continue
        except Exception as exc:
            print(f"[mib] SKIPPED {job.filename}: unexpected error: {exc}")
            failed_jobs.append(job.filename)
            continue

        if result["status"] == "failed":
            print(f"[mib] SKIPPED {result['filename']}: {result['reason']}")
            failed_jobs.append(result["filename"])
        else:
            status = f"[mib] OK {result['filename']}: {result['pages_processed']} page(s)"
            if result["page_failures"]:
                status += f" ({len(result['page_failures'])} page failure(s): {result['page_failures']})"
            print(status)
            if result.get("debug_index_path"):
                print(f"[mib]   debug visuals written to: {result['debug_index_path']}")

    # A future we timed out on may still be running in its worker process --
    # cancel_futures drops anything not yet started; wait=False means we
    # don't block on whatever's still running. In the scoring container,
    # process teardown at the end of the run cleans up any stragglers.
    pool.shutdown(wait=False, cancel_futures=True)

    elapsed = time.monotonic() - started
    print(f"\n[mib] Done in {elapsed:.1f}s. {len(jobs) - len(failed_jobs)}/{len(jobs)} processed.")
    if failed_jobs:
        print(f"[mib] Failed/skipped ({len(failed_jobs)}): {failed_jobs}")

    # Every discovered job gets a row, even ones that failed or timed out --
    # the case_id (filename stem) is known regardless, and a placeholder
    # NEEDS_REVIEW prediction scores better than omitting the case entirely
    # (see FALLBACK_PREDICTION_FIELDS). Real field/adjudication values from
    # stage 4 replace this placeholder once that stage is wired in.
    with open(output_path, "w", encoding="utf-8") as f:
        for job in jobs:
            case_id = Path(job.filename).stem
            row = {"case_id": case_id, **FALLBACK_PREDICTION_FIELDS}
            f.write(json.dumps(row, sort_keys=True) + "\n")
    print(f"[mib] Wrote {len(jobs)} prediction(s) to {output_path}")