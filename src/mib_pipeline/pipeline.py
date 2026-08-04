from __future__ import annotations

import json
import os
import time
from concurrent.futures import ProcessPoolExecutor, TimeoutError as FutureTimeoutError
from dataclasses import replace
from pathlib import Path

from mib_pipeline.models import CaseJob, OCRTextItem, PageResult, PageType, ProcessingRoute
from mib_pipeline.stage1_ingestion.page_reader import read_packet, PacketReadError
from mib_pipeline.stage2_page_processing.page_classifier import classify_page
from mib_pipeline.stage2_page_processing.processor import process_page
from mib_pipeline.stage3_region_ocr.processor import process_visual_page
from mib_pipeline.stage3_region_ocr.recognition import group_words_into_lines
from mib_pipeline.stage3_region_ocr.recognition import warm_up as warm_up_tesseract
from mib_pipeline.stage3_region_ocr.detection import warm_up as warm_up_detector
from mib_pipeline.stage4_adjudication.processor import process_case
from mib_pipeline.stage4_adjudication.merge import merge_fields
from mib_pipeline.stage4_adjudication.adjudicate import adjudicate_case

# PRD.md's required prediction fields, minus case_id/adjudication/confidence
# (assembled separately below) -- merge.py's dict also carries internal-only
# working fields (is_stale, registry_status, packet_receipt_date,
# adjudicator_finding) that adjudicate_case consumes but shouldn't leak into
# the final prediction row.
PREDICTION_FIELDS = (
    "applicant_name", "species_code", "home_world", "visa_class", "sponsor_id",
    "arrival_date", "declared_purpose", "risk_flags", "fee_status",
)

# Container gives us 4 vCPU -- match worker count to that. More workers than
# cores just adds context-switch overhead, not real throughput.
MAX_WORKERS = 4

# 30,000s hard cap / 5000 PDFs = 6s/PDF average if fully serial. With 4-way
# parallelism that budget is really ~24s of CPU-time per PDF on average, so
# this leaves real margin above that for a genuinely slow (not hung) file
# while still bounding a pathological one. Tune once you've measured real
# per-file times against train/validation data.
PER_JOB_TIMEOUT_SECONDS = 45

# Last-resort row for a case stage 4 never got to run on at all -- the PDF
# couldn't be opened (PacketReadError) or the job timed out/crashed. Schema-
# valid placeholder rather than omitting the case: NEEDS_REVIEW with low
# confidence scores real (if partial) credit under EVALUATION.md's
# classification rubric on any case that isn't truly APPROVED/DENIED, and a
# low confidence keeps the Brier calibration penalty small either way.
# Omitting cases entirely is also valid per the rules but scores strictly
# worse than this on every case that isn't a clean approval or denial.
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

    # Load the tesseract engine + language data, and the PP-OCRv5 detection
    # model graph, once per worker here rather than lazily on first use --
    # moves that latency to worker startup instead of onto whichever job
    # happens to run first.
    warm_up_tesseract()
    warm_up_detector()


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

    # Every page that stage 2 successfully classified feeds stage 4, paired
    # with its OCR words when stage 3 ran (None for NATIVE-routed pages --
    # stage4_prediction reads that page's own usable native text instead).
    pages: list[tuple[PageResult, tuple[OCRTextItem, ...] | None]] = []

    for page in packet.pages:
        try:
            page_result = process_page(page)
        except Exception as exc:
            page_failures.append((page.page_number, f"stage2: {exc}"))
            continue

        ocr_items: tuple[OCRTextItem, ...] | None = None
        if page_result.route == ProcessingRoute.OCR:
            try:
                visual_result = process_visual_page(
                    pdf_path=packet.pdf_path,
                    page_number=page.page_number,
                )
                ocr_items = visual_result.text_items
            except Exception as exc:
                page_failures.append((page.page_number, f"stage3: {exc}"))
                continue

            # Stage 2 classifies from native text alone, before OCR runs --
            # for an OCR-routed page that's necessarily too sparse/untrusted
            # to classify from, so it comes back UNKNOWN. Now that OCR has
            # actually read the page, re-classify from that instead: stage 4
            # relies on page_type both to prioritize evidence by trust tier
            # and to know which page might carry the adjudicator's Finding,
            # so leaving every OCR page permanently UNKNOWN would silently
            # break both.
            if page_result.page_type == PageType.UNKNOWN:
                # classify_page's fuzzy fallback only checks the *first
                # line* of text (to survive header corruption without
                # risking a false match against unrelated body text
                # further down the page) -- joining every OCR word with a
                # single space would collapse the whole page into one
                # "line", permanently defeating that fallback. Group back
                # into real lines first so the header line stays isolated.
                ocr_text = "\n".join(
                    " ".join(w.text for w in line)
                    for line in group_words_into_lines(ocr_items)
                )
                reclassified = classify_page(ocr_text)
                if reclassified != PageType.UNKNOWN:
                    page_result = replace(page_result, page_type=reclassified)

        pages.append((page_result, ocr_items))
        pages_processed += 1

    try:
        case_id, page_fields = process_case(packet.pdf_path, pages)
        merged = merge_fields(case_id, page_fields)
        adjudication, confidence = adjudicate_case(merged)
        prediction = {
            "case_id": case_id,
            # An unrecovered field must still land in the row as a
            # format-valid placeholder, not "" -- validate_submission.py
            # requires sponsor_id to match SPN-####, arrival_date to be a
            # real ISO date, and fee_status to be one of its 4 known
            # values; a single row failing any of those invalidates the
            # WHOLE submission (exit code 2), not just that field's score.
            # Reuses the same placeholders already defined for a
            # whole-case processing failure below.
            **{field: merged.get(field) or FALLBACK_PREDICTION_FIELDS[field] for field in PREDICTION_FIELDS},
            "adjudication": adjudication,
            "confidence": confidence,
        }
    except Exception as exc:
        page_failures.append((0, f"stage4: {exc}"))
        prediction = None

    return {
        "filename": job.filename,
        "status": "ok",
        "pages_processed": pages_processed,
        "page_failures": page_failures,
        "prediction": prediction,
    }


def run_pipeline(input_dir: Path, output_path: Path) -> None:
    jobs = discover_jobs(input_dir)
    print(f"[mib] Found {len(jobs)} PDF(s) in {input_dir}")

    output_path.parent.mkdir(parents=True, exist_ok=True)

    failed_jobs: list[str] = []
    written = 0
    started = time.monotonic()

    # Not using "with pool:" deliberately -- its default shutdown(wait=True)
    # blocks until every submitted job finishes, which would silently defeat
    # the per-job timeout below if one job hangs. Explicit shutdown at the
    # end, with wait=False, lets us move on without waiting on a stuck job.
    pool = ProcessPoolExecutor(max_workers=MAX_WORKERS, initializer=_init_worker)
    futures = [pool.submit(process_job, job) for job in jobs]

    # Opened once, up front, and written to incrementally as each job
    # finishes -- the scoring container is killed at a hard timeout and
    # scored on whatever output exists on disk at that instant. The previous
    # design buffered every row in memory (a `predictions` dict) and only
    # opened/wrote output_path in one shot after the entire loop finished --
    # a mid-run kill meant the file never even existed, total loss instead
    # of partial credit for everything already completed. Flushing after
    # every row (not just closing the file at the end) additionally guards
    # against a row sitting only in Python's internal write buffer, never
    # reaching the OS, at the moment of a kill.
    with open(output_path, "w", encoding="utf-8") as f:
        # Submission-order iteration, not as_completed(): calling
        # result(timeout=X) on an already-finished future is a no-op
        # regardless of X, so as_completed() would make this timeout
        # meaningless. Iterating in submission order (jobs are discovered
        # sorted -- see discover_jobs) and calling result(timeout=X) per
        # future correctly bounds the wait for THAT job specifically, keeps
        # writes in deterministic filename order, while jobs on other
        # workers keep running concurrently in the background regardless of
        # what order we collect results in.
        for job, future in zip(jobs, futures):
            row = None
            try:
                result = future.result(timeout=PER_JOB_TIMEOUT_SECONDS)
            except FutureTimeoutError:
                print(f"[mib] SKIPPED {job.filename}: exceeded {PER_JOB_TIMEOUT_SECONDS}s timeout")
                failed_jobs.append(job.filename)
            except Exception as exc:
                print(f"[mib] SKIPPED {job.filename}: unexpected error: {exc}")
                failed_jobs.append(job.filename)
            else:
                if result["status"] == "failed":
                    print(f"[mib] SKIPPED {result['filename']}: {result['reason']}")
                    failed_jobs.append(result["filename"])
                else:
                    status = f"[mib] OK {result['filename']}: {result['pages_processed']} page(s)"
                    if result["page_failures"]:
                        status += f" ({len(result['page_failures'])} page failure(s): {result['page_failures']})"
                    print(status)
                    row = result.get("prediction")

            # Every discovered job gets a row, even ones that failed or
            # timed out -- the case_id (filename stem) is known regardless,
            # and a placeholder NEEDS_REVIEW prediction scores better than
            # omitting the case entirely (see FALLBACK_PREDICTION_FIELDS).
            # Real stage 4 output is used whenever the job produced one; the
            # placeholder is only the last resort.
            if row is None:
                row = {"case_id": Path(job.filename).stem, **FALLBACK_PREDICTION_FIELDS}

            # Not sort_keys=True -- that alphabetizes (adjudication before
            # applicant_name, etc). JSONL doesn't require any particular key
            # order to score correctly, but matching train_labels.csv's own
            # column order (case_id, applicant_name, ..., adjudication,
            # confidence) makes a row directly comparable to its truth row
            # at a glance. row's own construction (PREDICTION_FIELDS /
            # FALLBACK_PREDICTION_FIELDS) already puts keys in that order --
            # this only has to stop undoing it.
            f.write(json.dumps(row) + "\n")
            f.flush()
            written += 1

    # A future we timed out on may still be running in its worker process --
    # cancel_futures drops anything not yet started; wait=False means we
    # don't block on whatever's still running. In the scoring container,
    # process teardown at the end of the run cleans up any stragglers.
    pool.shutdown(wait=False, cancel_futures=True)

    elapsed = time.monotonic() - started
    print(f"\n[mib] Done in {elapsed:.1f}s. {len(jobs) - len(failed_jobs)}/{len(jobs)} processed.")
    if failed_jobs:
        print(f"[mib] Failed/skipped ({len(failed_jobs)}): {failed_jobs}")
    print(f"[mib] Wrote {written} prediction(s) to {output_path}")