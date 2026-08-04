# MIB Doc Challenge — Solution

An offline, CPU-only pipeline that reads a folder of MIB intake-packet PDFs
(scanned forms, sponsor letters, biometric slips, registry extracts,
adjudicator notes) and writes `predictions.jsonl`: nine extracted fields per
case, an `APPROVED`/`DENIED`/`NEEDS_REVIEW` adjudication, and a calibrated
confidence.

**117.11 / 150** on the official `scripts/evaluate.py` against the full
1,000-case training set, **0 catastrophic false approvals**. See
[`memo.md`](memo.md) for the full technical writeup — approach, engineering
decisions, how everything was validated, failure modes, and what I'd do with
another week.

## Repo layout

```text
Dockerfile              Single-stage image; builds the exact submission contract
run.sh                  Entrypoint: run.sh <input_pdf_dir> <output_predictions_path>
requirements.txt        Runtime Python dependencies
memo.md                 Technical memo
src/
  mib_pipeline/
    cli.py               Argument parsing, hands off to pipeline.run_pipeline
    pipeline.py           Orchestration: discovers PDFs, runs up to 4 worker
                          processes in parallel, streams predictions.jsonl
                          incrementally so a mid-run stop still scores partial
                          output
    models.py             Shared dataclasses/enums used across every stage
    stage1_ingestion/      Reads and renders each PDF page (PyMuPDF)
    stage2_page_processing/  Classifies page type, strips hidden/off-crop
                          text before anything downstream can read it, routes
                          each page to a native-text or OCR path
    stage3_region_ocr/     Region detection (PaddleOCR PP-OCRv5_mobile_det) +
                          recognition (Tesseract/tesserocr), with a
                          cost-gated resolution escalation and per-region
                          quality/retry handling
    stage4_adjudication/   Field extraction, cross-page reconciliation, and
                          the adjudication rule cascade
  tools/
    get_vocabulary.py     Mines closed-vocabulary lists (species codes, home
                          worlds, revoked sponsors, etc.) from
                          data/train_labels.csv into vocab.json
    explore_dataset.py    Profiles a PDF directory (page counts, scanned/
                          rotated/mixed rates) and, given --labels, joins
                          those profiles against train_labels.csv for a
                          label-correlated breakdown
scripts/
  evaluate.py            Official local scorer (truth CSV vs. predictions)
  validate_submission.py  Checks a predictions file matches the submission
                          schema before you rely on evaluate.py's score
  run_docker_submission.py  Runs the built image under the exact resource
                          contract 8090 scores with (--network none, --cpus
                          4, --memory 8g, --read-only, --pids-limit 512,
                          --tmpfs /tmp)
```

## Requirements

Docker is the only hard requirement for running the pipeline — everything
else is baked into the image at build time (Tesseract + trained data, the
PP-OCRv5 detection model weights, all Python dependencies). For local
development outside Docker: Python 3.12, the packages in
`requirements.txt`, and a system Tesseract install with `tesserocr`'s
Cython extension able to compile against it.

## Build and run

```bash
docker build -t mib-submission .

mkdir -p /tmp/mib-output
docker run --rm --network none \
  --mount type=bind,src="/path/to/pdf/dir",dst=/input,readonly \
  --mount type=bind,src="/tmp/mib-output",dst=/output \
  mib-submission /input /output/predictions.jsonl
```

The image accepts exactly two positional arguments — an input directory of
PDFs and an output path — and writes one JSON object per line as each case
finishes, so a mid-run stop is scored on whatever completed rather than
losing the whole batch.

To reproduce the exact resource-limited contract 8090 scores with:

```bash
python3 scripts/run_docker_submission.py \
  --repo . \
  --input-dir /path/to/pdf/dir \
  --output /tmp/mib-output/predictions.jsonl \
  --manifest /path/to/labels_or_manifest.csv
```

## Pipeline

Four stages, one process per PDF, up to 4 running in parallel — parallelism
is per-PDF, not per-page or per-region:

1. **`stage1_ingestion`** — reads and renders each page with PyMuPDF.
2. **`stage2_page_processing`** — classifies page type, strips hidden/
   off-crop text before it can reach anything downstream (structural, not a
   keyword filter — checked by color and position, not wording), and routes
   each page to a native-text or OCR path.
3. **`stage3_region_ocr`** — PaddleOCR (`PP-OCRv5_mobile_det`) finds text
   regions, Tesseract (`tesserocr`, LSTM engine) reads them, with a
   cost-gated resolution escalation and per-region quality/retry handling.
4. **`stage4_adjudication`** — extracts fields (label-anchored + closed-vocab
   fuzzy matching against vocab mined from the corpus, not hardcoded),
   reconciles them across pages by evidence trust, and adjudicates with a
   rule cascade whose confidence is calibrated to measured accuracy.

No LLM, VLM, or network call anywhere in the runtime path.

## Local scoring

```bash
python3 scripts/validate_submission.py \
  --submission /tmp/mib-output/predictions.jsonl \
  --manifest data/train_labels.csv

python3 scripts/evaluate.py \
  --truth data/train_labels.csv \
  --submission /tmp/mib-output/predictions.jsonl \
  --output-json /tmp/mib-output/evaluation.json \
  --case-scores-jsonl /tmp/mib-output/case_scores.jsonl
```

## Development tools

```bash
# Re-mine closed-vocabulary lists (species codes, home worlds, revoked
# sponsors, embargoed worlds, etc.) from the training labels into vocab.json
python3 src/tools/get_vocabulary.py

# Profile a PDF directory -- page counts, scanned/rotated/mixed rates -- and
# optionally join against labels for an outcome-correlated breakdown
python3 src/tools/explore_dataset.py data/train --labels data/train_labels.csv
```

## Compliance

- Offline: no network access, no LLM/VLM/cloud OCR calls anywhere in the
  runtime path — classical CV (OpenCV, PyMuPDF), Tesseract, hand-written
  rules, and vocab tables mined from the training labels.
- CPU only, no GPU.
- Runs clean under the full scoring contract: `--network none`, 4 vCPU /
  8 GiB RAM, `--read-only` with `/tmp` as the only writable path,
  `--pids-limit 512`.
- Image size ~0.8 GiB (cap 4 GiB); model artifacts ~5 MB combined (caps:
  250 MiB/artifact, 1 GiB total).
- Measured 2.91s/PDF average on the full 1,000-case training set, against a
  6s/PDF budget.
- Ran the full 5,000-PDF validation set end to end under the exact scoring
  contract: 15501.8s total (3.10s/PDF average), 5,000/5,000 processed and
  format-valid, 0 missing case IDs.

## License

MIT — see [`LICENSE`](LICENSE).
