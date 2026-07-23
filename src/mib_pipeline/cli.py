from __future__ import annotations
from pathlib import Path
from mib_pipeline.pipeline import run_pipeline

import sys


def main() -> None:
    if len(sys.argv) != 3:
        raise SystemExit(
            "Usage: python -m mib_pipeline.cli "
            "<input_pdf_dir> <output_predictions_path>"
        )

    input_dir = Path(sys.argv[1])
    output_path = Path(sys.argv[2])

    if not input_dir.exists():
        raise SystemExit(
            f"Input directory does not exist: {input_dir}"
        )

    if not input_dir.is_dir():
        raise SystemExit(
            f"Input path is not a directory: {input_dir}"
        )

    run_pipeline(input_dir, output_path)


if __name__ == "__main__":
    main()