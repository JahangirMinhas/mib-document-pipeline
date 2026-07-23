from __future__ import annotations
from pathlib import Path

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
        raise FileNotFoundError(f"Input directory does not exist: {input_dir}")

    pdf_files = sorted(input_dir.glob("*.pdf"))

    output_path.parent.mkdir(parents=True, exist_ok=True)

    print(f"Found {len(pdf_files)} PDF files.")
    print(f"Output will be written to {output_path}")

    output_path.write_text("", encoding="utf-8")


if __name__ == "__main__":
    main()