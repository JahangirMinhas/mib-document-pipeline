FROM python:3.12-slim

WORKDIR /app

ENV PYTHONUNBUFFERED=1
ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONPATH=/app/src
ENV OMP_THREAD_LIMIT=1

# libtesseract-dev/libleptonica-dev/pkg-config/build-essential are only
# needed to compile tesserocr's Cython extension against libtesseract at
# build time -- tesseract-ocr (+ eng/osd trained data) is the actual
# offline OCR engine needed at runtime. Single-stage image (no multi-stage
# strip of the build deps): simpler, and well within the 4 GiB image cap.
RUN apt-get update && apt-get install -y --no-install-recommends \
    tesseract-ocr \
    tesseract-ocr-eng \
    tesseract-ocr-osd \
    libtesseract-dev \
    libleptonica-dev \
    pkg-config \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

# tesserocr's PyTessBaseAPI doesn't reliably auto-discover the trained-data
# directory the way the `tesseract` CLI does -- point it explicitly at
# where Debian's tesseract-ocr package actually installs it (confirmed via
# `find / -iname tessdata` in the built image; matches the tesseract-ocr
# 5.x package layout on this base image).
ENV TESSDATA_PREFIX=/usr/share/tesseract-ocr/5/tessdata

COPY requirements.txt /app/requirements.txt

RUN pip install --no-cache-dir -r /app/requirements.txt

COPY src /app/src
COPY run.sh /app/run.sh

RUN chmod +x /app/run.sh

ENTRYPOINT ["/app/run.sh"]