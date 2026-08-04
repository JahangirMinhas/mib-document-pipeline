FROM python:3.12-slim

WORKDIR /app

ENV PYTHONUNBUFFERED=1
ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONPATH=/app/src
ENV OMP_THREAD_LIMIT=1
ENV PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK=True

# libtesseract-dev/libleptonica-dev/pkg-config/build-essential are only
# needed to compile tesserocr's Cython extension against libtesseract at
# build time -- tesseract-ocr (+ eng trained data) is the actual offline
# OCR engine needed at runtime. libgl1/libglib2.0-0 are runtime shared libs
# opencv/paddle need even in headless mode. Single-stage image (no
# multi-stage strip of the build deps): simpler, and well within the 4 GiB
# image cap.
RUN apt-get update && apt-get install -y --no-install-recommends \
    tesseract-ocr \
    tesseract-ocr-eng \
    libtesseract-dev \
    libleptonica-dev \
    pkg-config \
    build-essential \
    libgl1 \
    libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

# tesserocr's PyTessBaseAPI doesn't reliably auto-discover the trained-data
# directory the way the `tesseract` CLI does -- point it explicitly at
# where Debian's tesseract-ocr package actually installs it (confirmed via
# `find / -iname tessdata` in the built image; matches the tesseract-ocr
# 5.x package layout on this base image).
ENV TESSDATA_PREFIX=/usr/share/tesseract-ocr/5/tessdata

COPY requirements.txt /app/requirements.txt

RUN pip install --no-cache-dir -r /app/requirements.txt

# paddleocr's own install pulls in a GUI-enabled opencv-python variant that
# conflicts with opencv-python-headless above -- force it back afterward.
RUN pip install --no-cache-dir --force-reinstall opencv-python-headless

# Bake the PP-OCRv5 detection model weights into the image at build time so
# stage 3 never needs a runtime download -- the scoring container has no
# network access.
RUN python -c "from paddleocr import TextDetection; TextDetection(model_name='PP-OCRv5_mobile_det', enable_mkldnn=False)"

COPY src /app/src
COPY run.sh /app/run.sh

RUN chmod +x /app/run.sh

ENTRYPOINT ["/app/run.sh"]