FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    tesseract-ocr \
    tesseract-ocr-eng \
    tesseract-ocr-osd \
    libgl1 \
    libglib2.0-0 \
    libsm6 \
    libxext6 \
    libxrender1 \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt /app/requirements.txt
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir -r /app/requirements.txt

COPY app /app/app
COPY docling_artifacts /opt/docling/models

ENV DOCLING_ARTIFACTS_PATH=/opt/docling/models \
    TESSDATA_PREFIX=/usr/share/tesseract-ocr/5/tessdata

RUN test -f "$DOCLING_ARTIFACTS_PATH/.docling-artifacts-ready"

ENV APP_ENV=cloud \
    VECTOR_BACKEND=firestore \
    METADATA_BACKEND=firestore \
    STORAGE_BACKEND=gcs \
    PORT=8080

EXPOSE 8080

CMD ["sh", "-c", "uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-8080}"]
