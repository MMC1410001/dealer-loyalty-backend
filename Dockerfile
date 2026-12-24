# syntax=docker/dockerfile:1
#
# Collection Shade Master (shade/base lists) uses per-product JSON shards:
#   backend/data/improved/json_files/collection_shade_master/manifest.json
#   backend/data/improved/json_files/collection_shade_master/products/{code}.json
#
# Build targets (DevOps):
#   release              — default; shards must already exist under backend/ (CI pre-build)
#   release-from-xlsx    — build shards inside Docker from "Collection Shade Master.xlsx" at repo root
#
# Examples:
#   docker build --target release -t acme-paints-be .
#   docker build --target release-from-xlsx -t acme-paints-be .

FROM python:3.11-slim AS release

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PYTHONPATH=/app

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    tesseract-ocr \
    poppler-utils \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

RUN useradd -m -u 1000 appuser

COPY backend/requirements.txt ./requirements.txt
RUN pip install --no-cache-dir -r requirements.txt

COPY --chown=appuser:appuser backend ./backend

# json_index.sqlite (~7 MB) ships in backend/kb/json/ — no runtime Excel / no 400 MB shade index.
# Fail the image build if shade shards are missing (manifest + at least one product file).
RUN python - <<'PY'
import json
import sys
from pathlib import Path

root = Path("backend/data/improved/json_files/collection_shade_master")
manifest = root / "manifest.json"
if not manifest.is_file():
    sys.exit(
        "ERROR: Collection Shade Master manifest missing.\n"
        "  Run before docker build:\n"
        "    python backend/scripts/build_collection_shade_master.py\n"
        "  Or use: docker build --target release-from-xlsx .\n"
    )
doc = json.loads(manifest.read_text(encoding="utf-8"))
expected = int((doc.get("doc_meta") or {}).get("product_count") or len(doc.get("products") or []))
products_dir = root / "products"
shards = list(products_dir.glob("*.json")) if products_dir.is_dir() else []
if expected < 1 or len(shards) < 1:
    sys.exit(
        f"ERROR: Collection Shade Master shards missing "
        f"(manifest products={expected}, shard files={len(shards)}).\n"
        "  Pre-build in CI or use --target release-from-xlsx with the Excel workbook in build context."
    )
print(f"Collection Shade Master OK: {expected} products, {len(shards)} shard files")
PY

USER appuser

EXPOSE 8000

ENV UVICORN_WORKERS=8
CMD ["sh", "-c", "uvicorn backend.app.main:app --host 0.0.0.0 --port 8000 --workers ${UVICORN_WORKERS}"]


# Build shade shards from Excel during image build (workbook must be at repo root in build context).
FROM release AS release-from-xlsx

USER root

COPY ["Collection Shade Master.xlsx", "/tmp/Collection Shade Master.xlsx"]

RUN python backend/scripts/build_collection_shade_master.py \
        --xlsx "/tmp/Collection Shade Master.xlsx" \
    && rm -f "/tmp/Collection Shade Master.xlsx" \
    && chown -R appuser:appuser \
        /app/backend/data/improved/json_files/collection_shade_master \
        /app/backend/kb/json

USER appuser
