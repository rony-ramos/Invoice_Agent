# syntax=docker/dockerfile:1
#
# Imagen del Container Apps Job de ingestion (solo codigo; no contiene datos ni secretos).
#
# Reproducibilidad: fija la imagen base por digest al construir
#   docker build --build-arg BASE_IMAGE=python:3.12-slim-bookworm@sha256:<digest> -t <acr>/invoice-agent-ingest:<tag> .
# (el digest se obtiene con `docker buildx imagetools inspect python:3.12-slim-bookworm`).
# Las dependencias se instalan SOLO desde el lock con hashes (`--require-hashes`).
ARG BASE_IMAGE=python:3.12-slim-bookworm
FROM ${BASE_IMAGE}

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PYTHONPATH=/app/src

WORKDIR /app

COPY requirements/ingestion.lock.txt requirements/ingestion.lock.txt
RUN pip install --require-hashes --no-deps -r requirements/ingestion.lock.txt

COPY src/ src/
COPY data/catalog/ data/catalog/

# Usuario sin privilegios; el job no necesita escribir en disco (descarga directa a Blob).
RUN useradd --system --uid 10001 --no-create-home --shell /usr/sbin/nologin ingest
USER 10001

ENTRYPOINT ["python", "-m", "invoice_agent.ingestion"]
CMD ["selfcheck"]
