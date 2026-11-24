# syntax=docker/dockerfile:1
#
# Imagen del Container Apps Job de ingestion (solo codigo; no contiene datos ni secretos).
#
# Reproducibilidad: la imagen base esta fijada por digest (indice multi-arquitectura
# de python:3.12-slim-bookworm, version 3.12.16, obtenido el 2026-11-24 con
# `docker buildx imagetools inspect python:3.12-slim-bookworm`). Container Apps ejecuta
# linux/amd64, cuyo manifiesto es:
#   sha256:1475c4f5b6bcb7d35e57661d6f5d7429ec4041275633c15f2b49350ac898276d
# Para actualizar parches de seguridad, repetir el comando, reemplazar el digest, reconstruir y
# volver a validar (ver infra/bicep/README.md). Tambien se puede sustituir al construir:
#   docker build --build-arg BASE_IMAGE=python:3.12-slim-bookworm@sha256:<digest> -t <acr>/invoice-agent-ingest:<tag> .
# Las dependencias se instalan SOLO desde el lock con hashes (`--require-hashes`).
ARG BASE_IMAGE=python:3.12-slim-bookworm@sha256:b1233897230b2046795042a642dc2a1849774c60469bb57d1a90622b501443a0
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

# Por defecto la imagen SOLO valida su configuracion (`selfcheck`: sin red ni escrituras), de modo
# que iniciar el job sin argumentos nunca descarga ni escribe datos. `plan` e `ingest` se piden de
# forma explicita (`--args plan` / `--args ingest`, ver "Operar el job" en infra/bicep/README.md).
ENTRYPOINT ["python", "-m", "invoice_agent.ingestion"]
CMD ["selfcheck"]
