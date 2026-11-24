"""Punto de entrada del Container Apps Job: `python -m invoice_agent.ingestion`.

Subcomandos: `selfcheck` (valida configuracion, sin red), `plan` (metadatos y
estimacion) e `ingest` (descarga real). El dataset llega por `--dataset` o INGEST_DATASET_ID.
Los secretos (ROBOFLOW_API_KEY, HF_TOKEN) solo se leen del entorno; nunca de argumentos.

Que se ejecuta por defecto: la imagen declara `CMD ["selfcheck"]`, asi que una ejecucion del
job SIN argumentos solo valida la configuracion (sin red ni escrituras). `plan` e `ingest`
se piden de forma explicita (`--args plan` / `--args ingest`). INGEST_MODE solo se consulta
cuando NO hay subcomando (p. ej. ejecucion local sin argumentos) y el job no la define.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
from collections.abc import Mapping, Sequence
from typing import Any

from invoice_agent.ingestion.catalog import load_catalog
from invoice_agent.ingestion.config import Settings
from invoice_agent.ingestion.errors import ConfigError, IngestionError
from invoice_agent.ingestion.http import SafeHttpClient
from invoice_agent.ingestion.pipeline import RunContext, ingest_summary, run_ingest, run_plan
from invoice_agent.ingestion.security import sanitize_text
from invoice_agent.ingestion.sinks import build_azure_sink
from invoice_agent.ingestion.sources import Source
from invoice_agent.ingestion.sources.huggingface import HuggingFaceSource
from invoice_agent.ingestion.sources.roboflow import RoboflowSource

LOGGER = logging.getLogger("invoice_agent.ingestion")


class _JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, Any] = {
            "level": record.levelname,
            "event": sanitize_text(record.getMessage(), 300),
        }
        extra = getattr(record, "fields", None)
        if isinstance(extra, dict):
            payload.update(extra)
        return json.dumps(payload, ensure_ascii=False, sort_keys=True)


def _configure_logging() -> None:
    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(_JsonFormatter())
    LOGGER.handlers[:] = [handler]
    LOGGER.setLevel(logging.INFO)
    LOGGER.propagate = False


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="invoice-agent-ingest", description=__doc__)
    parser.add_argument("command", nargs="?", choices=("selfcheck", "plan", "ingest"))
    parser.add_argument("--dataset", help="ID del catalogo (p. ej. DS-04); o INGEST_DATASET_ID")
    return parser


def _build_source(kind: str, settings: Settings, client: SafeHttpClient) -> Source:
    if kind == "huggingface":
        return HuggingFaceSource(client, settings.hf_token)
    return RoboflowSource(client, settings.roboflow_api_key)


def main(argv: Sequence[str] | None = None, env: Mapping[str, str] | None = None) -> int:
    _configure_logging()
    try:
        args = _build_parser().parse_args(argv)
        settings = Settings.from_env(env if env is not None else os.environ)
        command = args.command or settings.mode
        if command is None:
            raise ConfigError("indica un subcomando o INGEST_MODE (plan|ingest)")
        LOGGER.info("configuracion valida", extra={"fields": settings.public_summary()})
        if command == "selfcheck":
            return 0
        dataset_id = args.dataset or settings.dataset_id
        if not dataset_id:
            raise ConfigError("falta el dataset: --dataset o INGEST_DATASET_ID")
        entry = load_catalog(settings.catalog_path).get(dataset_id)
        if entry is None:
            raise ConfigError(f"dataset desconocido: {sanitize_text(dataset_id, 20)}")
        client = SafeHttpClient(settings.allowlist())
        sink = build_azure_sink(settings.storage_account_url, settings.managed_identity_client_id)
        ctx = RunContext(settings=settings, sink=sink, client=client)
        source = _build_source(entry.kind, settings, client)
        if command == "plan":
            report = run_plan(ctx, entry, source)
            LOGGER.info("plan completado", extra={"fields": {"estimate": report["estimate"]}})
        else:
            manifest = run_ingest(ctx, entry, source)
            LOGGER.info(
                "ingestion completada", extra={"fields": {"summary": ingest_summary(manifest)}}
            )
        return 0
    except IngestionError as exc:
        LOGGER.error(
            "ejecucion fallida",
            extra={"fields": {"error_type": type(exc).__name__, "detail": sanitize_text(exc, 300)}},
        )
        return exc.exit_code
    except SystemExit as exc:  # argparse (uso incorrecto o --help)
        return int(exc.code) if isinstance(exc.code, int) else 2
    except Exception as exc:  # error inesperado (p. ej. SDK de Azure): solo se registra el tipo
        LOGGER.error("error inesperado", extra={"fields": {"error_type": type(exc).__name__}})
        return 1


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
