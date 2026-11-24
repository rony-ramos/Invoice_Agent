"""Fuente Roboflow Universe.

CONTRATO DE API NO VERIFICADO (pending_verification): este adaptador asume que
`api.roboflow.com` acepta la clave en la cabecera `Authorization: Bearer` y que la
exportacion devuelve `export.link`. Como la politica prohibe pasar secretos por
la query string, el adaptador NUNCA implementa ese respaldo. Si la primera
ejecucion de `plan` en Azure demuestra que la API exige `api_key` en la URL, el
equipo debe decidir y aprobar una excepcion documentada (ver data/pipelines/README.md);
hasta entonces, la ingestion de DS-02 falla de forma segura.
"""

from __future__ import annotations

from typing import Any
from urllib.parse import quote

from invoice_agent.ingestion.catalog import DatasetEntry, require_pinned
from invoice_agent.ingestion.errors import ConfigError, SourceError
from invoice_agent.ingestion.http import SafeHttpClient
from invoice_agent.ingestion.sources import RemoteFile, SourcePlan

API_HOST = "api.roboflow.com"


class RoboflowSource:
    token_hosts = frozenset({API_HOST})

    def __init__(self, client: SafeHttpClient, api_key: str | None = None) -> None:
        self._client = client
        self._api_key = api_key

    def bearer_token(self) -> str | None:
        return self._api_key

    def plan(self, entry: DatasetEntry) -> SourcePlan:
        if entry.kind != "roboflow" or not entry.workspace or not entry.project:
            raise SourceError("la entrada del catalogo no es de Roboflow")
        if not self._api_key:
            raise ConfigError("falta ROBOFLOW_API_KEY (debe llegar desde Key Vault)")
        pinned = require_pinned(entry)  # exige version y formato exactos
        base = (
            f"https://{API_HOST}/{quote(entry.workspace, safe='')}/"
            f"{quote(entry.project, safe='')}/{pinned.version}"
        )
        info = self._client.get_json(
            f"{base}/{quote(str(pinned.export_format), safe='')}",
            bearer_token=self._api_key,
            token_hosts=self.token_hosts,
        )
        link = self._export_link(info)
        plan = SourcePlan(
            kind="roboflow",
            revision=f"v{pinned.version}",
            declared={"status": "declared_by_source_unverified"},
        )
        plan.files.append(
            RemoteFile(
                path=f"export-{pinned.export_format}-v{pinned.version}.zip",
                url=link,
                size=None,
                sha256=None,
                kind="export",
            )
        )
        plan.notes.append("tamano y hash de la exportacion no publicados: se calculan al descargar")
        return plan

    @staticmethod
    def _export_link(info: Any) -> str:
        export = info.get("export") if isinstance(info, dict) else None
        link = export.get("link") if isinstance(export, dict) else None
        if not isinstance(link, str) or not link.startswith("https://"):
            raise SourceError("respuesta inesperada de Roboflow: falta `export.link`")
        return link
