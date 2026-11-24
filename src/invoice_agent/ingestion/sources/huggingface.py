"""Fuente Hugging Face Hub (solo API HTTP; NO usa `datasets` ni ejecuta codigo del repo).

Politica `trust_remote_code=False`: el pipeline nunca importa la libreria `datasets`
ni ejecuta scripts del repositorio. Los archivos de codigo (p. ej. los `.py` que
el equipo reporta en DS-03) se EXCLUYEN de la ingestion y se registran como
omitidos. Los textos de la ficha (README/cardData) son datos no confiables: se
sanitizan, se limitan y solo se registran como "declarados por la fuente".

Nombres remotos con `<` y `>` (p. ej. los shards de CATMuS, `L<spa>.C<18>...parquet`):
  - se aceptan SOLO como nombres remotos (`safe_relative_path(..., allow_angle_brackets=True)`)
    manteniendo el resto de controles (traversal, controles, unidades, longitud);
  - la URL de descarga usa el nombre ORIGINAL codificado por segmento (`<` -> %3C, `>` -> %3E);
  - la clave del Blob (`RemoteFile.path`) sustituye `<`/`>` por `_` de forma determinista y se
    revalida con las reglas estrictas; `source_path` conserva el nombre original;
  - dos nombres que colapsen a la misma clave abortan el plan (fail-closed).

`source.include_patterns` (opcional) limita la ingesta a los archivos cuyo nombre REMOTO
coincide con algun glob seguro; el resto se registra como `skipped` (`excluded_by_filter`).
"""

from __future__ import annotations

from typing import Any
from urllib.parse import quote

from invoice_agent.ingestion.catalog import HF_COMMIT_SHA, DatasetEntry
from invoice_agent.ingestion.errors import SecurityError, SourceError
from invoice_agent.ingestion.filters import IncludeFilter
from invoice_agent.ingestion.hashing import normalize_sha256
from invoice_agent.ingestion.http import SafeHttpClient
from invoice_agent.ingestion.security import (
    safe_relative_path,
    sanitize_text,
    to_blob_relative_path,
)
from invoice_agent.ingestion.sources import RemoteFile, SourcePlan

HF_HOST = "huggingface.co"
CODE_EXTENSIONS = frozenset(
    {".py", ".pyc", ".pyo", ".sh", ".bash", ".bat", ".cmd", ".ps1", ".exe", ".dll", ".so", ".js"}
)
_CARD_FILES = frozenset({"readme.md"})


def _extension(path: str) -> str:
    name = path.rsplit("/", 1)[-1]
    dot = name.rfind(".")
    return name[dot:].lower() if dot > 0 else ""


def _declared_values(card_data: Any) -> dict[str, Any]:
    """Extrae unos pocos campos de cardData como TEXTO acotado (nunca como instrucciones)."""
    declared: dict[str, Any] = {"status": "declared_by_source_unverified"}
    if not isinstance(card_data, dict):
        return declared
    for field_name in ("license", "language", "task_categories", "pretty_name"):
        value = card_data.get(field_name)
        if isinstance(value, str):
            declared[field_name] = sanitize_text(value, 120)
        elif isinstance(value, list):
            declared[field_name] = [sanitize_text(v, 60) for v in value[:20]]
    return declared


class HuggingFaceSource:
    token_hosts = frozenset({HF_HOST})

    def __init__(self, client: SafeHttpClient, token: str | None = None) -> None:
        self._client = client
        self._token = token

    def bearer_token(self) -> str | None:
        return self._token

    def plan(self, entry: DatasetEntry) -> SourcePlan:
        if entry.kind != "huggingface" or not entry.repo_id:
            raise SourceError("la entrada del catalogo no es de Hugging Face")
        revision = entry.revision if HF_COMMIT_SHA.match(entry.revision) else "main"
        url = (
            f"https://{HF_HOST}/api/datasets/{entry.repo_id}/revision/"
            f"{quote(revision, safe='')}?blobs=true"
        )
        info = self._client.get_json(url, bearer_token=self._token, token_hosts=self.token_hosts)
        if not isinstance(info, dict):
            raise SourceError("respuesta inesperada de la API de Hugging Face")
        sha = info.get("sha")
        if not isinstance(sha, str) or not HF_COMMIT_SHA.match(sha):
            raise SourceError("la API no devolvio un SHA de commit valido")
        if HF_COMMIT_SHA.match(entry.revision) and sha != entry.revision:
            raise SourceError("el SHA resuelto no coincide con la revision fijada en el catalogo")
        siblings = info.get("siblings")
        if not isinstance(siblings, list):
            raise SourceError("la API no devolvio la lista de archivos")

        plan = SourcePlan(
            kind="huggingface",
            revision=sha,
            declared=_declared_values(info.get("cardData")),
        )
        if revision == "main":
            plan.notes.append("revision no fijada: se resolvio `main`; fijar el SHA en el catalogo")
        include = IncludeFilter(entry.include_patterns) if entry.include_patterns else None
        for sibling in siblings:
            if not isinstance(sibling, dict) or not isinstance(sibling.get("rfilename"), str):
                plan.skipped.append({"path": "?", "reason": "entrada_ilegible"})
                continue
            raw_path = sibling["rfilename"]
            try:
                # Nombre REMOTO: admite `<` y `>` (CATMuS: `L<spa>.C<18>...parquet`) y mantiene
                # todo el resto de validaciones (traversal, controles, unidades, longitud...).
                parts = safe_relative_path(raw_path, allow_angle_brackets=True)
                blob_path = to_blob_relative_path(raw_path)  # clave segura: sin `<` ni `>`
            except SecurityError:
                plan.skipped.append({"path": sanitize_text(raw_path, 80), "reason": "unsafe_path"})
                continue
            source_path = "/".join(parts)
            if include is not None and not include.matches(source_path):
                plan.skipped.append({"path": source_path, "reason": "excluded_by_filter"})
                continue
            if _extension(source_path) in CODE_EXTENSIONS:
                plan.skipped.append({"path": source_path, "reason": "executable_code_not_ingested"})
                continue
            lfs = sibling.get("lfs") if isinstance(sibling.get("lfs"), dict) else {}
            size = sibling.get("size")
            if not isinstance(size, int) or isinstance(size, bool) or size < 0:
                size = lfs.get("size") if isinstance(lfs.get("size"), int) else None
            # La URL usa el nombre ORIGINAL codificado por segmento (`<` -> %3C, `>` -> %3E).
            file_url = f"https://{HF_HOST}/datasets/{entry.repo_id}/resolve/{sha}/" + "/".join(
                quote(part, safe="") for part in raw_path.split("/")
            )
            plan.files.append(
                RemoteFile(
                    path=blob_path,
                    url=file_url,
                    size=size,
                    sha256=normalize_sha256(lfs.get("sha256")),
                    kind="card" if blob_path.lower() in _CARD_FILES else "data",
                    source_path=source_path,
                )
            )
        if include is not None:
            plan.notes.append(
                f"filtro include_patterns activo: {len(plan.files)} archivos incluidos, "
                f"{sum(1 for s in plan.skipped if s['reason'] == 'excluded_by_filter')} excluidos"
            )
        plan.validate_unique_paths()  # fail-closed: dos nombres no pueden compartir clave de Blob
        plan.files.sort(key=lambda f: f.path)
        return plan
