"""Lectura del catalogo de datasets y compuerta de versiones fijadas (pinning)."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

from invoice_agent.ingestion.errors import ConfigError, NotPinnedError
from invoice_agent.ingestion.filters import IncludeFilter

PENDING = "pending_verification"
HF_COMMIT_SHA = re.compile(r"^[0-9a-f]{40}$")
HF_REPO_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*/[A-Za-z0-9][A-Za-z0-9._-]*$")
ROBOFLOW_SLUG = re.compile(r"^[a-z0-9][a-z0-9._-]*$")
DATASET_ID = re.compile(r"^DS-[0-9]{2}$")
ROBOFLOW_EXPORT_FORMATS = frozenset(
    {"coco", "yolov5pytorch", "yolov8", "yolov9", "voc", "createml", "csv", "tfrecord"}
)
DISCARDED_NAMES = ("mmuisd", "dysgraphia")  # datasets descartados: nunca deben aparecer


@dataclass(frozen=True)
class DatasetEntry:
    id: str
    name: str
    platform: str
    url: str
    kind: str  # "huggingface" | "roboflow"
    repo_id: str | None
    workspace: str | None
    project: str | None
    revision: str  # SHA de commit (HF) o "pending_verification"
    version: str  # version de Roboflow o "pending_verification"
    export_format: str
    raw: dict[str, Any]
    # Solo Hugging Face: globs sobre la ruta remota. Vacio = sin filtro (se ingiere todo lo seguro).
    include_patterns: tuple[str, ...] = ()


@dataclass(frozen=True)
class PinnedSource:
    kind: str
    revision: str | None = None  # HF
    version: int | None = None  # Roboflow
    export_format: str | None = None  # Roboflow


def _parse_include_patterns(dataset_id: str, kind: str, value: object) -> tuple[str, ...]:
    """Valida `source.include_patterns` (opcional). Un filtro mal formado nunca se ignora."""
    if value is None:
        return ()
    if kind != "huggingface":
        raise ConfigError(f"{dataset_id}: `include_patterns` solo se admite en Hugging Face")
    if not isinstance(value, list) or not value:
        raise ConfigError(
            f"{dataset_id}: `include_patterns` debe ser una lista no vacia "
            "(omite la clave para no filtrar)"
        )
    try:
        return IncludeFilter(value).patterns
    except ConfigError as exc:
        raise ConfigError(f"{dataset_id}: {exc}") from exc


def _entry_from_mapping(item: dict[str, Any]) -> DatasetEntry:
    dataset_id = str(item.get("id", ""))
    if not DATASET_ID.match(dataset_id):
        raise ConfigError(f"id de dataset no valido: {dataset_id!r}")
    source = item.get("source")
    if not isinstance(source, dict):
        raise ConfigError(f"{dataset_id}: falta el bloque `source`")
    kind = str(source.get("kind", ""))
    url = str(item.get("url", ""))
    host = (urlsplit(url).hostname or "").lower()
    path = urlsplit(url).path.strip("/")
    repo_id = workspace = project = None
    if kind == "huggingface":
        repo_id = str(source.get("repo_id", ""))
        if not HF_REPO_ID.match(repo_id) or host != "huggingface.co":
            raise ConfigError(f"{dataset_id}: fuente Hugging Face no valida")
        if path != f"datasets/{repo_id}":
            raise ConfigError(f"{dataset_id}: `repo_id` no coincide con la URL")
    elif kind == "roboflow":
        workspace = str(source.get("workspace", ""))
        project = str(source.get("project", ""))
        if not (ROBOFLOW_SLUG.match(workspace) and ROBOFLOW_SLUG.match(project)):
            raise ConfigError(f"{dataset_id}: fuente Roboflow no valida")
        if host != "universe.roboflow.com" or path != f"{workspace}/{project}":
            raise ConfigError(f"{dataset_id}: workspace/project no coinciden con la URL")
    else:
        raise ConfigError(f"{dataset_id}: `source.kind` desconocido")
    include_patterns = _parse_include_patterns(dataset_id, kind, source.get("include_patterns"))
    return DatasetEntry(
        id=dataset_id,
        name=str(item.get("name", "")),
        platform=str(item.get("platform", "")),
        url=url,
        kind=kind,
        repo_id=repo_id,
        workspace=workspace,
        project=project,
        revision=str(source.get("revision", PENDING)),
        version=str(source.get("version", PENDING)),
        export_format=str(source.get("export_format", PENDING)),
        raw=item,
        include_patterns=include_patterns,
    )


def load_catalog(path: str | Path) -> dict[str, DatasetEntry]:
    import yaml  # noqa: PLC0415 - dependencia del extra `ingestion`

    with open(path, encoding="utf-8") as handle:  # noqa: PTH123
        data = yaml.safe_load(handle)
    if not isinstance(data, dict) or not isinstance(data.get("datasets"), list):
        raise ConfigError("catalogo invalido: falta la lista `datasets`")
    entries: dict[str, DatasetEntry] = {}
    for item in data["datasets"]:
        if not isinstance(item, dict):
            raise ConfigError("catalogo invalido: entrada que no es un mapa")
        lowered = str(item.get("name", "")).lower()
        if any(word in lowered for word in DISCARDED_NAMES):
            raise ConfigError("el catalogo contiene un dataset descartado")
        entry = _entry_from_mapping(item)
        if entry.id in entries:
            raise ConfigError(f"id duplicado en el catalogo: {entry.id}")
        entries[entry.id] = entry
    return entries


def require_pinned(entry: DatasetEntry) -> PinnedSource:
    """Exige revision/version exacta antes de ingerir. Lanza NotPinnedError si falta."""
    if entry.kind == "huggingface":
        if not HF_COMMIT_SHA.match(entry.revision):
            raise NotPinnedError(
                f"{entry.id}: fija `source.revision` con el SHA de commit exacto (40 hex)"
            )
        return PinnedSource("huggingface", revision=entry.revision)
    if not entry.version.isdigit():
        raise NotPinnedError(f"{entry.id}: fija `source.version` (entero de Roboflow)")
    if entry.export_format not in ROBOFLOW_EXPORT_FORMATS:
        raise NotPinnedError(f"{entry.id}: fija `source.export_format` con un formato valido")
    return PinnedSource("roboflow", version=int(entry.version), export_format=entry.export_format)
