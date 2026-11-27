"""Registro de correcciones humanas (Active Learning) para facturas extraidas por el agente.

`AnnotationStore` aplica las correcciones del revisor (`invoice_number`, `issue_date`,
`total`, nota opcional) sobre la factura original, re-valida el resultado con
`validate_invoice` y:

- si Azure Storage esta configurado, sube el JSON a
  `web-feedback/<YYYY-MM-DD>/<document_id>-<short_uuid>.json` con identidad de Entra ID
  (`ManagedIdentityCredential` / `DefaultAzureCredential`) y `overwrite=False`;
- si no, devuelve el JSON validado para inspeccion/descarga local, sin lanzar error.

El registro nunca contiene bytes de imagen ni claves fuera de `invoice.json`.
"""

from __future__ import annotations

import copy
import json
import logging
import math
import re
import uuid
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from datetime import UTC, datetime
from functools import lru_cache
from typing import Any

from invoice_agent.agent.agent import _parse_amount
from invoice_agent.agent.validate import resolve_schema_path, validate_invoice

logger = logging.getLogger(__name__)

BLOB_PREFIX = "web-feedback"
RECORD_TYPE = "invoice_correction"
RECORD_SCHEMA_VERSION = 1
EDITABLE_FIELDS = ("invoice_number", "issue_date", "total")
MAX_NOTE_CHARS = 500
MAX_INVOICE_NUMBER_CHARS = 64

_SAFE_ID_RE = re.compile(r"[^A-Za-z0-9._-]+")
_DATA_URI_RE = re.compile(r"^\s*data:[a-z]+/[a-z0-9.+-]+;base64,", re.IGNORECASE)


class AnnotationError(ValueError):
    """Entrada de anotacion invalida (mensaje apto para mostrar al usuario)."""


@dataclass(frozen=True)
class AnnotationResult:
    """Resultado de `AnnotationStore.save`."""

    record: dict[str, Any]
    saved_remotely: bool
    blob_name: str | None
    message: str
    validation: dict[str, Any] = field(default_factory=dict)

    def to_json(self) -> str:
        return json.dumps(self.record, ensure_ascii=False, indent=2, sort_keys=True)


@lru_cache(maxsize=1)
def _schema_root_keys() -> frozenset[str]:
    with resolve_schema_path().open("r", encoding="utf-8") as handle:
        schema = json.load(handle)
    return frozenset(schema.get("properties", {}))


def _assert_no_binary(value: Any, path: str = "invoice") -> None:
    """Rechaza bytes, imagenes PIL/NumPy o data URIs en cualquier nivel."""
    if isinstance(value, (bytes, bytearray, memoryview)):
        raise AnnotationError(f"{path}: no se admiten datos binarios en la anotacion")
    if isinstance(value, str):
        if _DATA_URI_RE.match(value):
            raise AnnotationError(f"{path}: no se admiten imagenes embebidas (data URI)")
        return
    if isinstance(value, Mapping):
        for key, item in value.items():
            _assert_no_binary(item, f"{path}.{key}")
        return
    if isinstance(value, (list, tuple)):
        for index, item in enumerate(value):
            _assert_no_binary(item, f"{path}[{index}]")
        return
    if value is None or isinstance(value, (bool, int, float)):
        return
    # PIL.Image, numpy.ndarray, archivos, etc.: nada que no sea JSON plano.
    raise AnnotationError(f"{path}: tipo no serializable en la anotacion ({type(value).__name__})")


def _coerce_total(raw: Any) -> float | None:
    if raw is None:
        return None
    if isinstance(raw, bool):
        raise AnnotationError("total debe ser un numero")
    if isinstance(raw, (int, float)):
        value = float(raw)
    else:
        text = str(raw).strip()
        if not text:
            return None
        cleaned = re.sub(r"(?i)^(?:s/\.?|[a-z]{3}|[$€£])\s*", "", text)
        parsed = _parse_amount(cleaned)
        if parsed is None:
            raise AnnotationError(f"total no es un numero valido: {text[:32]!r}")
        value = parsed
    if not math.isfinite(value):
        raise AnnotationError("total debe ser un numero finito")
    return value


def _clean_text(raw: Any, *, name: str, max_chars: int) -> str | None:
    if raw is None:
        return None
    text = str(raw).strip()
    if not text:
        return None
    if len(text) > max_chars:
        raise AnnotationError(f"{name} supera {max_chars} caracteres")
    return text


def _safe_document_id(document_id: Any) -> str:
    cleaned = _SAFE_ID_RE.sub("-", str(document_id or "")).strip("-.")[:64]
    return cleaned or "doc"


class AnnotationStore:
    """Construye, valida y guarda registros de correccion humana."""

    def __init__(
        self,
        *,
        account_name: str | None = None,
        container: str | None = None,
        client_id: str | None = None,
        blob_service_client: Any = None,
        clock: Callable[[], datetime] | None = None,
        id_factory: Callable[[], str] | None = None,
    ) -> None:
        self.account_name = (account_name or "").strip() or None
        self.container = (container or "").strip() or None
        self._client_id = (client_id or "").strip() or None
        self._blob_service_client = blob_service_client
        self._clock = clock or (lambda: datetime.now(UTC))
        self._id_factory = id_factory or (lambda: uuid.uuid4().hex)

    @classmethod
    def from_config(cls, config: Any) -> AnnotationStore:
        return cls(
            account_name=getattr(config, "storage_account_name", None),
            container=getattr(config, "annotations_container", None),
            client_id=getattr(config, "azure_client_id", None),
        )

    def __repr__(self) -> str:
        return (
            f"AnnotationStore(account_name={self.account_name!r}, "
            f"container={self.container!r}, remote_enabled={self.remote_enabled!r})"
        )

    @property
    def remote_enabled(self) -> bool:
        return bool(self.account_name and self.container)

    # --- construccion del registro ---------------------------------------------------

    def build_record(
        self,
        original_invoice: Mapping[str, Any],
        *,
        invoice_number: Any = None,
        issue_date: Any = None,
        total: Any = None,
        note: Any = None,
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        """Devuelve `(registro, validacion)` sin efectos secundarios.

        Un campo vacio elimina el valor de la factura (el revisor indica que no existe).
        """
        if not isinstance(original_invoice, Mapping) or not original_invoice:
            raise AnnotationError("no hay factura para corregir: procesa un documento primero")
        _assert_no_binary(original_invoice)

        allowed = _schema_root_keys()
        corrected = {k: copy.deepcopy(v) for k, v in original_invoice.items() if k in allowed}
        if not str(corrected.get("document_id") or "").strip():
            raise AnnotationError("la factura original no tiene document_id")

        new_values = {
            "invoice_number": _clean_text(
                invoice_number, name="invoice_number", max_chars=MAX_INVOICE_NUMBER_CHARS
            ),
            "issue_date": _clean_text(issue_date, name="issue_date", max_chars=10),
            "total": _coerce_total(total),
        }
        changed: list[str] = []
        for name in EDITABLE_FIELDS:
            value = new_values[name]
            if corrected.get(name) != value:
                changed.append(name)
            if value is None:
                corrected.pop(name, None)
            else:
                corrected[name] = value

        validation = validate_invoice(corrected).to_dict()
        extraction = corrected.get("extraction")
        if isinstance(extraction, dict):
            extraction["needs_review"] = bool(validation["needs_review"])

        record: dict[str, Any] = {
            "record_type": RECORD_TYPE,
            "schema_version": RECORD_SCHEMA_VERSION,
            "annotation_id": self._id_factory(),
            "created_at": self._clock().astimezone(UTC).isoformat(timespec="seconds"),
            "source": "web",
            "document_id": corrected["document_id"],
            "corrected_fields": changed,
            "original_fields": {
                name: original_invoice[name] for name in EDITABLE_FIELDS if name in original_invoice
            },
            "invoice": corrected,
            "validation": validation,
        }
        note_text = _clean_text(note, name="nota", max_chars=MAX_NOTE_CHARS)
        if note_text:
            record["note"] = note_text
        _assert_no_binary(record, "record")
        return record, validation

    def blob_name_for(self, record: Mapping[str, Any]) -> str:
        created = datetime.fromisoformat(str(record["created_at"]))
        short = str(record["annotation_id"]).replace("-", "")[:8]
        doc = _safe_document_id(record.get("document_id"))
        return f"{BLOB_PREFIX}/{created:%Y-%m-%d}/{doc}-{short}.json"

    # --- guardado --------------------------------------------------------------------

    def _get_blob_service_client(self) -> Any:
        if self._blob_service_client is not None:
            return self._blob_service_client
        from azure.identity import DefaultAzureCredential, ManagedIdentityCredential
        from azure.storage.blob import BlobServiceClient

        credential = (
            ManagedIdentityCredential(client_id=self._client_id)
            if self._client_id
            else DefaultAzureCredential()
        )
        self._blob_service_client = BlobServiceClient(
            account_url=f"https://{self.account_name}.blob.core.windows.net",
            credential=credential,
        )
        return self._blob_service_client

    def _upload(self, blob_name: str, payload: bytes) -> None:
        container_client = self._get_blob_service_client().get_container_client(self.container)
        kwargs: dict[str, Any] = {"overwrite": False}
        try:
            from azure.storage.blob import ContentSettings

            kwargs["content_settings"] = ContentSettings(
                content_type="application/json; charset=utf-8"
            )
        except ImportError:  # cliente falso en pruebas sin el SDK
            pass
        container_client.upload_blob(name=blob_name, data=payload, **kwargs)

    def save(
        self,
        original_invoice: Mapping[str, Any],
        *,
        invoice_number: Any = None,
        issue_date: Any = None,
        total: Any = None,
        note: Any = None,
    ) -> AnnotationResult:
        """Construye el registro y lo sube a Blob si esta configurado.

        Lanza `AnnotationError` si la entrada es invalida o la factura corregida no cumple el
        esquema; un fallo de Azure Storage NO lanza: devuelve el registro para descarga local.
        """
        record, validation = self.build_record(
            original_invoice,
            invoice_number=invoice_number,
            issue_date=issue_date,
            total=total,
            note=note,
        )
        if validation["schema_errors"]:
            raise AnnotationError(
                "la factura corregida no cumple invoice.json: "
                + "; ".join(validation["schema_errors"][:3])
            )

        blob_name = self.blob_name_for(record)
        if not self.remote_enabled:
            return AnnotationResult(
                record=record,
                saved_remotely=False,
                blob_name=None,
                message=(
                    "Modo solo-local: Azure Storage no está configurado. "
                    "Descarga el JSON validado para conservarlo."
                ),
                validation=validation,
            )

        payload = json.dumps(record, ensure_ascii=False, sort_keys=True).encode("utf-8")
        try:
            self._upload(blob_name, payload)
        except Exception as exc:  # red, permisos, blob existente: nunca rompe la UI
            logger.warning("no se pudo subir la anotacion %s: %s", blob_name, type(exc).__name__)
            return AnnotationResult(
                record=record,
                saved_remotely=False,
                blob_name=None,
                message=(
                    f"No se pudo guardar en Azure Storage ({type(exc).__name__}). "
                    "Descarga el JSON validado para no perder la corrección."
                ),
                validation=validation,
            )
        logger.info("anotacion guardada en %s/%s", self.container, blob_name)
        return AnnotationResult(
            record=record,
            saved_remotely=True,
            blob_name=blob_name,
            message=f"Guardado en Azure Storage: `{self.container}/{blob_name}`",
            validation=validation,
        )


__all__ = [
    "BLOB_PREFIX",
    "EDITABLE_FIELDS",
    "AnnotationError",
    "AnnotationResult",
    "AnnotationStore",
]
