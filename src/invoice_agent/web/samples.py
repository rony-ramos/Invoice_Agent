"""Plantillas de prueba del dataset privado `prxhh/invoice-agent-diffusion-v1` (split `test`).

Catalogo curado de facturas sinteticas del `shard-09` del split `test` (nunca vistas en el
entrenamiento) para la demo de la aplicacion web:

- 8 facturas limpias de orientacion (`rotation == 0`), sin el escritor 85, que cubren los 4
  paises (PE, CO, ES, MX), las 4 degradaciones (clean, scan, photo, fax) y 5 escritores.
- 4 lineas manuscritas recortadas al vuelo con el `bbox` de `expected.json` (Pestana 2).

Nada de esto vive en Git ni en la imagen Docker: cada archivo se descarga perezosamente en
runtime con `huggingface_hub.hf_hub_download(..., repo_type="dataset", revision=<SHA>)` hacia la
cache de HF (`HF_HOME=/tmp/hf_cache` en el contenedor) usando `HF_TOKEN` del entorno. Sin red o
sin token se lanza `SampleError` con un mensaje claro; la factura ficticia local sigue
funcionando siempre.
"""

from __future__ import annotations

import json
import logging
import os
import threading
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any

logger = logging.getLogger(__name__)

SPLIT_DIR = "data/test/shard-09"
EXPECTED_FILE = f"{SPLIT_DIR}/expected.json"
DATASET_LABEL = "Diffusion v1 · test"
MAX_SAMPLE_PIXELS = 40_000_000
LINE_CROP_PADDING = 6

COUNTRY_CODES: dict[str, str] = {
    "Peru": "PE",
    "Perú": "PE",
    "Colombia": "CO",
    "España": "ES",
    "Espana": "ES",
    "Mexico": "MX",
    "México": "MX",
}
COUNTRY_NAMES: dict[str, str] = {"PE": "Perú", "CO": "Colombia", "ES": "España", "MX": "México"}
DEGRADATION_LABELS: dict[str, str] = {
    "clean": "Limpia",
    "scan": "Escaneada",
    "photo": "Foto",
    "fax": "Fax",
}

NO_HF_ACCESS_MESSAGE = (
    "Las plantillas del dataset no están disponibles: falta `HF_TOKEN` en el entorno del "
    "servidor. Usa «Factura ficticia (offline)», que funciona sin conexión."
)
DOWNLOAD_ERROR_MESSAGE = (
    "No se pudo descargar la plantilla del dataset (sin red o sin acceso a Hugging Face). "
    "Inténtalo de nuevo o usa «Factura ficticia (offline)», que funciona sin conexión."
)
INVALID_DATA_MESSAGE = (
    "La plantilla descargada no es válida. Usa «Factura ficticia (offline)» o elige otra."
)


class SampleError(Exception):
    """Plantilla no disponible (sin red, sin token o datos invalidos); mensaje apto para UI."""


@dataclass(frozen=True)
class InvoiceSample:
    """Factura curada del split `test` (metadatos esperados en `expected.json`)."""

    invoice_id: str
    country: str
    degradation: str
    writer: int

    @property
    def label(self) -> str:
        country = COUNTRY_NAMES[self.country]
        return f"{country} · {DEGRADATION_LABELS[self.degradation]} ({self.invoice_id})"

    @property
    def fiscal_profile(self) -> str:
        """Perfil fiscal sugerido: `PE` para Peru; `GEN` para el resto (sin reglas propias)."""
        return "PE" if self.country == "PE" else "GEN"

    @property
    def path(self) -> str:
        return f"{SPLIT_DIR}/invoices/{self.invoice_id}.jpg"


@dataclass(frozen=True)
class LineSample:
    """Linea manuscrita recortada de una factura curada con el `bbox` de un campo."""

    key: str
    invoice_id: str
    field_key: str
    description: str

    @property
    def label(self) -> str:
        return f"{self.description} ({self.invoice_id})"


INVOICE_SAMPLES: tuple[InvoiceSample, ...] = (
    InvoiceSample("S09_INV_00010", "PE", "clean", 105),
    InvoiceSample("S09_INV_00038", "PE", "photo", 118),
    InvoiceSample("S09_INV_00007", "CO", "scan", 91),
    InvoiceSample("S09_INV_00077", "CO", "fax", 152),
    InvoiceSample("S09_INV_00049", "ES", "clean", 145),
    InvoiceSample("S09_INV_00063", "ES", "scan", 105),
    InvoiceSample("S09_INV_00027", "MX", "photo", 152),
    InvoiceSample("S09_INV_00023", "MX", "fax", 145),
)
LINE_SAMPLES: tuple[LineSample, ...] = (
    LineSample("pe-number", "S09_INV_00010", "invoice_number", "Perú · N.º de factura"),
    LineSample("es-date", "S09_INV_00063", "invoice_date", "España · Fecha con mes en letras"),
    LineSample("es-client", "S09_INV_00049", "client_name", "España · Nombre del cliente"),
    LineSample("pe-total", "S09_INV_00010", "total", "Perú · Importe total"),
)
_INVOICES_BY_ID = {s.invoice_id: s for s in INVOICE_SAMPLES}
_LINES_BY_KEY = {s.key: s for s in LINE_SAMPLES}
_CURATED_IDS = frozenset(_INVOICES_BY_ID) | {s.invoice_id for s in LINE_SAMPLES}


def invoice_sample_choices() -> list[tuple[str, str]]:
    """Opciones `(etiqueta, invoice_id)` para el desplegable de la Pestana 1."""
    return [(s.label, s.invoice_id) for s in INVOICE_SAMPLES]


def line_sample_choices() -> list[tuple[str, str]]:
    """Opciones `(etiqueta, clave)` para el desplegable de la Pestana 2."""
    return [(s.label, s.key) for s in LINE_SAMPLES]


def get_invoice_sample(invoice_id: Any) -> InvoiceSample:
    sample = _INVOICES_BY_ID.get(str(invoice_id or "").strip())
    if sample is None:
        raise SampleError("Elige una plantilla de la lista.")
    return sample


def get_line_sample(key: Any) -> LineSample:
    sample = _LINES_BY_KEY.get(str(key or "").strip())
    if sample is None:
        raise SampleError("Elige un ejemplo de línea manuscrita de la lista.")
    return sample


def _default_downloader(**kwargs: Any) -> str:
    from huggingface_hub import hf_hub_download

    return hf_hub_download(**kwargs)


def _as_float(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return float(value)


class SampleRepository:
    """Descarga perezosa (y cacheada en disco por HF) de las plantillas curadas.

    El constructor no toca la red. `expected.json` se descarga una vez y solo se conservan en
    memoria los registros curados.
    """

    def __init__(
        self,
        repo_id: str,
        revision: str,
        *,
        downloader: Callable[..., str] | None = None,
        cache_dir: str | None = None,
    ) -> None:
        self.repo_id = repo_id
        self.revision = revision
        self._downloader = downloader or _default_downloader
        # None => cache de HF (`HF_HOME`, /tmp/hf_cache en la imagen web).
        self._cache_dir = cache_dir
        self._lock = threading.Lock()
        self._expected: dict[str, dict[str, Any]] | None = None

    @classmethod
    def from_config(cls, config: Any) -> SampleRepository:
        return cls(config.diffusion_dataset_repo, config.diffusion_dataset_revision)

    @property
    def dataset_label(self) -> str:
        return f"{self.repo_id}@{self.revision[:12]}"

    def _download(self, filename: str) -> str:
        token = (os.environ.get("HF_TOKEN") or "").strip()
        if not token:
            raise SampleError(NO_HF_ACCESS_MESSAGE)
        try:
            return self._downloader(
                repo_id=self.repo_id,
                filename=filename,
                repo_type="dataset",
                revision=self.revision,
                token=token,
                cache_dir=self._cache_dir,
            )
        except Exception as exc:  # red, permisos, 404...: nunca se registra el token
            logger.warning("descarga de plantilla fallida (%s)", type(exc).__name__)
            raise SampleError(DOWNLOAD_ERROR_MESSAGE) from exc

    def expected_records(self) -> dict[str, dict[str, Any]]:
        """Registros de `expected.json` de las facturas curadas, por `invoice_id`."""
        if self._expected is not None:
            return self._expected
        with self._lock:
            if self._expected is None:
                path = self._download(EXPECTED_FILE)
                try:
                    with open(path, encoding="utf-8") as handle:
                        data = json.load(handle)
                    records = {
                        str(item["invoice_id"]): dict(item)
                        for item in data
                        if isinstance(item, Mapping) and item.get("invoice_id") in _CURATED_IDS
                    }
                except (OSError, ValueError, TypeError, KeyError) as exc:
                    logger.warning("expected.json ilegible (%s)", type(exc).__name__)
                    raise SampleError(INVALID_DATA_MESSAGE) from exc
                self._expected = records
        return self._expected

    def _record(self, invoice_id: str) -> dict[str, Any]:
        record = self.expected_records().get(invoice_id)
        if record is None:
            raise SampleError(INVALID_DATA_MESSAGE)
        return record

    def _image(self, invoice_id: str) -> Any:
        from invoice_agent.agent.engines import load_document_image

        path = self._download(f"{SPLIT_DIR}/invoices/{invoice_id}.jpg")
        try:
            return load_document_image(path, max_pixels=MAX_SAMPLE_PIXELS)
        except Exception as exc:
            logger.warning("imagen de plantilla ilegible (%s)", type(exc).__name__)
            raise SampleError(INVALID_DATA_MESSAGE) from exc

    def load_invoice(self, invoice_id: Any) -> tuple[Any, dict[str, Any]]:
        """`(PIL.Image, metadatos_esperados)` de una factura curada."""
        sample = get_invoice_sample(invoice_id)
        record = self._record(sample.invoice_id)
        image = self._image(sample.invoice_id)
        country = COUNTRY_CODES.get(str(record.get("country") or ""), sample.country)
        layout = record.get("layout")
        metadata = {
            "invoice_id": sample.invoice_id,
            "label": sample.label,
            "country": country,
            "country_name": COUNTRY_NAMES.get(country, country),
            "currency": str(record.get("currency") or ""),
            "template": f"layout-{layout}" if layout is not None else "",
            "degradation": str(record.get("degrade") or sample.degradation),
            "writer": record.get("writer", sample.writer),
            "fiscal_profile": sample.fiscal_profile,
            "invoice_number": str(record.get("invoice_number") or ""),
            "issue_date": str(record.get("invoice_date") or ""),
            "total": _as_float(record.get("total")),
            "subtotal": _as_float(record.get("subtotal")),
            "tax": _as_float(record.get("tax")),
            "dataset": self.dataset_label,
        }
        return image, metadata

    def load_line(self, key: Any) -> tuple[Any, str]:
        """`(recorte PIL, texto_de_referencia)` de una linea manuscrita curada."""
        sample = get_line_sample(key)
        record = self._record(sample.invoice_id)
        field = next(
            (
                f
                for f in record.get("fields") or []
                if isinstance(f, Mapping) and f.get("key") == sample.field_key
            ),
            None,
        )
        if field is None:
            raise SampleError(INVALID_DATA_MESSAGE)
        try:
            x1, y1, x2, y2 = (float(c) for c in field["bbox"])
            reference = str(field["text"])
        except (KeyError, TypeError, ValueError) as exc:
            raise SampleError(INVALID_DATA_MESSAGE) from exc
        image = self._image(sample.invoice_id)
        pad = LINE_CROP_PADDING
        box = (
            max(0, int(min(x1, x2)) - pad),
            max(0, int(min(y1, y2)) - pad),
            min(image.width, int(max(x1, x2)) + pad),
            min(image.height, int(max(y1, y2)) + pad),
        )
        if box[2] - box[0] < 4 or box[3] - box[1] < 4:
            raise SampleError(INVALID_DATA_MESSAGE)
        return image.crop(box), reference


__all__ = [
    "DATASET_LABEL",
    "EXPECTED_FILE",
    "INVOICE_SAMPLES",
    "LINE_SAMPLES",
    "InvoiceSample",
    "LineSample",
    "SampleError",
    "SampleRepository",
    "get_invoice_sample",
    "get_line_sample",
    "invoice_sample_choices",
    "line_sample_choices",
]
