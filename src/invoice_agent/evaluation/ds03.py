"""Evaluacion reproducible de extraccion de facturas sobre DS-03.

Uso (ver `evaluation/README.md`)::

    python -m invoice_agent.evaluation.ds03 --split dev --variants regex,vlm_agent_xcheck \
        --runs 3 --source hub --out evaluation/outputs/ds03/mi-corrida

- **Particion fija** (`evaluation/splits/ds03_v1.json`): `dev` reproduce exactamente los 20
  documentos del notebook 03 (semilla 42) y se usa para iterar; `test` son las otras 137
  facturas de una pagina y solo se mira para reportar. Cada documento se verifica por SHA-256.
- **Fuentes**: `hub` (Hugging Face en la revision fijada), `local:DIR` (espejo con la misma
  estructura del repositorio) o `blob` (copia `raw/DS-03/<rev>/original/` con identidad
  administrada; solo funciona dentro de Azure por el firewall de la cuenta).
- **Variantes** sobre los mismos motores OCR/TrOCR (con cache compartida entre variantes):
  `regex`, `hybrid`, `hybrid_xcheck`, `vlm_agent`, `vlm_agent_xcheck` y `vlm_direct`.
- **Salidas** (`--out`): `records.jsonl` (una fila por documento, variante y repeticion),
  `summary.json` y `summary.md` con IC bootstrap por documento, metricas de revision humana,
  latencia, tokens y comparaciones pareadas (bootstrap + McNemar exacto).

Nunca se escriben secretos, imagenes ni texto OCR completo en las salidas. DS-03 es solo de
evaluacion: no lo uses para entrenar ni para ajustar prompts sobre `test`.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import pathlib
import random
import statistics
import sys
import time
from collections import defaultdict
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any, Protocol

from invoice_agent.evaluation.ds03_scoring import (
    KEY_FIELDS,
    SECONDARY_FIELDS,
    key_fields_correct,
    prediction_fields,
    score_m3,
    score_official,
)
from invoice_agent.evaluation.review import review_metrics

DS03_DATASET_ID = "DS-03"
DS03_REPO = "drew-ipp/invoice-extraction-benchmark"
DS03_REVISION = "446bab08662790cb39457792243bff5704373b95"
CORPUS_PREFIX = "corpus/v1/"
METADATA_PATH = CORPUS_PREFIX + "metadata.jsonl"
SPLIT_VERSION = "ds03_v1"
DEV_SEED = 42
DEV_N_DOCS = 20
DEV_MAX_HANDWRITTEN = 8
DEFAULT_SPLIT_FILE = (
    pathlib.Path(__file__).resolve().parents[3] / "evaluation" / "splits" / "ds03_v1.json"
)
# Huella de `split_digest` de ds03_v1 (JSON canonico, no el SHA-256 del archivo).
SPLIT_SHA256 = "83f24c4502a5b91924dd5dba30d90159cccedf58e46383ef4c94c3c14a0df187"
DEFAULT_N_BOOTSTRAP = 2000
HTR_NUM_BEAMS = 4
HTR_MAX_NEW_TOKENS = 128


@dataclass(frozen=True)
class VariantSpec:
    """Configuracion de una variante del extractor."""

    uses_llm: bool
    vision: bool = False
    cross_check: bool = False
    direct: bool = False
    description: str = ""
    # Reintentos por recorte del agente; 0 en las variantes previas para reproducirlas.
    crop_retries: int = 0


VARIANTS: dict[str, VariantSpec] = {
    "regex": VariantSpec(False, description="OCR/TrOCR + reglas deterministas, sin LLM"),
    "hybrid": VariantSpec(True, description="agente LLM con herramientas, solo texto (M3)"),
    "hybrid_xcheck": VariantSpec(True, cross_check=True, description="hybrid + verificacion"),
    "vlm_agent": VariantSpec(True, vision=True, description="agente LLM + imagen de la pagina"),
    "vlm_agent_xcheck": VariantSpec(
        True, vision=True, cross_check=True, description="vlm_agent + verificacion cruzada"
    ),
    "vlm_agent_xcheck_crop": VariantSpec(
        True,
        vision=True,
        cross_check=True,
        crop_retries=1,
        description="vlm_agent_xcheck + 1 reintento visual por recorte",
    ),
    "vlm_direct": VariantSpec(
        True, vision=True, direct=True, description="una llamada VLM con la imagen, sin OCR"
    ),
}


class EvaluationError(RuntimeError):
    """Error de configuracion o de integridad de datos de la evaluacion."""


# --- Particion --------------------------------------------------------------------------------


def eligible_invoices(metadata: Iterable[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Facturas de una pagina, ordenadas por `doc_id` (mismo filtro que el notebook 03)."""
    return sorted(
        (
            dict(m)
            for m in metadata
            if m.get("kind") == "invoice" and m.get("pages") == 1 and m.get("doc_id")
        ),
        key=lambda m: m["doc_id"],
    )


def select_dev(candidates: Sequence[Mapping[str, Any]], *, seed: int = DEV_SEED) -> list[str]:
    """Reproduce la seleccion de 20 documentos del notebook 03 (no cambiar: rompe la serie)."""
    rng = random.Random(seed)  # noqa: S311 (muestreo reproducible, no criptografico)
    hand = [m for m in candidates if m["category"] == "handwritten"]
    imgs = [m for m in candidates if m["category"] in ("photo", "scan")]
    pdfs = [m for m in candidates if m["render"] == "pdf"]
    picked = rng.sample(hand, min(DEV_MAX_HANDWRITTEN, len(hand)))
    rest = DEV_N_DOCS - len(picked)
    picked += rng.sample(imgs, min(rest // 2, len(imgs)))
    picked += rng.sample(pdfs, min(DEV_N_DOCS - len(picked), len(pdfs)))
    return sorted(m["doc_id"] for m in picked)


def _split_row(meta: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "doc_id": meta["doc_id"],
        "category": meta["category"],
        "render": meta["render"],
        "file_name": meta["file_name"],
        "sha256": meta["sha256"],
    }


def build_split(metadata: Iterable[Mapping[str, Any]]) -> dict[str, Any]:
    """Particion `dev`/`test` determinista a partir de `metadata.jsonl`."""
    candidates = eligible_invoices(metadata)
    dev_ids = set(select_dev(candidates))
    dev = [_split_row(m) for m in candidates if m["doc_id"] in dev_ids]
    test = [_split_row(m) for m in candidates if m["doc_id"] not in dev_ids]
    return {
        "version": SPLIT_VERSION,
        "dataset": {"id": DS03_DATASET_ID, "repo": DS03_REPO, "revision": DS03_REVISION},
        "selection": {
            "filter": "kind == 'invoice' and pages == 1",
            "dev": (
                f"notebook 03: random.Random({DEV_SEED}); {DEV_MAX_HANDWRITTEN} handwritten, "
                f"then half photo/scan, rest pdf; {DEV_N_DOCS} docs"
            ),
            "test": "remaining one-page invoices",
        },
        "notes": (
            "dev was used to tune prompts and policy; report test separately. "
            "All handwritten one-page invoices are in dev, so test has none."
        ),
        "counts": {"dev": len(dev), "test": len(test)},
        "dev": dev,
        "test": test,
    }


def split_digest(split_doc: Mapping[str, Any]) -> str:
    """SHA-256 del contenido canonico de la particion (independiente del formato del archivo)."""
    canonical = json.dumps(split_doc, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def load_split(path: pathlib.Path) -> dict[str, Any]:
    doc = json.loads(path.read_text(encoding="utf-8"))
    if doc.get("version") != SPLIT_VERSION or not isinstance(doc.get("dev"), list):
        raise EvaluationError(f"particion no reconocida: {path}")
    if (doc.get("dataset") or {}).get("revision") != DS03_REVISION:
        raise EvaluationError("la particion apunta a otra revision de DS-03")
    return doc


def check_split_against_metadata(
    split_doc: Mapping[str, Any], metadata: Iterable[Mapping[str, Any]]
) -> None:
    """Falla si la particion no coincide con lo que se reconstruye desde la metadata."""
    rebuilt = build_split(metadata)
    for name in ("dev", "test"):
        if split_doc[name] != rebuilt[name]:
            raise EvaluationError(f"la particion `{name}` no coincide con metadata.jsonl")


def select_entries(
    split_doc: Mapping[str, Any],
    split_name: str,
    metadata: Iterable[Mapping[str, Any]],
    *,
    limit: int | None = None,
) -> list[dict[str, Any]]:
    """Filas de la particion pedida con su `expected`, en orden de `doc_id`."""
    by_id = {m["doc_id"]: m for m in metadata}
    names = ("dev", "test") if split_name == "all" else (split_name,)
    entries: list[dict[str, Any]] = []
    for name in names:
        for row in split_doc[name]:
            meta = by_id.get(row["doc_id"])
            if meta is None or meta.get("sha256") != row["sha256"]:
                raise EvaluationError(f"metadata no coincide para {row['doc_id']}")
            entries.append({**row, "split": name, "expected": meta.get("expected") or {}})
    entries.sort(key=lambda e: e["doc_id"])
    return entries[:limit] if limit else entries


# --- Fuentes de datos ---------------------------------------------------------------------


class DocumentSource(Protocol):
    label: str

    def read(self, repo_path: str) -> bytes: ...


def _parse_jsonl(raw: bytes) -> list[dict[str, Any]]:
    return [json.loads(line) for line in raw.decode("utf-8").splitlines() if line.strip()]


def read_metadata(source: DocumentSource) -> list[dict[str, Any]]:
    return _parse_jsonl(source.read(METADATA_PATH))


def read_document(source: DocumentSource, entry: Mapping[str, Any]) -> bytes:
    """Bytes del documento verificados por SHA-256."""
    raw = source.read(CORPUS_PREFIX + entry["file_name"])
    if hashlib.sha256(raw).hexdigest() != entry["sha256"]:
        raise EvaluationError(f"SHA-256 no coincide para {entry['doc_id']}")
    return raw


def _safe_repo_path(repo_path: str) -> pathlib.PurePosixPath:
    path = pathlib.PurePosixPath(repo_path)
    if path.is_absolute() or ".." in path.parts or not path.parts:
        raise EvaluationError(f"ruta no permitida: {repo_path!r}")
    return path


class LocalSource:
    """Espejo local con la estructura del repositorio (`<dir>/corpus/v1/...`)."""

    def __init__(self, root: pathlib.Path) -> None:
        self.root = pathlib.Path(root)
        self.label = "local"

    def read(self, repo_path: str) -> bytes:
        return (self.root / _safe_repo_path(repo_path)).read_bytes()


class HubSource:
    """Descarga desde Hugging Face en la revision fijada (cache local de `huggingface_hub`)."""

    def __init__(self, *, revision: str = DS03_REVISION, cache_dir: str | None = None) -> None:
        self.revision = revision
        self.cache_dir = cache_dir
        self.label = "hub"

    def read(self, repo_path: str) -> bytes:
        from huggingface_hub import hf_hub_download

        local = hf_hub_download(
            DS03_REPO,
            str(_safe_repo_path(repo_path)),
            repo_type="dataset",
            revision=self.revision,
            cache_dir=self.cache_dir,
        )
        return pathlib.Path(local).read_bytes()


class BlobSource:
    """Copia ingerida en `raw/DS-03/<rev>/original/` (identidad administrada, solo en Azure)."""

    def __init__(
        self,
        *,
        account_name: str,
        container: str = "raw",
        revision: str = DS03_REVISION,
        client_id: str | None = None,
        service_client: Any = None,
    ) -> None:
        self.account_name = account_name
        self.container = container
        self.revision = revision
        self.client_id = client_id
        self._service = service_client
        self.label = "blob"

    @classmethod
    def from_env(cls, env: Mapping[str, str] | None = None) -> BlobSource:
        source = os.environ if env is None else env
        account = source.get("AZURE_STORAGE_ACCOUNT_NAME", "").strip()
        if not account:
            raise EvaluationError("--source blob requiere AZURE_STORAGE_ACCOUNT_NAME")
        return cls(
            account_name=account,
            container=source.get("AZURE_STORAGE_CONTAINER_RAW", "").strip() or "raw",
            client_id=source.get("AZURE_CLIENT_ID", "").strip() or None,
        )

    def blob_name(self, repo_path: str) -> str:
        from invoice_agent.ingestion.security import build_blob_key

        return build_blob_key(
            [DS03_DATASET_ID, self.revision, "original"], str(_safe_repo_path(repo_path))
        )

    def _client(self) -> Any:
        if self._service is None:
            from azure.identity import DefaultAzureCredential, ManagedIdentityCredential
            from azure.storage.blob import BlobServiceClient

            credential = (
                ManagedIdentityCredential(client_id=self.client_id)
                if self.client_id
                else DefaultAzureCredential(exclude_interactive_browser_credential=True)
            )
            self._service = BlobServiceClient(
                f"https://{self.account_name}.blob.core.windows.net", credential=credential
            )
        return self._service

    def read(self, repo_path: str) -> bytes:
        blob = self._client().get_blob_client(
            container=self.container, blob=self.blob_name(repo_path)
        )
        return blob.download_blob().readall()


def make_source(spec: str, *, cache_dir: str | None = None) -> DocumentSource:
    if spec == "hub":
        return HubSource(cache_dir=cache_dir)
    if spec == "blob":
        return BlobSource.from_env()
    if spec.startswith("local:"):
        return LocalSource(pathlib.Path(spec.removeprefix("local:")))
    raise EvaluationError("--source debe ser hub, blob o local:DIR")


# --- Motores con cache y contador de uso del LLM -----------------------------------------------


def _image_key(image: Any) -> str:
    digest = hashlib.sha256(image.tobytes())
    digest.update(f"{image.mode}:{image.width}x{image.height}".encode())
    return digest.hexdigest()


class CachedEngine:
    """Memoiza un motor OCR/HTR por contenido de imagen para compartirlo entre variantes."""

    def __init__(self, inner: Any) -> None:
        self.inner = inner
        self._regions: dict[str, list[Any]] = {}
        self._lines: dict[str, Any] = {}
        self.hits = 0
        self.misses = 0

    def _get(self, cache: dict[str, Any], image: Any, compute: Callable[[], Any]) -> Any:
        key = _image_key(image)
        if key in cache:
            self.hits += 1
        else:
            self.misses += 1
            cache[key] = compute()
        return cache[key]

    def detect_and_recognize(self, image: Any) -> list[Any]:
        regions = self._get(
            self._regions, image, lambda: list(self.inner.detect_and_recognize(image))
        )
        return list(regions)

    def recognize(self, image: Any) -> Any:
        return self._get(self._lines, image, lambda: self.inner.recognize(image))


class UsageMeter:
    """Proxy de `LLMClient` que cuenta llamadas y tokens del documento en curso."""

    def __init__(self, inner: Any) -> None:
        self.inner = inner
        self.reset()

    def reset(self) -> None:
        self.calls = 0
        self.prompt_tokens = 0
        self.completion_tokens = 0
        self.usage_reported = False

    def chat(self, messages: Sequence[Mapping[str, Any]], tools: Any = None) -> Any:
        self.calls += 1
        response = self.inner.chat(messages, tools=tools)
        usage = getattr(response, "usage", None) or {}
        if usage:
            self.usage_reported = True
            self.prompt_tokens += int(usage.get("prompt_tokens", 0))
            self.completion_tokens += int(usage.get("completion_tokens", 0))
        return response

    def snapshot(self) -> dict[str, Any]:
        return {
            "llm_calls": self.calls,
            "prompt_tokens": self.prompt_tokens if self.usage_reported else None,
            "completion_tokens": self.completion_tokens if self.usage_reported else None,
        }


_DIRECT_PROMPT = (
    "Extrae los datos de la factura de la imagen. Responde SOLO con un objeto JSON con las "
    "claves que puedas leer: invoice_number (string, exactamente como aparece), issue_date "
    "(YYYY-MM-DD), currency (ISO 4217), subtotal, tax_total, total (numeros sin simbolos ni "
    'separadores de miles), document_type ("invoice"). Omite lo que no veas; nunca uses null.'
)
_DIRECT_KEYS = (
    "invoice_number",
    "issue_date",
    "currency",
    "subtotal",
    "tax_total",
    "total",
    "document_type",
)


class VLMDirectExtractor:
    """Linea base VLM: una sola llamada con la imagen, sin OCR ni herramientas."""

    def __init__(self, llm_client: Any, *, max_side: int = 1600) -> None:
        from invoice_agent.agent.agent import InvoiceAgent

        self.llm_client = llm_client
        # Reutiliza el mismo codificador JPEG que la ruta VLM del agente.
        self._encoder = InvoiceAgent(None, None, vision=True, vision_max_side=max_side)

    def run(self, image: Any, *, document_id: str) -> tuple[dict[str, Any], list[dict[str, Any]]]:
        from invoice_agent.agent.agent import _extract_json_dict, _strip_nulls
        from invoice_agent.agent.engines import load_document_image
        from invoice_agent.agent.validate import apply_validation

        data_uri, meta = self._encoder._encode_page(load_document_image(image))
        messages = [
            {"role": "system", "content": _DIRECT_PROMPT},
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": f"document_id: {document_id}"},
                    {"type": "image_url", "image_url": {"url": data_uri, "detail": "high"}},
                ],
            },
        ]
        trace: list[dict[str, Any]] = [{"step": 1, "action": "vision_input", **meta}]
        response = self.llm_client.chat(messages)
        parsed = _extract_json_dict(response.content) or {}
        invoice = {k: v for k, v in (_strip_nulls(parsed) or {}).items() if k in _DIRECT_KEYS}
        invoice["document_id"] = document_id
        invoice["extraction"] = {"engine": "vlm_direct"}
        final, _ = apply_validation(invoice)
        trace.append({"step": 2, "action": "llm_turn", "parsed": bool(parsed)})
        return final, trace


@dataclass
class Engines:
    ocr: Any
    e01: Any
    e00: Any | None
    llm: UsageMeter | None
    policy_threshold: float


def build_default_engines(*, with_e00: bool, need_llm: bool) -> Engines:
    """Motores reales: RapidOCR/PaddleOCR, TrOCR E01 fijado y Foundry desde variables de entorno."""
    from invoice_agent.agent.engines import PaddleEngine, TrOCREngine
    from invoice_agent.web.config import WebAppConfig

    # Misma configuracion que la app desplegada (HF_HUB_REPO, E01_REVISION, E00_*, umbral).
    cfg = WebAppConfig.from_env()

    def trocr(model_id: str, revision: str | None) -> Any:
        return TrOCREngine(
            model_id,
            revision=revision,
            num_beams=HTR_NUM_BEAMS,
            max_new_tokens=HTR_MAX_NEW_TOKENS,
        )

    llm = None
    if need_llm:
        from invoice_agent.agent.llm import FoundryLLMClient

        llm = UsageMeter(FoundryLLMClient())
    return Engines(
        ocr=CachedEngine(PaddleEngine(backend="auto", lang="es")),
        e01=CachedEngine(trocr(cfg.hf_hub_repo, cfg.e01_revision)),
        e00=CachedEngine(trocr(cfg.e00_model_id, cfg.e00_revision)) if with_e00 else None,
        llm=llm,
        policy_threshold=cfg.policy_threshold,
    )


def build_extractor(name: str, engines: Engines) -> Any:
    spec = VARIANTS[name]
    if spec.uses_llm and engines.llm is None:
        raise EvaluationError(f"la variante {name} requiere un LLM (variables FOUNDRY_*)")
    if spec.direct:
        return VLMDirectExtractor(engines.llm)
    from invoice_agent.agent.agent import InvoiceAgent
    from invoice_agent.agent.policy import RoutingPolicy

    return InvoiceAgent(
        engines.ocr,
        engines.e01,
        htr_base_engine=engines.e00,
        llm_client=engines.llm if spec.uses_llm else None,
        policy=RoutingPolicy(confidence_threshold=engines.policy_threshold),
        vision=spec.vision,
        cross_check=spec.cross_check,
        max_crop_retries=spec.crop_retries,
    )


# --- Ejecucion por documento ---------------------------------------------------------------


def _trace_summary(trace: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    info: dict[str, Any] = {
        "used_llm": False,
        "llm_errors": 0,
        "fallback_reason": None,
        "htr_rereads": 0,
        "unsupported_fields": None,
    }
    for step in trace:
        action = step.get("action")
        if action == "llm_turn":
            info["used_llm"] = True
        elif action == "llm_error":
            info["llm_errors"] += 1
        elif action == "deterministic_fallback":
            info["fallback_reason"] = step.get("reason")
            info["htr_rereads"] += int(step.get("reread_count") or 0)
        elif action == "tool:read_handwritten":
            info["htr_rereads"] += len((step.get("result") or {}).get("results", []))
        elif action == "cross_check":
            # La ultima verificacion es la vigente (tras el reintento por recorte, si hubo).
            info["unsupported_fields"] = list(step.get("unsupported") or [])
        elif action == "crop_retry":
            info["crop_retries"] = int(info.get("crop_retries") or 0) + 1
    return info


def _jsonable(value: Any) -> Any:
    return value if isinstance(value, (str, int, float, bool)) or value is None else str(value)


def run_document(
    extractor: Any,
    meter: UsageMeter | None,
    entry: Mapping[str, Any],
    image: Any,
    *,
    variant: str,
    run: int,
) -> dict[str, Any]:
    """Ejecuta un extractor sobre un documento y devuelve la fila puntuada (sin imagen)."""
    from invoice_agent.agent.validate import validate_invoice

    if meter is not None:
        meter.reset()
    error = None
    start = time.perf_counter()
    try:
        invoice, trace = extractor.run(image, document_id=f"{DS03_DATASET_ID}:{entry['doc_id']}")
    except Exception as exc:  # el fallo de un documento se registra y la corrida sigue
        invoice, trace, error = {}, [], f"{type(exc).__name__}: {str(exc)[:300]}"
    seconds = time.perf_counter() - start
    expected = entry["expected"]
    official = score_official(expected, invoice)
    extraction = invoice.get("extraction") if isinstance(invoice, dict) else None
    usage = meter.snapshot() if meter is not None else {"llm_calls": 0}
    return {
        "doc_id": entry["doc_id"],
        "category": entry["category"],
        "split": entry["split"],
        "variant": variant,
        "run": run,
        "predicted": {k: _jsonable(v) for k, v in prediction_fields(invoice).items()},
        "official": official,
        "m3": score_m3(expected, invoice),
        "correct_key_fields": key_fields_correct(official),
        "needs_review": bool((extraction or {}).get("needs_review", True)),
        "schema_valid": bool(invoice) and validate_invoice(invoice).valid,
        "seconds": round(seconds, 3),
        **usage,
        **_trace_summary(trace),
        "error": error,
    }


# --- Estadistica ------------------------------------------------------------------------------


def _percentile(values: Sequence[float], q: float) -> float:
    ordered = sorted(values)
    if not ordered:
        return math.nan
    pos = (len(ordered) - 1) * q
    lo, hi = math.floor(pos), math.ceil(pos)
    return ordered[lo] + (ordered[hi] - ordered[lo]) * (pos - lo)


def bootstrap_mean(
    values: Sequence[float], *, n_bootstrap: int = DEFAULT_N_BOOTSTRAP, seed: int = DEV_SEED
) -> dict[str, Any]:
    """Media con IC 95 % bootstrap remuestreando documentos (`values` = 1 valor por doc)."""
    n = len(values)
    if n == 0:
        return {"n": 0, "mean": None, "ci95": None}
    mean = sum(values) / n
    if n_bootstrap <= 0 or n == 1:
        return {"n": n, "mean": mean, "ci95": None}
    rng = random.Random(seed)  # noqa: S311
    means = [sum(values[rng.randrange(n)] for _ in range(n)) / n for _ in range(n_bootstrap)]
    return {"n": n, "mean": mean, "ci95": [_percentile(means, 0.025), _percentile(means, 0.975)]}


def mcnemar_exact(b: int, c: int) -> float:
    """p-valor bilateral exacto de McNemar para `b` y `c` pares discordantes."""
    n = b + c
    if n == 0:
        return 1.0
    tail = sum(math.comb(n, k) for k in range(min(b, c) + 1)) / 2**n
    return min(1.0, 2 * tail)


def _per_doc(records: Iterable[Mapping[str, Any]], value: Callable[[Mapping], Any]) -> dict:
    """Media por documento (sobre repeticiones) de `value(record)`, ignorando None."""
    buckets: dict[str, list[float]] = defaultdict(list)
    for rec in records:
        got = value(rec)
        if got is not None:
            buckets[rec["doc_id"]].append(float(got))
    return {doc: sum(v) / len(v) for doc, v in buckets.items()}


def _official_field(name: str) -> Callable[[Mapping], Any]:
    return lambda rec: rec["official"][name]["correct"] if name in rec["official"] else None


def summarize_variant(
    records: Sequence[Mapping[str, Any]], *, n_bootstrap: int, seed: int
) -> dict[str, Any]:
    fields = {}
    for name in (*KEY_FIELDS, *SECONDARY_FIELDS):
        per_doc = _per_doc(records, _official_field(name))
        fields[name] = bootstrap_mean(list(per_doc.values()), n_bootstrap=n_bootstrap, seed=seed)
    key_all = _per_doc(records, lambda r: r["correct_key_fields"])
    m3 = {
        name: _mean([r["m3"][name] for r in records if r["m3"].get(name) is not None])
        for name in ("invoice_number", "invoice_date", "total")
    }
    by_category: dict[str, list[float]] = defaultdict(list)
    for rec in records:
        by_category[rec["category"]].append(float(rec["correct_key_fields"]))
    seconds = [float(r["seconds"]) for r in records]
    tokens = [
        r["prompt_tokens"] + r["completion_tokens"]
        for r in records
        if r.get("prompt_tokens") is not None
    ]
    runs = sorted({r["run"] for r in records})
    stability = None
    if len(runs) > 1:
        outcomes: dict[str, set[bool]] = defaultdict(set)
        for rec in records:
            outcomes[rec["doc_id"]].add(bool(rec["correct_key_fields"]))
        stability = _mean([len(v) == 1 for v in outcomes.values()])
    return {
        "n_docs": len({r["doc_id"] for r in records}),
        "n_records": len(records),
        "runs": len(runs),
        "fields_official": fields,
        "key_fields_all_correct": bootstrap_mean(
            list(key_all.values()), n_bootstrap=n_bootstrap, seed=seed
        ),
        "fields_m3": m3,
        "by_category_key_fields": {k: _mean(v) for k, v in sorted(by_category.items())},
        "review": review_metrics(
            {"needs_review": r["needs_review"], "correct": r["correct_key_fields"]} for r in records
        ),
        "schema_valid_rate": _mean([r["schema_valid"] for r in records]),
        "needs_review_rate": _mean([r["needs_review"] for r in records]),
        "errors": sum(1 for r in records if r.get("error")),
        "llm_fallbacks": sum(1 for r in records if r.get("fallback_reason")),
        "seconds": {
            "mean": _mean(seconds),
            "p50": _percentile(seconds, 0.5) if seconds else None,
            "p95": _percentile(seconds, 0.95) if seconds else None,
        },
        "llm_calls_per_doc": _mean([r.get("llm_calls", 0) for r in records]),
        "tokens_per_doc": _mean(tokens) if tokens else None,
        "run_stability": stability,
    }


def _mean(values: Sequence[Any]) -> float | None:
    return statistics.fmean(float(v) for v in values) if values else None


def compare_variants(
    records: Sequence[Mapping[str, Any]],
    baseline: str,
    other: str,
    *,
    n_bootstrap: int,
    seed: int,
) -> dict[str, Any]:
    """Diferencia pareada `other - baseline` en documentos con todos los campos clave bien."""
    a = _per_doc(
        (r for r in records if r["variant"] == baseline), lambda r: r["correct_key_fields"]
    )
    b = _per_doc((r for r in records if r["variant"] == other), lambda r: r["correct_key_fields"])
    docs = sorted(set(a) & set(b))
    diff = bootstrap_mean([b[d] - a[d] for d in docs], n_bootstrap=n_bootstrap, seed=seed)
    first = {
        (r["variant"], r["doc_id"]): bool(r["correct_key_fields"])
        for r in records
        if r["run"] == 0 and r["variant"] in (baseline, other)
    }
    only_a = sum(1 for d in docs if first.get((baseline, d)) and not first.get((other, d)))
    only_b = sum(1 for d in docs if first.get((other, d)) and not first.get((baseline, d)))
    return {
        "baseline": baseline,
        "variant": other,
        "n_docs": len(docs),
        "diff_key_fields": diff,
        "mcnemar_run0": {
            "baseline_only": only_a,
            "variant_only": only_b,
            "p_value": mcnemar_exact(only_a, only_b),
        },
    }


def summarize(
    records: Sequence[Mapping[str, Any]],
    *,
    variants: Sequence[str],
    n_bootstrap: int = DEFAULT_N_BOOTSTRAP,
    seed: int = DEV_SEED,
) -> dict[str, Any]:
    by_variant = {
        name: summarize_variant(
            [r for r in records if r["variant"] == name], n_bootstrap=n_bootstrap, seed=seed
        )
        for name in variants
    }
    comparisons = [
        compare_variants(records, variants[0], other, n_bootstrap=n_bootstrap, seed=seed)
        for other in variants[1:]
    ]
    return {"variants": by_variant, "comparisons": comparisons}


def _pct(value: Any) -> str:
    return "—" if value is None else f"{100 * value:.1f}"


def _pct_ci(stat: Mapping[str, Any]) -> str:
    if stat.get("mean") is None:
        return "—"
    ci = stat.get("ci95")
    return _pct(stat["mean"]) + (f" [{_pct(ci[0])}, {_pct(ci[1])}]" if ci else "")


def render_markdown(summary: Mapping[str, Any], config: Mapping[str, Any]) -> str:
    lines = [
        f"# DS-03 · split `{config['split']}` · {config['n_docs']} documentos · "
        f"{config['runs']} repeticion(es)",
        "",
        f"Revision `{DS03_REVISION[:8]}`, particion `{SPLIT_VERSION}` "
        f"(`{config['split_sha256'][:12]}`), fuente `{config['source']}`, "
        f"LLM `{config.get('llm_deployment') or '—'}`. Reglas oficiales: dinero exacto al "
        "centavo, numero no impreso solo es correcto si se deja vacio. IC 95 % bootstrap "
        "por documento.",
        "",
        "| variante | n° factura | fecha | total | 3 clave | auto-acepta | precision auto | "
        "errores silenciosos | s/doc | tokens/doc |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for name, stat in summary["variants"].items():
        f = stat["fields_official"]
        review = stat["review"]
        tokens = stat["tokens_per_doc"]
        lines.append(
            f"| `{name}` | {_pct_ci(f['invoice_number'])} | {_pct_ci(f['invoice_date'])} | "
            f"{_pct_ci(f['total'])} | {_pct_ci(stat['key_fields_all_correct'])} | "
            f"{_pct(review['auto_accept_rate'])} | {_pct(review['auto_accept_precision'])} | "
            f"{review['silent_errors']} | {stat['seconds']['mean']:.1f} | "
            f"{'—' if tokens is None else f'{tokens:.0f}'} |"
        )
    if summary["comparisons"]:
        lines += ["", "## Comparaciones pareadas (3 campos clave, puntos porcentuales)", ""]
        lines += [
            "| variante vs base | diferencia [IC 95 %] | McNemar p (rep. 0) |",
            "|---|---|---|",
        ]
        for comp in summary["comparisons"]:
            d = comp["diff_key_fields"]
            ci = d.get("ci95")
            diff = "—" if d["mean"] is None else f"{100 * d['mean']:+.1f}"
            if ci:
                diff += f" [{100 * ci[0]:+.1f}, {100 * ci[1]:+.1f}]"
            lines.append(
                f"| `{comp['variant']}` vs `{comp['baseline']}` | {diff} | "
                f"{comp['mcnemar_run0']['p_value']:.3f} |"
            )
    lines += [
        "",
        "Auto-acepta = documentos sin `needs_review`; precision auto = de esos, % con los 3 "
        "campos clave correctos; errores silenciosos = auto-aceptados con algun campo clave mal.",
    ]
    return "\n".join(lines) + "\n"


# --- Orquestacion ---------------------------------------------------------------------------


def evaluate(
    entries: Sequence[Mapping[str, Any]],
    source: DocumentSource,
    engines: Engines,
    *,
    variants: Sequence[str],
    runs: int = 1,
    on_record: Callable[[dict[str, Any]], None] | None = None,
    log: Callable[[str], None] = print,
) -> list[dict[str, Any]]:
    """Ejecuta todas las variantes por documento (la cache OCR/TrOCR se comparte entre ellas)."""
    from invoice_agent.agent.engines import load_document_image

    extractors = {name: build_extractor(name, engines) for name in variants}
    records: list[dict[str, Any]] = []
    for index, entry in enumerate(entries, 1):
        image = load_document_image(read_document(source, entry))
        for name, extractor in extractors.items():
            repeats = runs if VARIANTS[name].uses_llm else 1
            for run in range(repeats):
                meter = engines.llm if VARIANTS[name].uses_llm else None
                record = run_document(extractor, meter, entry, image, variant=name, run=run)
                records.append(record)
                if on_record is not None:
                    on_record(record)
                log(
                    f"[{index}/{len(entries)}] {entry['doc_id']} {name}#{run}: "
                    f"clave={'ok' if record['correct_key_fields'] else 'x'} "
                    f"review={record['needs_review']} t={record['seconds']:.1f}s"
                )
    return records


def _package_versions() -> dict[str, str | None]:
    from importlib.metadata import PackageNotFoundError, version

    out: dict[str, str | None] = {}
    for name in (
        "invoice-agent",
        "openai",
        "transformers",
        "torch",
        "rapidocr",
        "rapidocr-onnxruntime",
    ):
        try:
            out[name] = version(name)
        except PackageNotFoundError:
            out[name] = None
    return out


def _parse_variants(raw: str) -> list[str]:
    names = [v.strip() for v in raw.split(",") if v.strip()]
    unknown = [v for v in names if v not in VARIANTS]
    if not names or unknown:
        raise EvaluationError(f"variantes desconocidas {unknown}; validas: {sorted(VARIANTS)}")
    return list(dict.fromkeys(names))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m invoice_agent.evaluation.ds03",
        description="Evaluacion reproducible de extraccion de facturas sobre DS-03.",
    )
    parser.add_argument("--split", choices=("dev", "test", "all"), default="dev")
    parser.add_argument("--variants", default="regex,hybrid,vlm_agent,vlm_agent_xcheck")
    parser.add_argument("--runs", type=int, default=1, help="repeticiones de variantes con LLM")
    parser.add_argument("--source", default="hub", help="hub | blob | local:DIR")
    parser.add_argument("--split-file", type=pathlib.Path, default=DEFAULT_SPLIT_FILE)
    parser.add_argument("--out", type=pathlib.Path, default=None)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--n-bootstrap", type=int, default=DEFAULT_N_BOOTSTRAP)
    parser.add_argument("--with-e00", action="store_true", help="incluye TrOCR base (E00)")
    parser.add_argument("--cache-dir", default=None, help="cache de huggingface_hub")
    parser.add_argument("--write-split", type=pathlib.Path, default=None)
    parser.add_argument("--dry-run", action="store_true", help="solo verifica datos y plan")
    return parser


def main(
    argv: Sequence[str] | None = None,
    *,
    engines_factory: Callable[..., Engines] = build_default_engines,
    source_factory: Callable[..., DocumentSource] = make_source,
) -> int:
    args = build_parser().parse_args(argv)
    try:
        variants = _parse_variants(args.variants)
        if args.runs < 1 or (args.limit is not None and args.limit < 1):
            raise EvaluationError("--runs y --limit deben ser >= 1")
        source = source_factory(args.source, cache_dir=args.cache_dir)
        metadata = read_metadata(source)
        if args.write_split is not None:
            split_doc = build_split(metadata)
            args.write_split.parent.mkdir(parents=True, exist_ok=True)
            # Siempre LF (en Windows write_text escribiria CRLF).
            args.write_split.write_bytes(
                (json.dumps(split_doc, indent=1, ensure_ascii=False) + "\n").encode("utf-8")
            )
            print(f"particion escrita en {args.write_split} (sha256 {split_digest(split_doc)})")
            return 0
        if args.split_file.is_file():
            split_doc = load_split(args.split_file)
            check_split_against_metadata(split_doc, metadata)
        else:
            # Imagen Docker sin `evaluation/`: se reconstruye y se exige la huella publicada.
            split_doc = build_split(metadata)
            if split_digest(split_doc) != SPLIT_SHA256:
                raise EvaluationError("la particion reconstruida no coincide con ds03_v1")
        entries = select_entries(split_doc, args.split, metadata, limit=args.limit)
        llm_variants = [v for v in variants if VARIANTS[v].uses_llm]
        categories: dict[str, int] = defaultdict(int)
        for entry in entries:
            categories[entry["category"]] += 1
        plan = {
            "split": args.split,
            "n_docs": len(entries),
            "categories": dict(sorted(categories.items())),
            "variants": variants,
            "runs": args.runs,
            "documents_x_runs": len(entries) * (len(variants) - len(llm_variants))
            + len(entries) * len(llm_variants) * args.runs,
        }
        print(json.dumps(plan, ensure_ascii=False, indent=1))
        if args.dry_run:
            return 0

        engines = engines_factory(with_e00=args.with_e00, need_llm=bool(llm_variants))
        stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
        out = args.out or pathlib.Path("evaluation") / "outputs" / "ds03" / f"{args.split}-{stamp}"
        out.mkdir(parents=True, exist_ok=True)
        config = {
            **plan,
            "dataset": split_doc["dataset"],
            "split_version": SPLIT_VERSION,
            "split_sha256": split_digest(split_doc),
            "source": source.label,
            "with_e00": args.with_e00,
            "policy_threshold": engines.policy_threshold,
            "llm_deployment": os.environ.get("FOUNDRY_DEPLOYMENT") if llm_variants else None,
            "started_at": stamp,
            "python": sys.version.split()[0],
            "packages": _package_versions(),
            "variant_specs": {v: VARIANTS[v].description for v in variants},
        }
        with (out / "records.jsonl").open("w", encoding="utf-8") as handle:

            def write(record: dict[str, Any]) -> None:
                handle.write(json.dumps(record, ensure_ascii=False) + "\n")
                handle.flush()

            records = evaluate(
                entries, source, engines, variants=variants, runs=args.runs, on_record=write
            )
        summary = summarize(records, variants=variants, n_bootstrap=args.n_bootstrap)
        (out / "summary.json").write_text(
            json.dumps({"config": config, **summary}, indent=1, ensure_ascii=False),
            encoding="utf-8",
        )
        (out / "summary.md").write_text(render_markdown(summary, config), encoding="utf-8")
        print(render_markdown(summary, config))
        print(f"resultados en {out}")
        return 0
    except EvaluationError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


__all__ = [
    "VARIANTS",
    "BlobSource",
    "CachedEngine",
    "Engines",
    "EvaluationError",
    "HubSource",
    "LocalSource",
    "UsageMeter",
    "VLMDirectExtractor",
    "bootstrap_mean",
    "build_split",
    "compare_variants",
    "evaluate",
    "main",
    "mcnemar_exact",
    "run_document",
    "select_dev",
    "summarize",
]


if __name__ == "__main__":
    raise SystemExit(main())
