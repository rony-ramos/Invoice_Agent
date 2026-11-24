"""Orquestacion de la ingestion: `run_plan` (solo metadatos) y `run_ingest` (descarga real).

Disposicion de blobs (todo bajo el prefijo `<dataset>/<revision>/`):
  raw/        <ds>/<rev>/original/<ruta>              originales inmutables
  raw/        <ds>/<rev>/_provenance/<run>.manifest.json  manifiesto de la ejecucion
  curated/    <ds>/<rev>/extracted/<hash16>/<ruta>    derivados de archivos comprimidos
  curated/    <ds>/<rev>/splits/split-v1-<semilla>.json   particiones reproducibles
  annotations/<ds>/<rev>/spanish_filter.v1.json       indice (no destructivo) del filtro de espanol
  artifacts/  ingestion/<ds>/<run>/plan.json | manifest.partial.json   informes de ejecucion

Nada se escribe en disco local; nada se sobrescribe (`overwrite=False`).
"""

from __future__ import annotations

import logging
import mimetypes
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any

from invoice_agent.ingestion.archive import ArchiveLimits, RangeReader, extract_zip
from invoice_agent.ingestion.catalog import PENDING, DatasetEntry, require_pinned
from invoice_agent.ingestion.config import Settings
from invoice_agent.ingestion.dedup import DuplicateIndex
from invoice_agent.ingestion.errors import (
    AlreadyExistsError,
    IntegrityError,
    LimitExceededError,
    SourceError,
)
from invoice_agent.ingestion.hashing import sha256_hex
from invoice_agent.ingestion.http import SafeHttpClient
from invoice_agent.ingestion.images import validate_image
from invoice_agent.ingestion.language import classify_text, filter_spanish
from invoice_agent.ingestion.manifest import ManifestBuilder, canonical_json
from invoice_agent.ingestion.pii import NOT_ASSESSED, PiiScan, scan_text
from invoice_agent.ingestion.security import build_blob_key, sanitize_text
from invoice_agent.ingestion.sinks import BlobRef, BlobSink
from invoice_agent.ingestion.sources import RemoteFile, Source, SourcePlan
from invoice_agent.ingestion.splits import Record, build_split_plan
from invoice_agent.ingestion.transfer import ByteBudget, stream_download

DEFAULT_SPLIT_SEED = "invoice-agent-v1"
LOGGER = logging.getLogger("invoice_agent.ingestion")


def _utcnow() -> datetime:
    return datetime.now(UTC)


@dataclass
class RunContext:
    settings: Settings
    sink: BlobSink
    client: SafeHttpClient
    now: Callable[[], datetime] = field(default=_utcnow)


def _put_json(ctx: RunContext, ref: BlobRef, payload: Any) -> dict[str, Any]:
    """Sube JSON canonico sin sobrescribir. Devuelve {container,key,sha256,size,status}."""
    data = canonical_json(payload)
    try:
        result = ctx.sink.upload_stream(
            ref,
            iter((data,)),
            max_bytes=len(data),
            content_type="application/json",
            metadata={"run_id": sanitize_text(ctx.settings.run_id, 64)},
        )
        status = result.status
    except AlreadyExistsError:
        status = "already_present"
    return {
        "container": ref.container,
        "key": ref.key,
        "sha256": sha256_hex(data),
        "size": len(data),
        "status": status,
    }


def _limits(settings: Settings) -> dict[str, Any]:
    return {
        "max_bytes_per_dataset": settings.max_bytes_per_dataset,
        "max_file_bytes": settings.max_file_bytes,
        "max_files": settings.max_files,
        "max_image_pixels": settings.max_image_pixels,
        "max_image_bytes": settings.max_image_bytes,
        "allowed_domains": list(settings.allowed_domains),
    }


def _dataset_block(entry: DatasetEntry) -> dict[str, Any]:
    raw = entry.raw
    return {
        "id": entry.id,
        "name": entry.name,
        "platform": entry.platform,
        "url": entry.url,
        # Valores del catalogo: siguen siendo `pending_verification` hasta revision humana.
        "license": raw.get("license", PENDING),
        "writing_origin": raw.get("writing_origin", PENDING),
        "writing_origin_expected": raw.get("writing_origin_expected"),
        "language": raw.get("language", PENDING),
        "annotations": raw.get("annotations", {}),
        "verification_status": (raw.get("verification") or {}).get("status", PENDING),
        "limitations": raw.get("limitations", []),
    }


def _source_block(plan: SourcePlan, entry: DatasetEntry) -> dict[str, Any]:
    return {
        "kind": plan.kind,
        "url": entry.url,
        "revision": plan.revision,
        "trust_remote_code": False,
        "include_patterns": list(entry.include_patterns),
        "declared_by_source": plan.declared,
        "skipped": plan.skipped,
    }


def _skipped_by_reason(plan: SourcePlan) -> dict[str, int]:
    counts: dict[str, int] = {}
    for item in plan.skipped:
        counts[item["reason"]] = counts.get(item["reason"], 0) + 1
    return dict(sorted(counts.items()))


def ingest_summary(manifest: dict[str, Any]) -> dict[str, Any]:
    """Resumen AGREGADO de una ingestion para el log del job.

    Sin nombres de archivo, contenido ni muestras: solo conteos, el SHA-256 del manifiesto y su
    ubicacion (sin SAS). Sirve para anotar el catalogo sin leer el Blob desde una estacion.
    """
    by_status: dict[str, int] = {}
    by_reason: dict[str, int] = {}
    for item in manifest["files"]:
        label = f"{item['role']}:{item['status']}"
        by_status[label] = by_status.get(label, 0) + 1
        if item["status"] in ("skipped", "rejected") and item.get("reason"):
            reason = sanitize_text(str(item["reason"]).split(":", 1)[0], 60)  # sin detalle libre
            by_reason[reason] = by_reason.get(reason, 0) + 1
    source = manifest.get("source", {})
    return {
        "outcome": manifest["outcome"],
        "revision": source.get("revision"),
        "totals": manifest["totals"],
        "files_by_role_status": dict(sorted(by_status.items())),
        "skipped_or_rejected_by_reason": dict(sorted(by_reason.items())),
        "duplicates": len(manifest.get("duplicates", [])),
        "manifest_blob": manifest.get("manifest_blob"),
    }


def _content_type(path: str) -> str:
    guessed, _ = mimetypes.guess_type(path)
    return guessed or "application/octet-stream"


def run_plan(ctx: RunContext, entry: DatasetEntry, source: Source) -> dict[str, Any]:
    """Consulta metadatos y estima tamano/numero de archivos SIN descargar datos."""
    settings = ctx.settings
    plan = source.plan(entry)
    total = plan.total_bytes
    if total is None:
        verdict = "unknown_size"
    elif total <= settings.max_bytes_per_dataset and len(plan.files) <= settings.max_files:
        verdict = "within_limits"
    else:
        verdict = "exceeds_limits"
    report = {
        "report_version": 1,
        "run_id": settings.run_id,
        "mode": "plan",
        "created_utc": ctx.now().strftime("%Y-%m-%dT%H:%M:%SZ"),
        "dataset": _dataset_block(entry),
        "source": _source_block(plan, entry),
        "estimate": {
            "files": len(plan.files),
            "bytes": total,
            "bytes_known": total is not None,
            "verdict": verdict,
            "skipped_by_reason": _skipped_by_reason(plan),
        },
        "limits": _limits(settings),
        "notes": plan.notes
        + ["Fijar `source.revision`/`version` en el catalogo (Pull Request) antes de ingerir."],
    }
    ref = BlobRef(
        settings.container_artifacts,
        build_blob_key(["ingestion", entry.id, settings.run_id], "plan.json"),
    )
    report["report_blob"] = _put_json(ctx, ref, report)
    return report


def _existing(sink: BlobSink, ref: BlobRef, remote: RemoteFile) -> tuple[int, str | None]:
    """Valida un blob ya presente (idempotencia) frente al hash esperado de la fuente."""
    stored = sink.get_metadata(ref).get("sha256")
    if remote.sha256 and stored and remote.sha256 != stored:
        raise IntegrityError(f"el blob existente difiere del hash esperado: {ref}")
    return sink.size(ref), stored


def analyze_records(
    ctx: RunContext,
    entry: DatasetEntry,
    revision: str,
    records: Sequence[Record],
    *,
    seed: str = DEFAULT_SPLIT_SEED,
    writer_ids_reliable: bool = False,
) -> dict[str, Any]:
    """Idioma (con evidencia), PII, filtro de espanol y particiones sobre muestras normalizadas."""
    settings = ctx.settings
    distribution: dict[str, int] = {}
    pii = PiiScan()
    for record in records:
        if record.text:
            label = classify_text(record.text).label
            distribution[label] = distribution.get(label, 0) + 1
            pii.merge(scan_text(record.text))
    sections: dict[str, Any] = {
        "language": {
            "method": "stopword_profile_v1",
            "status": "heuristic_unverified",
            "distribution": dict(sorted(distribution.items())),
        },
        "pii": pii.as_dict() if any(r.text for r in records) else dict(NOT_ASSESSED),
    }
    if "spanish_filtering" in entry.raw:
        decisions = filter_spanish((r.sample_id, r.text, r.declared_language) for r in records)
        index = [
            {
                "sample_id": d.sample_id,
                "decision": d.decision,
                "reason": d.reason,
                "evidence": d.evidence,
                "declared_language": d.declared_language,
            }
            for d in decisions
        ]
        ref = BlobRef(
            settings.container_annotations,
            build_blob_key([entry.id, revision], "spanish_filter.v1.json"),
        )
        summary: dict[str, int] = {}
        for decision in decisions:
            summary[decision.decision] = summary.get(decision.decision, 0) + 1
        sections["spanish_filter"] = {
            "status": "heuristic_unverified",
            "summary": dict(sorted(summary.items())),
            "index_blob": _put_json(ctx, ref, {"version": 1, "decisions": index}),
        }
    plan = build_split_plan(records, seed=seed, writer_ids_reliable=writer_ids_reliable)
    plan_ref = BlobRef(
        settings.container_curated,
        build_blob_key([entry.id, revision, "splits"], f"split-v1-{seed}.json"),
    )
    sections["splits"] = {
        "seed": seed,
        "strategy": plan["strategy"],
        "leakage_risk": plan["leakage_risk"],
        "counts": plan["counts"],
        "plan_blob": _put_json(ctx, plan_ref, plan),
    }
    return sections


def run_ingest(
    ctx: RunContext,
    entry: DatasetEntry,
    source: Source,
    *,
    records: Sequence[Record] | None = None,
    writer_ids_reliable: bool = False,
) -> dict[str, Any]:
    """Descarga directa a Blob con todos los controles. Fail-closed ante cualquier anomalia."""
    settings = ctx.settings
    pinned = require_pinned(entry)  # sin revision/version exacta no se ingiere
    plan = source.plan(entry)
    if plan.kind == "huggingface" and plan.revision != pinned.revision:
        raise SourceError("la revision resuelta no coincide con la fijada en el catalogo")
    revision = plan.revision or "unknown"
    plan.validate_unique_paths()  # defensa en profundidad: ninguna clave de Blob compartida
    if len(plan.files) > settings.max_files:
        raise LimitExceededError("el dataset supera el maximo de archivos permitido")
    total = plan.total_bytes
    if total is not None and total > settings.max_bytes_per_dataset:
        raise LimitExceededError("el tamano estimado supera MAX_BYTES_PER_DATASET")

    started = ctx.now()
    builder = ManifestBuilder(
        run_id=settings.run_id,
        dataset=_dataset_block(entry),
        source=_source_block(plan, entry),
        limits=_limits(settings),
        started=started,
    )
    budget = ByteBudget(settings.max_bytes_per_dataset, settings.max_file_bytes)
    dedup = DuplicateIndex()
    meta = {
        "dataset_id": entry.id,
        "revision": sanitize_text(revision, 64),
        "run_id": sanitize_text(settings.run_id, 64),
    }
    for skipped in plan.skipped:
        builder.add_file(
            role="original",
            path=skipped["path"],
            container=None,
            key=None,
            size=None,
            sha256=None,
            md5_b64=None,
            status="skipped",
            reason=skipped["reason"],
        )

    try:
        for remote in plan.files:
            ref = BlobRef(
                settings.container_raw,
                build_blob_key([entry.id, revision, "original"], remote.path),
            )
            if ctx.sink.exists(ref):
                # Idempotencia: un original ya almacenado es inmutable; no se vuelve a descargar.
                size, sha = _existing(ctx.sink, ref, remote)
                md5_b64, status = None, "already_present"
            else:
                try:
                    result = stream_download(
                        ctx.client,
                        remote.url,
                        ctx.sink,
                        ref,
                        budget=budget,
                        expected_sha256=remote.sha256,
                        expected_size=remote.size,
                        bearer_token=source.bearer_token(),
                        token_hosts=source.token_hosts,
                        content_type=_content_type(remote.path),
                        metadata=meta,
                    )
                    size, sha = result.size, result.sha256
                    md5_b64, status = result.md5_b64, "uploaded"
                except AlreadyExistsError:  # carrera con otra ejecucion
                    size, sha = _existing(ctx.sink, ref, remote)
                    md5_b64, status = None, "already_present"
            if sha:
                dedup.check(sha, str(ref))
            builder.add_file(
                role="original",
                path=remote.path,
                container=ref.container,
                key=ref.key,
                size=size,
                sha256=sha,
                md5_b64=md5_b64,
                status=status,
                content_type=_content_type(remote.path),
                expected_sha256=remote.sha256,
                source_path=remote.source_path,
            )
            if settings.extract_archives and remote.path.lower().endswith(".zip"):
                extraction = extract_zip(
                    RangeReader(ctx.sink, ref),
                    sink=ctx.sink,
                    container=settings.container_curated,
                    key_prefix=[entry.id, revision, "extracted", (sha or "unknown")[:16]],
                    limits=ArchiveLimits(
                        max_member_bytes=settings.max_file_bytes,
                        max_total_bytes=settings.max_bytes_per_dataset,
                        max_image_bytes=settings.max_image_bytes,
                    ),
                    budget=budget,
                    image_validator=lambda data: validate_image(
                        data, max_pixels=settings.max_image_pixels
                    ),
                    metadata=meta,
                )
                for member in extraction.members:
                    if member.sha256:
                        dedup.check(member.sha256, str(member.ref))
                    image = (
                        {
                            "image": {
                                "format": member.image.format,
                                "width": member.image.width,
                                "height": member.image.height,
                                "mode": member.image.mode,
                            }
                        }
                        if member.image
                        else None
                    )
                    builder.add_file(
                        role="derived",
                        path=f"{remote.path}!{member.member_path}",
                        container=member.ref.container if member.ref else None,
                        key=member.ref.key if member.ref else None,
                        size=member.size,
                        sha256=member.sha256,
                        md5_b64=member.md5_b64,
                        status=member.status,
                        reason=member.reason,
                        validation=image,
                        derived_from={
                            "archive": str(ref),
                            "archive_sha256": sha,
                            "member": member.member_path,
                        },
                    )
        builder.set_section("duplicates", dedup.duplicates)
        if records is not None:
            for name, value in analyze_records(
                ctx, entry, revision, records, writer_ids_reliable=writer_ids_reliable
            ).items():
                builder.set_section(name, value)
        else:
            reason = "adaptador de anotaciones por dataset no configurado"
            for name in ("annotation_validation", "language", "splits"):
                builder.set_section(name, {"status": PENDING, "reason": reason})
            builder.set_section("pii", dict(NOT_ASSESSED))
        manifest = builder.build(finished=ctx.now(), outcome="succeeded")
        manifest_ref = BlobRef(
            settings.container_raw,
            build_blob_key([entry.id, revision, "_provenance"], f"{settings.run_id}.manifest.json"),
        )
        manifest["manifest_blob"] = {"container": manifest_ref.container, "key": manifest_ref.key}
        stored = _put_json(ctx, manifest_ref, manifest)
        # El hash NO puede estar dentro del propio manifiesto almacenado; se agrega solo a la copia
        # devuelta para que el job lo registre (y se pueda anotar en el catalogo sin leer el Blob).
        manifest["manifest_blob"] = {
            **manifest["manifest_blob"],
            "sha256": stored["sha256"],
            "size": stored["size"],
        }
        return manifest
    except Exception as exc:
        _write_partial_manifest(ctx, entry, builder, exc)
        raise


def _write_partial_manifest(
    ctx: RunContext, entry: DatasetEntry, builder: ManifestBuilder, exc: Exception
) -> None:
    """Deja constancia (en `artifacts`) de lo ocurrido antes del fallo. Nunca enmascara el error."""
    settings = ctx.settings
    try:
        partial = builder.build(finished=ctx.now(), outcome="failed")
        partial["error"] = {"type": type(exc).__name__, "message": sanitize_text(exc, 300)}
        partial_ref = BlobRef(
            settings.container_artifacts,
            build_blob_key(["ingestion", entry.id, settings.run_id], "manifest.partial.json"),
        )
        _put_json(ctx, partial_ref, partial)
    except Exception as write_error:  # el error original es el relevante
        LOGGER.warning("no se pudo escribir el manifiesto parcial: %s", type(write_error).__name__)
