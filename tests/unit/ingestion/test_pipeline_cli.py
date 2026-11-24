"""Pipeline de extremo a extremo (fuentes y destino falsos) y punto de entrada CLI."""

from __future__ import annotations

import json
import os
import tempfile
from dataclasses import replace
from pathlib import Path

import pytest
from fakes import (
    FIXED_NOW,
    MANIFEST_SCHEMA_PATH,
    SHA,
    FakeSession,
    MemorySink,
    catmus_blob,
    catmus_name,
    hf_api_url,
    load_entry,
    make_context,
    make_env,
    make_png,
    make_zip,
    register_hf_dataset,
    register_hf_listing,
    sha256,
)
from jsonschema import Draft202012Validator

from invoice_agent.ingestion import cli
from invoice_agent.ingestion.config import DEFAULT_MAX_BYTES_PER_DATASET
from invoice_agent.ingestion.errors import (
    IntegrityError,
    LimitExceededError,
    NotPinnedError,
    SecurityError,
)
from invoice_agent.ingestion.pipeline import ingest_summary, run_ingest, run_plan
from invoice_agent.ingestion.sources import RemoteFile, SourcePlan
from invoice_agent.ingestion.sources.huggingface import HuggingFaceSource
from invoice_agent.ingestion.sources.roboflow import RoboflowSource
from invoice_agent.ingestion.splits import Record

VALIDATOR = Draft202012Validator(json.loads(MANIFEST_SCHEMA_PATH.read_text(encoding="utf-8")))
REPO = "drew-ipp/invoice-extraction-benchmark"
GOOD = make_png(8, 8, 0)
ARCHIVE = make_zip(
    {
        "images/a.png": GOOD,
        "images/b.png": GOOD,  # mismo contenido que a.png -> duplicado exacto
        "images/bad.png": b"this is not a png",
        "labels/x.txt": b"hello",
    }
)
FILES = {
    "README.md": b"# card",
    "data/train.zip": ARCHIVE,
    "docs/notes.txt": b"notes",
    "loader.py": b"import os; os.system('boom')",
}
ORIG = f"DS-03/{SHA}/original"
MANIFEST_KEY = f"DS-03/{SHA}/_provenance/run-0001.manifest.json"


def _setup(files: dict[str, bytes] | None = None, **register: object):
    session, sink = FakeSession(), MemorySink()
    register_hf_dataset(session, REPO, files or FILES, **register)
    ctx = make_context(session, sink)
    return ctx, session, sink, HuggingFaceSource(ctx.client), load_entry("DS-03", revision=SHA)


def _errors(manifest: dict) -> list[str]:
    return [e.message for e in VALIDATOR.iter_errors(manifest)]


# --- plan ---------------------------------------------------------------------


def test_plan_estimates_without_downloading_or_storing_data() -> None:
    ctx, session, sink, source, _ = _setup()
    session.routes[hf_api_url(REPO, "main")] = session.routes[hf_api_url(REPO, SHA)]
    unpinned = load_entry("DS-03", revision="pending_verification")
    report = run_plan(ctx, source=source, entry=unpinned)  # sin fijar: solo plan
    assert report["estimate"]["files"] == 3  # loader.py excluido
    assert report["estimate"]["bytes"] == sum(len(FILES[p]) for p in FILES if p != "loader.py")
    assert report["estimate"]["verdict"] == "within_limits"
    assert report["source"]["trust_remote_code"] is False
    assert session.urls == [hf_api_url(REPO, "main")]  # ni un archivo de datos
    assert sink.keys("raw") == [] and sink.keys("curated") == []
    assert sink.keys("artifacts") == ["ingestion/DS-03/run-0001/plan.json"]
    assert any("Fijar" in note for note in report["notes"])


def test_plan_flags_datasets_that_exceed_limits() -> None:
    ctx, _, _, source, entry = _setup()
    small = replace(ctx.settings, max_bytes_per_dataset=10)
    ctx.settings = small  # type: ignore[misc]
    assert run_plan(ctx, entry, source)["estimate"]["verdict"] == "exceeds_limits"


GIB = 1024**3
MIB = 1024**2


def test_plan_reports_the_include_filter_and_what_it_excluded() -> None:
    entry = load_entry("DS-04", revision=SHA)
    session, sink = FakeSession(), MemorySink()
    register_hf_listing(
        session,
        entry.repo_id,
        {
            "README.md": MIB,
            ".gitattributes": 1024,
            catmus_name("spa", "train", 0): 500 * MIB,
            catmus_name("spa", "validation", 0): 54 * MIB,
            catmus_name("fra", "train", 0): 5 * GIB,
            catmus_name("lat", "train", 0): 5 * GIB,
        },
    )
    ctx = make_context(session, sink)
    report = run_plan(ctx, entry, HuggingFaceSource(ctx.client))

    assert report["source"]["include_patterns"] == list(entry.include_patterns)
    assert report["estimate"]["files"] == 4
    assert report["estimate"]["bytes"] == MIB + 1024 + 554 * MIB
    assert report["estimate"]["verdict"] == "within_limits"  # sin el filtro serian ~10 GiB mas
    assert report["estimate"]["skipped_by_reason"] == {"excluded_by_filter": 2}
    assert any("filtro include_patterns activo" in note for note in report["notes"])
    assert session.urls == [hf_api_url(entry.repo_id, SHA)]  # solo metadatos: no se descargo nada
    assert sink.keys("raw") == [] and sink.keys("curated") == []
    assert sink.keys("artifacts") == ["ingestion/DS-04/run-0001/plan.json"]
    stored = sink.get_json("artifacts", "ingestion/DS-04/run-0001/plan.json")
    assert stored["estimate"] == report["estimate"]


def test_the_default_dataset_cap_is_12_gib_and_a_ds06_sized_listing_fits() -> None:
    assert DEFAULT_MAX_BYTES_PER_DATASET == 12 * GIB == 12_884_901_888
    assert make_context(FakeSession()).settings.max_bytes_per_dataset == 12 * GIB
    assert make_context(FakeSession()).settings.max_file_bytes == GIB  # por archivo: sigue en 1 GiB

    entry = load_entry("DS-03", revision=SHA)  # solo importa la forma del listado
    shards = {f"data/shard-{i:02d}.parquet": 170 * MIB for i in range(48)}  # 48 archivos
    shards["data/shard-47.parquet"] = 516 * MIB  # el mayor fragmento ronda los 516 MiB (< 1 GiB)
    assert 8 * GIB < sum(shards.values()) < 12 * GIB  # ~8,3 GiB: antes (5 GiB) no cabia

    session = FakeSession()
    register_hf_listing(session, REPO, shards)
    ctx = make_context(session)
    report = run_plan(ctx, entry, HuggingFaceSource(ctx.client))
    assert report["estimate"]["bytes"] == sum(shards.values())
    assert report["estimate"]["verdict"] == "within_limits"
    assert report["limits"]["max_bytes_per_dataset"] == 12 * GIB

    # con el tope anterior (5 GiB) el mismo listado se habria rechazado
    ctx.settings = replace(ctx.settings, max_bytes_per_dataset=5 * GIB)  # type: ignore[misc]
    assert run_plan(ctx, entry, HuggingFaceSource(ctx.client))["estimate"]["verdict"] == (
        "exceeds_limits"
    )


def test_a_listing_above_12_gib_is_still_flagged_and_refused_before_downloading() -> None:
    entry = load_entry("DS-03", revision=SHA)
    session, sink = FakeSession(), MemorySink()
    register_hf_listing(session, REPO, {"a.parquet": 12 * GIB, "b.parquet": 1})
    ctx = make_context(session, sink)
    assert run_plan(ctx, entry, HuggingFaceSource(ctx.client))["estimate"]["verdict"] == (
        "exceeds_limits"
    )
    with pytest.raises(LimitExceededError):
        run_ingest(ctx, entry, HuggingFaceSource(ctx.client))
    assert sink.keys("raw") == []
    assert all("resolve" not in url for url in session.urls)  # nada se descargo


# --- ingestion ----------------------------------------------------------------


def test_ingest_of_catmus_like_names_stores_sanitized_keys_and_keeps_the_source_path() -> None:
    entry = load_entry("DS-04", revision=SHA)
    spa_train, spa_val = catmus_name("spa", "train", 0), catmus_name("spa", "validation", 0)
    fra_train, eng_train = catmus_name("fra", "train", 0), catmus_name("eng", "train", 0)
    files = {
        "README.md": b"# card",
        ".gitattributes": b"*.parquet filter=lfs",
        spa_train: b"spa-train",
        spa_val: b"spa-val",
        fra_train: b"fra-train",
        eng_train: b"eng-train",
    }
    session, sink = FakeSession(), MemorySink()
    register_hf_dataset(session, entry.repo_id, files)
    ctx = make_context(session, sink)

    manifest = run_ingest(ctx, entry, HuggingFaceSource(ctx.client))

    orig = f"DS-04/{SHA}/original"
    assert sink.keys("raw") == sorted(
        [
            f"{orig}/README.md",
            f"{orig}/.gitattributes",
            f"{orig}/{catmus_blob('spa', 'train', 0)}",
            f"{orig}/{catmus_blob('spa', 'validation', 0)}",
            f"DS-04/{SHA}/_provenance/run-0001.manifest.json",
        ]
    )
    assert all("<" not in key and ">" not in key for key in sink.keys("raw"))
    assert sink.blobs[("raw", f"{orig}/{catmus_blob('spa', 'train', 0)}")] == b"spa-train"

    # se descarga con el nombre ORIGINAL codificado; los `fra`/`eng` nunca se piden
    downloads = [u for u in session.urls if "/resolve/" in u]
    assert len(downloads) == 4 and sum("%3Cspa%3E" in u for u in downloads) == 2
    assert not any("%3Cfra%3E" in u or "%3Ceng%3E" in u for u in session.urls)

    assert manifest["outcome"] == "succeeded" and _errors(manifest) == []
    assert manifest["source"]["include_patterns"] == list(entry.include_patterns)
    originals = {f["path"]: f for f in manifest["files"] if f["role"] == "original"}
    shard = originals[catmus_blob("spa", "train", 0)]
    assert shard["source_path"] == spa_train  # el nombre original queda trazable en el manifiesto
    assert shard["status"] == "uploaded" and shard["sha256"] == sha256(b"spa-train")
    assert originals["README.md"]["source_path"] == "README.md"
    excluded = {f["path"]: f for f in manifest["files"] if f.get("reason") == "excluded_by_filter"}
    assert set(excluded) == {fra_train, eng_train}
    assert all(f["status"] == "skipped" and f["blob"] is None for f in excluded.values())


def test_ingest_fails_closed_before_any_download_when_sanitized_keys_collide() -> None:
    entry = load_entry("DS-04", revision=SHA, include_patterns=())
    session, sink = FakeSession(), MemorySink()
    clashing = {"L<spa>.parquet": b"one", "L_spa_.parquet": b"two"}
    register_hf_dataset(session, entry.repo_id, clashing)
    ctx = make_context(session, sink)
    with pytest.raises(SecurityError, match="colision"):
        run_ingest(ctx, entry, HuggingFaceSource(ctx.client))
    assert sink.blobs == {} and all("/resolve/" not in url for url in session.urls)


def test_run_ingest_rechecks_collisions_even_if_a_source_forgets_to() -> None:
    class _CollidingSource(_FakeSource):
        def plan(self, entry):
            url = "https://huggingface.co/x/"
            return SourcePlan(
                kind="huggingface",
                revision=SHA,
                files=[
                    RemoteFile("a_b_.bin", url + "1", 1, None, source_path="a<b>.bin"),
                    RemoteFile("a_b_.bin", url + "2", 1, None, source_path="a>b<.bin"),
                ],
            )

    session, sink = FakeSession(), MemorySink()
    ctx = make_context(session, sink)
    with pytest.raises(SecurityError, match="colision"):
        run_ingest(ctx, load_entry("DS-03", revision=SHA), _CollidingSource())
    assert session.calls == [] and sink.blobs == {}


def test_ingest_stores_originals_immutably_with_verified_hashes_and_manifest() -> None:
    ctx, session, sink, source, entry = _setup()
    manifest = run_ingest(ctx, entry, source)

    assert sink.keys("raw") == sorted(
        [f"{ORIG}/README.md", f"{ORIG}/data/train.zip", f"{ORIG}/docs/notes.txt", MANIFEST_KEY]
    )
    assert sink.blobs[("raw", f"{ORIG}/data/train.zip")] == ARCHIVE
    assert not any("loader.py" in url for url in session.urls)  # el codigo nunca se descarga
    assert manifest["outcome"] == "succeeded" and _errors(manifest) == []
    assert sink.get_json("raw", MANIFEST_KEY)["run_id"] == "run-0001"

    originals = {f["path"]: f for f in manifest["files"] if f["role"] == "original"}
    assert originals["loader.py"]["status"] == "skipped"
    assert originals["loader.py"]["reason"] == "executable_code_not_ingested"
    for path, data in FILES.items():
        if path != "loader.py":
            assert originals[path]["sha256"] == sha256(data) == originals[path]["expected_sha256"]
            assert originals[path]["size"] == len(data)
            assert originals[path]["status"] == "uploaded"
    assert manifest["source"]["revision"] == SHA
    # el manifiesto copia lo que dice el catalogo: licencia verificada contra la fuente, el resto
    # (idioma, origen de la escritura) sigue pendiente y no se inventa
    assert manifest["dataset"]["license"] == "CC-BY-4.0"
    assert manifest["dataset"]["language"] == "pending_verification"
    assert manifest["dataset"]["writing_origin"] == "pending_verification"
    assert manifest["dataset"]["verification_status"] == "partially_verified"


def test_manifest_sha256_is_reported_so_the_catalog_never_needs_to_read_the_blob() -> None:
    ctx, _, sink, source, entry = _setup()
    manifest = run_ingest(ctx, entry, source)
    stored = sink.blobs[("raw", MANIFEST_KEY)]
    blob = manifest["manifest_blob"]
    assert blob["sha256"] == sha256(stored) and blob["size"] == len(stored)
    assert (blob["container"], blob["key"]) == ("raw", MANIFEST_KEY)
    assert _errors(manifest) == []  # el esquema admite sha256/size en `manifest_blob`
    # el manifiesto almacenado no puede contener su propio hash
    assert "sha256" not in sink.get_json("raw", MANIFEST_KEY)["manifest_blob"]


def test_ingest_summary_is_aggregated_and_exposes_no_file_names() -> None:
    ctx, _, _, source, entry = _setup()
    manifest = run_ingest(ctx, entry, source)
    summary = ingest_summary(manifest)
    assert summary["outcome"] == "succeeded" and summary["revision"] == SHA
    assert summary["totals"] == manifest["totals"]
    assert summary["duplicates"] == 1
    assert summary["manifest_blob"]["sha256"] == manifest["manifest_blob"]["sha256"]
    assert summary["files_by_role_status"]["original:uploaded"] == 3
    assert summary["files_by_role_status"]["original:skipped"] == 1
    assert summary["skipped_or_rejected_by_reason"]["executable_code_not_ingested"] == 1
    rendered = json.dumps(summary)
    for private in ("loader.py", "train.zip", "notes.txt", "bad.png", "this is not a png"):
        assert private not in rendered


def test_ingest_summary_keeps_only_the_reason_label_not_free_text() -> None:
    manifest = {
        "outcome": "succeeded",
        "totals": {},
        "files": [
            {
                "role": "derived",
                "status": "rejected",
                "reason": "invalid_image: texto libre secreto",
            },
            {"role": "original", "status": "skipped", "reason": "excluded_by_filter"},
        ],
    }
    summary = ingest_summary(manifest)
    assert summary["skipped_or_rejected_by_reason"] == {
        "excluded_by_filter": 1,
        "invalid_image": 1,
    }
    assert "secreto" not in json.dumps(summary)


def test_cli_ingest_logs_the_manifest_hash_and_totals_only(
    cli_env: MemorySink, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    ctx, _, _, source, entry = _setup()
    manifest = run_ingest(ctx, entry, source)
    monkeypatch.setattr(cli, "run_ingest", lambda *_a, **_k: manifest)
    assert cli.main(["ingest", "--dataset", "DS-03"], make_env()) == 0
    out = capsys.readouterr().out
    done = [json.loads(line) for line in out.splitlines() if "ingestion completada" in line]
    assert len(done) == 1
    summary = done[0]["summary"]
    assert summary["manifest_blob"]["sha256"] == manifest["manifest_blob"]["sha256"]
    assert summary["totals"]["files_stored"] == manifest["totals"]["files_stored"]
    assert "loader.py" not in out and "train.zip" not in out


def test_ingest_extracts_archives_validates_images_and_reports_duplicates() -> None:
    ctx, _, sink, source, entry = _setup()
    manifest = run_ingest(ctx, entry, source)
    prefix = f"DS-03/{SHA}/extracted/{sha256(ARCHIVE)[:16]}"
    assert sink.keys("curated") == [
        f"{prefix}/images/a.png",
        f"{prefix}/images/b.png",
        f"{prefix}/labels/x.txt",
    ]

    derived = {f["path"].split("!", 1)[1]: f for f in manifest["files"] if f["role"] == "derived"}
    assert derived["images/bad.png"]["status"] == "rejected"
    assert derived["images/bad.png"]["reason"].startswith("invalid_image")
    assert derived["images/bad.png"]["blob"] is None
    assert derived["images/a.png"]["validation"]["image"]["format"] == "PNG"
    assert derived["images/a.png"]["derived_from"]["archive_sha256"] == sha256(ARCHIVE)

    assert len(manifest["duplicates"]) == 1
    assert {manifest["duplicates"][0]["original"], manifest["duplicates"][0]["duplicate"]} == {
        f"curated/{prefix}/images/a.png",
        f"curated/{prefix}/images/b.png",
    }


def test_analysis_sections_are_pending_without_an_annotation_adapter() -> None:
    ctx, _, _, source, entry = _setup()
    manifest = run_ingest(ctx, entry, source)
    for section in ("annotation_validation", "language", "splits"):
        assert manifest[section]["status"] == "pending_verification"
    assert manifest["pii"]["status"] == "not_assessed"  # nunca se afirma "sin PII" sin analizar


def test_rerun_is_idempotent_and_never_overwrites() -> None:
    ctx, session, sink, source, entry = _setup()
    run_ingest(ctx, entry, source)
    snapshot = dict(sink.blobs)
    session.calls.clear()

    again = run_ingest(ctx, entry, source)  # mismo run_id
    assert sink.blobs == snapshot
    statuses = {f["status"] for f in again["files"] if f["status"] != "skipped"}
    assert statuses == {"already_present", "rejected"}
    assert session.urls == [hf_api_url(REPO, SHA)]  # los originales no se vuelven a descargar

    # origen modificado aguas arriba: el original inmutable se conserva
    session.add_bytes(
        "https://huggingface.co/datasets/drew-ipp/invoice-extraction-benchmark/resolve/"
        f"{SHA}/docs/notes.txt",
        b"CHANGED",
    )
    ctx2 = make_context(session, sink, run_id="run-0002")
    third = run_ingest(ctx2, entry, source)
    assert sink.blobs[("raw", f"{ORIG}/docs/notes.txt")] == b"notes"
    assert any(k.endswith("run-0002.manifest.json") for k in sink.keys("raw"))
    assert {f["status"] for f in third["files"] if f["path"] == "docs/notes.txt"} == {
        "already_present"
    }


def test_existing_blob_with_a_different_hash_is_reported_as_integrity_error() -> None:
    ctx, _, sink, source, entry = _setup()
    run_ingest(ctx, entry, source)
    key = ("raw", f"{ORIG}/docs/notes.txt")
    sink.metadata[key]["sha256"] = "f" * 64  # el blob almacenado no corresponde al hash esperado
    with pytest.raises(IntegrityError):
        run_ingest(ctx, entry, source)


def test_not_pinned_dataset_cannot_be_ingested_and_touches_nothing() -> None:
    ctx, session, sink, source, _ = _setup()
    with pytest.raises(NotPinnedError):
        run_ingest(ctx, load_entry("DS-03", revision="pending_verification"), source)
    assert sink.blobs == {} and session.calls == []


def test_size_and_file_count_limits_are_enforced_before_downloading() -> None:
    ctx, session, sink, source, entry = _setup()
    ctx.settings = replace(ctx.settings, max_bytes_per_dataset=10)  # type: ignore[misc]
    with pytest.raises(LimitExceededError):
        run_ingest(ctx, entry, source)
    ctx.settings = replace(ctx.settings, max_bytes_per_dataset=10**9, max_files=2)  # type: ignore[misc]
    with pytest.raises(LimitExceededError):
        run_ingest(ctx, entry, source)
    assert session.urls == [hf_api_url(REPO, SHA)] * 2
    assert sink.blobs == {}


def test_integrity_failure_leaves_no_partial_blob_and_records_a_partial_manifest() -> None:
    ctx, _, sink, source, entry = _setup(lfs_hash_overrides={"data/train.zip": "0" * 64})
    with pytest.raises(IntegrityError):
        run_ingest(ctx, entry, source)
    assert ("raw", f"{ORIG}/data/train.zip") not in sink.blobs
    assert ("raw", MANIFEST_KEY) not in sink.blobs  # no hay manifiesto final de exito
    partial = sink.get_json("artifacts", "ingestion/DS-03/run-0001/manifest.partial.json")
    assert partial["outcome"] == "failed" and partial["error"]["type"] == "IntegrityError"
    assert _errors(partial) == []
    assert any(f["path"] == "README.md" and f["status"] == "uploaded" for f in partial["files"])


def test_zip_with_zip_slip_aborts_ingestion() -> None:
    evil = make_zip({"ok.txt": b"1", "../../evil.txt": b"x"})
    ctx, _, sink, source, entry = _setup({"data/evil.zip": evil})
    with pytest.raises(Exception, match="ruta|segmento"):
        run_ingest(ctx, entry, source)
    assert all("evil.txt" not in key for key in sink.keys("curated"))
    assert (
        sink.get_json("artifacts", "ingestion/DS-03/run-0001/manifest.partial.json")["error"][
            "type"
        ]
        == "SecurityError"
    )


def test_ingestion_creates_no_local_files(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def forbidden(*_a: object, **_k: object) -> None:
        raise AssertionError("no se permite crear archivos temporales locales")

    for name in (
        "NamedTemporaryFile",
        "mkstemp",
        "TemporaryFile",
        "SpooledTemporaryFile",
        "mkdtemp",
    ):
        monkeypatch.setattr(tempfile, name, forbidden)
    monkeypatch.chdir(tmp_path)
    ctx, _, _, source, entry = _setup()
    run_ingest(ctx, entry, source)
    assert os.listdir(tmp_path) == []


def test_records_analysis_language_pii_spanish_filter_and_splits() -> None:
    session, sink = FakeSession(), MemorySink()
    register_hf_dataset(session, "CATMuS/modern", {"data/x.txt": b"x"})
    ctx = make_context(session, sink)
    es = "El recibo de la tienda fue pagado por el cliente en la caja y no hay mas deuda pendiente"
    en = "The invoice from the store was paid by the customer and there is no other debt to settle"
    records = [
        Record("r1", writer_id="w1", text=es),
        Record("r2", writer_id="w1", text=en),
        Record(
            "r3", writer_id="w2", text="Escribir a ana.perez@example.com para consultas del pago"
        ),
    ]
    entry = load_entry("DS-04", revision=SHA)
    manifest = run_ingest(
        ctx, entry, HuggingFaceSource(ctx.client), records=records, writer_ids_reliable=True
    )
    assert _errors(manifest) == []
    assert manifest["language"]["status"] == "heuristic_unverified"
    assert manifest["language"]["distribution"]["es"] >= 1
    assert manifest["pii"]["counts"]["email"] == 1
    assert manifest["spanish_filter"]["summary"]["include"] >= 1
    assert manifest["spanish_filter"]["summary"]["exclude"] == 1
    assert manifest["splits"]["leakage_risk"] == "none_detected"

    assert sink.keys("annotations") == [f"DS-04/{SHA}/spanish_filter.v1.json"]
    split_plan = sink.get_json("curated", f"DS-04/{SHA}/splits/split-v1-invoice-agent-v1.json")
    assert split_plan["assignments"]["r1"] == split_plan["assignments"]["r2"]  # mismo escritor
    # el texto y los datos personales nunca se guardan en manifiestos ni indices
    stored = b"".join(sink.blobs.values())
    assert b"ana.perez@example.com" not in stored and es.encode() not in stored


def test_roboflow_ingestion_end_to_end_uses_header_auth_only() -> None:
    base = "https://api.roboflow.com/shadow-kolqs/handwritten-receipts-5dm3c/3/coco"
    link = "https://api.roboflow.com/dl/export.zip"
    export = make_zip({"train/1.png": GOOD, "train/_annotations.coco.json": b"{}"})
    session, sink = FakeSession(), MemorySink()
    session.add_json(base, {"export": {"link": link}})
    session.add_bytes(link, export)
    ctx = make_context(session, sink)
    entry = load_entry("DS-02", version="3", export_format="coco")
    manifest = run_ingest(ctx, entry, RoboflowSource(ctx.client, "RF-SECRET"))
    assert _errors(manifest) == []
    assert ("raw", "DS-02/v3/original/export-coco-v3.zip") in sink.blobs
    assert all("RF-SECRET" not in url and "api_key" not in url for url in session.urls)
    assert session.calls[0]["headers"]["Authorization"] == "Bearer RF-SECRET"
    assert "Authorization" in session.calls[1]["headers"]  # mismo host API: se permite el token
    assert b"RF-SECRET" not in b"".join(sink.blobs.values())


# --- CLI ----------------------------------------------------------------------


class _FakeSource:
    token_hosts: frozenset[str] = frozenset()

    def bearer_token(self) -> str | None:
        return None

    def plan(self, entry):
        return SourcePlan(
            kind="huggingface",
            revision=SHA,
            files=[RemoteFile("a.txt", "https://huggingface.co/x/a.txt", 3, None)],
        )


@pytest.fixture
def cli_env(monkeypatch: pytest.MonkeyPatch):
    sink = MemorySink()
    monkeypatch.setattr(cli, "build_azure_sink", lambda url, client_id: sink)
    monkeypatch.setattr(cli, "_build_source", lambda kind, settings, client: _FakeSource())
    return sink


def test_cli_selfcheck_succeeds_and_never_prints_secrets(
    capsys: pytest.CaptureFixture[str],
) -> None:
    env = make_env(ROBOFLOW_API_KEY="RF-SECRET-VALUE", HF_TOKEN="HF-SECRET-VALUE")
    assert cli.main(["selfcheck"], env) == 0
    out = capsys.readouterr().out
    assert "RF-SECRET-VALUE" not in out and "HF-SECRET-VALUE" not in out
    line = json.loads(out.strip().splitlines()[-1])
    assert line["has_roboflow_credential"] is True and line["trust_remote_code"] is False


@pytest.mark.parametrize(
    ("argv", "env_overrides", "expected"),
    [
        ([], {}, 2),  # sin subcomando ni INGEST_MODE
        (["bogus"], {}, 2),  # subcomando invalido (argparse)
        (["plan"], {}, 2),  # falta el dataset
        (["plan", "--dataset", "DS-99"], {}, 2),  # dataset desconocido
        (["selfcheck"], {"AZURE_STORAGE_CONNECTION_STRING": "x"}, 2),  # clave prohibida
        (["selfcheck"], {"AZURE_STORAGE_ACCOUNT_NAME": ""}, 2),
    ],
)
def test_cli_configuration_errors_exit_with_code_2(argv, env_overrides, expected, cli_env) -> None:
    assert cli.main(argv, make_env(**env_overrides)) == expected


def test_cli_plan_writes_report_to_artifacts(cli_env: MemorySink) -> None:
    assert cli.main(["plan", "--dataset", "DS-04"], make_env()) == 0
    assert cli_env.keys("artifacts") == ["ingestion/DS-04/run-0001/plan.json"]
    assert cli_env.keys("raw") == []


def test_cli_uses_ingest_mode_env_and_blocks_unpinned_ingest(cli_env: MemorySink) -> None:
    # DS-02 (Roboflow) sigue sin version/formato fijados y bloqueado en el catalogo
    env = make_env(INGEST_MODE="ingest", INGEST_DATASET_ID="DS-02")
    assert cli.main([], env) == NotPinnedError.exit_code
    assert cli_env.blobs == {}


def test_cli_unexpected_errors_return_1_without_leaking_details(
    cli_env: MemorySink, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    def boom(*_a: object, **_k: object) -> None:
        raise RuntimeError("secret-detail-should-not-print")

    monkeypatch.setattr(cli, "run_plan", boom)
    assert cli.main(["plan", "--dataset", "DS-04"], make_env()) == 1
    assert "secret-detail-should-not-print" not in capsys.readouterr().out


def test_fixed_clock_is_used_for_manifest_timestamps() -> None:
    ctx, _, _, source, entry = _setup()
    manifest = run_ingest(ctx, entry, source)
    assert (
        manifest["started_utc"]
        == manifest["finished_utc"]
        == FIXED_NOW.strftime("%Y-%m-%dT%H:%M:%SZ")
    )
