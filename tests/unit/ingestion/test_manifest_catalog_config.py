"""Manifiesto (esquema), catalogo con compuerta de pinning y configuracion fail-closed."""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest
from fakes import (
    BASE_ENV,
    CATALOG_PATH,
    FIXED_NOW,
    MANIFEST_SCHEMA_PATH,
    SHA,
    load_entry,
    make_env,
    make_settings,
    sha256,
)
from jsonschema import Draft202012Validator

from invoice_agent.ingestion.catalog import load_catalog, require_pinned
from invoice_agent.ingestion.config import (
    DEFAULT_MAX_BYTES_PER_DATASET,
    DEFAULT_MAX_FILE_BYTES,
    FORBIDDEN_ENV_VARS,
    Settings,
)
from invoice_agent.ingestion.errors import ConfigError, NotPinnedError
from invoice_agent.ingestion.manifest import ManifestBuilder, canonical_json
from invoice_agent.ingestion.pipeline import _dataset_block, _limits, _source_block
from invoice_agent.ingestion.sources import SourcePlan

VALIDATOR = Draft202012Validator(json.loads(MANIFEST_SCHEMA_PATH.read_text(encoding="utf-8")))


def _manifest(**file_overrides: object) -> dict:
    entry = load_entry("DS-03")
    plan = SourcePlan(kind="huggingface", revision=SHA)
    builder = ManifestBuilder(
        run_id="run-1",
        dataset=_dataset_block(entry),
        source=_source_block(plan, entry),
        limits=_limits(make_settings()),
        started=FIXED_NOW,
    )
    base = {
        "role": "original",
        "path": "a.bin",
        "container": "raw",
        "key": "DS-03/x/original/a.bin",
        "size": 3,
        "sha256": sha256(b"abc"),
        "md5_b64": "kAFQmDzST7DWlj99KOF/cg==",
        "status": "uploaded",
    }
    builder.add_file(**{**base, **file_overrides})
    builder.add_file(
        role="original",
        path="loader.py",
        container=None,
        key=None,
        size=None,
        sha256=None,
        md5_b64=None,
        status="skipped",
        reason="executable_code_not_ingested",
    )
    return builder.build(finished=FIXED_NOW, outcome="succeeded")


def _errors(manifest: dict) -> list[str]:
    return [e.message for e in VALIDATOR.iter_errors(manifest)]


def test_schema_itself_is_valid() -> None:
    Draft202012Validator.check_schema(VALIDATOR.schema)


def test_builder_output_conforms_to_schema_and_totals_are_correct() -> None:
    manifest = _manifest()
    assert _errors(manifest) == []
    assert manifest["totals"] == {
        "files_total": 2,
        "files_stored": 1,
        "bytes_stored": 3,
        "files_skipped": 1,
    }
    assert manifest["source"]["trust_remote_code"] is False
    assert manifest["dataset"]["license"] == "CC-BY-4.0"  # verificada contra la fuente (DS-03)
    assert manifest["dataset"]["language"] == "pending_verification"  # lo demas no se inventa


def test_manifest_is_deterministic_and_sorted() -> None:
    assert canonical_json(_manifest()) == canonical_json(_manifest())
    assert canonical_json({"b": 1, "a": [2, 1]}) == b'{"a":[2,1],"b":1}'
    assert [f["path"] for f in _manifest()["files"]] == ["a.bin", "loader.py"]


@pytest.mark.parametrize(
    "mutation",
    [
        lambda m: m["source"].update(trust_remote_code=True),
        lambda m: m["files"][0].update(sha256="XYZ"),
        lambda m: m["files"][0].update(status="mystery"),
        lambda m: m["files"][0]["blob"].update(container="benchmark"),
        lambda m: m.pop("totals"),
        lambda m: m.update(outcome="maybe"),
        lambda m: m.update(manifest_version=2),
    ],
)
def test_schema_rejects_invalid_manifests(mutation) -> None:
    manifest = _manifest()
    mutation(manifest)
    assert _errors(manifest)


# --- catalogo ---------------------------------------------------------------


def test_catalog_has_exactly_the_four_selected_datasets() -> None:
    catalog = load_catalog(CATALOG_PATH)
    assert sorted(catalog) == ["DS-02", "DS-03", "DS-04", "DS-06"]
    assert {d.kind for d in catalog.values()} == {"huggingface", "roboflow"}


def test_discarded_datasets_never_appear() -> None:
    text = CATALOG_PATH.read_text(encoding="utf-8").lower()
    assert "mmuisd" not in text and "dysgraphia" not in text


PINNED_SHAS = {
    "DS-03": "446bab08662790cb39457792243bff5704373b95",
    "DS-04": "a23ea5136db7512c1d9ef08698aac8335c3e3be0",
    "DS-06": "8b5027ab2dc6cc944e0ce7fe37997ce046121e66",
}


# Resultado de la corrida remota del 2026-11-24 (del log del job: el manifiesto no se lee
# desde el equipo).
IMPORTED = {
    "DS-03": {
        "run_id": "caj-invoice-agent-ingest-dev-0ykrydg",
        "files_total": 385,
        "files_stored": 372,
        "bytes_stored": 37_260_948,
        "skipped": {"executable_code_not_ingested": 13},
        "manifest_sha256": "43e4e7bed03a8394c32d45bc979a7808053a56c454a73bbd6b7d3a018386cfd9",
    },
    "DS-04": {
        "run_id": "caj-invoice-agent-ingest-dev-1yslafd",
        "files_total": 213,
        "files_stored": 4,
        "bytes_stored": 581_106_655,
        "skipped": {"excluded_by_filter": 209},
        "manifest_sha256": "48aeebcbfe7da6c15dfb0241b25d04cc03c9e71c5086d0a30b3dfc55a432452b",
    },
    "DS-06": {
        "run_id": "caj-invoice-agent-ingest-dev-4gkjb9v",
        "files_total": 48,
        "files_stored": 48,
        "bytes_stored": 8_761_248_617,
        "skipped": {},
        "manifest_sha256": "516c50d52b154c0821ab2eb0538c407e4d2e2f73ee7a48d893bc12451eb7eb20",
    },
}


def test_catalog_does_not_invent_unverified_facts() -> None:
    catalog = load_catalog(CATALOG_PATH)
    for entry in catalog.values():
        raw = entry.raw
        # nunca se afirma sin verificar por una persona: idioma, origen de la escritura, version
        for field in ("language", "writing_origin", "version"):
            assert raw[field] == "pending_verification", (entry.id, field)
        # importar bytes no cuenta muestras ni particiones: siguen sin verificar
        assert raw["size"] == {"samples": "pending_verification", "splits": "pending_verification"}
        # un `: ` dentro de un texto plano de YAML lo convierte en un mapa y rompe el manifiesto
        assert all(isinstance(item, str) for item in raw["limitations"]), entry.id
    # DS-02 sigue completamente sin verificar y bloqueado (sin secretos ni IAM en esta fase)
    ds02 = catalog["DS-02"].raw
    assert ds02["license"] == "pending_verification"
    assert ds02["hashes"] == {"status": "not_computed"}
    assert ds02["ingestion"]["status"] == "blocked" and ds02["ingestion"]["pinned"] is False
    assert ds02["ingestion"]["blocked_reason"]
    # La licencia solo se registra donde hay evidencia de la fuente (y no sustituye revision humana)
    for dataset_id in PINNED_SHAS:
        raw = catalog[dataset_id].raw
        assert raw["license"] == "CC-BY-4.0", dataset_id
        assert raw["license_evidence"]["status"] == "declared_by_source_consistent"
        assert raw["declared_by_source"]["status"] == "declared_unverified"
        assert raw["verification"]["status"] == "partially_verified"
        assert raw["ingestion"]["pinned"] is True
    assert catalog["DS-06"].raw["license_evidence"]["review_required"] is True
    assert catalog["DS-04"].raw["spanish_filtering"]["status"] == "pending"
    assert catalog["DS-06"].raw["spanish_filtering"]["status"] == "pending"
    assert catalog["DS-06"].raw["writing_origin_expected"] == "synthetic"
    assert catalog["DS-04"].raw["writing_origin_expected"] == "human"


@pytest.mark.parametrize("dataset_id", sorted(IMPORTED))
def test_catalog_records_the_imported_quantities_and_manifest_hash(dataset_id: str) -> None:
    expected = IMPORTED[dataset_id]
    raw = load_catalog(CATALOG_PATH)[dataset_id].raw
    ingestion, hashes = raw["ingestion"], raw["hashes"]
    assert ingestion["status"] == "imported" and ingestion["outcome"] == "succeeded"
    assert ingestion["run_id"] == expected["run_id"]
    quantities = ingestion["quantities"]
    assert quantities["files_total"] == expected["files_total"]
    assert quantities["files_stored"] == expected["files_stored"]
    assert quantities["bytes_stored"] == expected["bytes_stored"]
    assert quantities["skipped_by_reason"] == expected["skipped"]
    assert quantities["files_skipped"] == sum(expected["skipped"].values())
    assert quantities["files_total"] == quantities["files_stored"] + quantities["files_skipped"]
    assert quantities["duplicates"] == 0
    # hash del manifiesto y URI: sin SAS, con la revision fijada y la ejecucion que lo genero
    assert hashes["manifest_sha256"] == expected["manifest_sha256"]
    assert re.fullmatch(r"[0-9a-f]{64}", hashes["manifest_sha256"])
    revision = PINNED_SHAS[dataset_id]
    prefix = f"https://stinvoiceagentdevtdgb54.blob.core.windows.net/raw/{dataset_id}/{revision}/"
    assert hashes["manifest_uri"] == f"{prefix}_provenance/{expected['run_id']}.manifest.json"
    assert ingestion["original_prefix"] == f"{prefix}original/"
    for uri in (hashes["manifest_uri"], ingestion["original_prefix"]):
        assert "?" not in uri and "sig=" not in uri


def test_catalog_text_never_carries_personal_contact_data() -> None:
    text = CATALOG_PATH.read_text(encoding="utf-8")
    assert not re.search(r"[\w.+-]+@[\w-]+\.[\w.-]+", text)  # ni correos de los autores de la ficha
    assert not re.search(r"(?i)(sig=|AccountKey=|sv=20)", text)  # ni SAS ni claves en las URI


def test_ds02_stays_blocked_until_it_has_a_pinned_export() -> None:
    with pytest.raises(NotPinnedError):
        require_pinned(load_entry("DS-02"))


@pytest.mark.parametrize("dataset_id", sorted(PINNED_SHAS))
def test_shipped_catalog_pins_exact_commit_shas(dataset_id: str) -> None:
    entry = load_entry(dataset_id)
    assert entry.revision == PINNED_SHAS[dataset_id]
    assert require_pinned(entry).revision == PINNED_SHAS[dataset_id]


@pytest.mark.parametrize(
    "bad", ["main", "v1.0", "ABCDEF" * 6 + "ABCD", "abc123", "pending_verification"]
)
def test_hugging_face_requires_exact_commit_sha(bad: str) -> None:
    with pytest.raises(NotPinnedError):
        require_pinned(load_entry("DS-03", revision=bad))


def test_pinning_accepts_exact_sha_and_roboflow_version() -> None:
    assert require_pinned(load_entry("DS-03", revision=SHA)).revision == SHA
    pinned = require_pinned(load_entry("DS-02", version="3", export_format="coco"))
    assert (pinned.version, pinned.export_format) == (3, "coco")
    with pytest.raises(NotPinnedError):
        require_pinned(load_entry("DS-02", version="3", export_format="weird"))
    with pytest.raises(NotPinnedError):
        require_pinned(load_entry("DS-02", version="latest", export_format="coco"))


def _write_catalog(tmp_path: Path, body: str) -> Path:
    path = tmp_path / "catalog.yaml"
    path.write_text("datasets:\n" + body, encoding="utf-8")
    return path


HF_ITEM = """  - id: DS-09
    name: {name}
    platform: Hugging Face
    url: {url}
    source: {{kind: huggingface, repo_id: {repo}}}
"""


def test_catalog_rejects_discarded_datasets(tmp_path: Path) -> None:
    body = HF_ITEM.format(name="MMUISD HCR", url="https://huggingface.co/datasets/o/n", repo="o/n")
    with pytest.raises(ConfigError):
        load_catalog(_write_catalog(tmp_path, body))


def test_catalog_rejects_url_repo_mismatch_and_foreign_hosts(tmp_path: Path) -> None:
    for url in ("https://huggingface.co/datasets/o/other", "https://evil.example.com/datasets/o/n"):
        body = HF_ITEM.format(name="Ok", url=url, repo="o/n")
        with pytest.raises(ConfigError):
            load_catalog(_write_catalog(tmp_path, body))


def test_catalog_rejects_duplicate_ids_and_missing_source(tmp_path: Path) -> None:
    ok = HF_ITEM.format(name="Ok", url="https://huggingface.co/datasets/o/n", repo="o/n")
    with pytest.raises(ConfigError):
        load_catalog(_write_catalog(tmp_path, ok + ok))
    with pytest.raises(ConfigError):
        load_catalog(_write_catalog(tmp_path, "  - id: DS-09\n    name: x\n"))


# --- include_patterns -----------------------------------------------------------

_HF_HEAD = (
    "  - id: DS-09\n    name: Ok\n    platform: Hugging Face\n"
    "    url: https://huggingface.co/datasets/o/n\n"
    "    source:\n      kind: huggingface\n      repo_id: o/n\n"
)
_RF_HEAD = (
    "  - id: DS-08\n    name: Ok\n    platform: Roboflow\n"
    "    url: https://universe.roboflow.com/w/p\n"
    "    source:\n      kind: roboflow\n      workspace: w\n      project: p\n"
)


def _with_patterns(head: str, patterns_yaml: str) -> str:
    return head + "      include_patterns:" + patterns_yaml + "\n"


def test_shipped_catalog_filters_only_ds04_and_pins_it_to_an_exact_sha() -> None:
    catalog = load_catalog(CATALOG_PATH)
    assert catalog["DS-04"].include_patterns == (
        "README.md",
        ".gitattributes",
        "data/*/L<spa>.*.parquet",
    )
    for dataset_id in ("DS-02", "DS-03", "DS-06"):
        assert catalog[dataset_id].include_patterns == ()
    # el filtro no sustituye la compuerta de pinning: DS-04 solo se ingiere con SHA exacto
    assert require_pinned(catalog["DS-04"]).revision == PINNED_SHAS["DS-04"]
    with pytest.raises(NotPinnedError):
        require_pinned(load_entry("DS-04", revision="main"))


def test_catalog_parses_valid_include_patterns(tmp_path: Path) -> None:
    body = _with_patterns(_HF_HEAD, '\n        - "README.md"\n        - "data/*/L<spa>.*.parquet"')
    entry = load_catalog(_write_catalog(tmp_path, body))["DS-09"]
    assert entry.include_patterns == ("README.md", "data/*/L<spa>.*.parquet")
    # sin la clave: sin filtro
    plain = load_catalog(_write_catalog(tmp_path, _HF_HEAD))["DS-09"]
    assert plain.include_patterns == ()


@pytest.mark.parametrize(
    "patterns_yaml",
    [
        " []",  # lista vacia: ambigua (omitir la clave para no filtrar)
        ' "data/*.parquet"',  # texto suelto en lugar de lista
        " 7",
        " {a: b}",
        '\n        - ""',
        '\n        - "/abs/x"',
        '\n        - "../x"',
        '\n        - "a//b"',
        '\n        - "a[b]"',
        '\n        - "a{b,c}"',
        '\n        - "a**b"',
        "\n        - 3",
    ],
)
def test_catalog_rejects_malformed_include_patterns(tmp_path: Path, patterns_yaml: str) -> None:
    with pytest.raises(ConfigError, match="DS-09"):
        load_catalog(_write_catalog(tmp_path, _with_patterns(_HF_HEAD, patterns_yaml)))


def test_catalog_rejects_include_patterns_on_roboflow(tmp_path: Path) -> None:
    # la entrada de Roboflow es valida sin filtro
    ok = load_catalog(_write_catalog(tmp_path, _RF_HEAD))
    assert ok["DS-08"].include_patterns == ()
    with pytest.raises(ConfigError, match="solo se admite en Hugging Face"):
        load_catalog(_write_catalog(tmp_path, _with_patterns(_RF_HEAD, '\n        - "x"')))


# --- configuracion ----------------------------------------------------------


def test_settings_load_defaults_and_derive_account_url() -> None:
    settings = Settings.from_env(BASE_ENV)
    assert settings.storage_account_url == "https://sttestaccount01.blob.core.windows.net"
    assert settings.trust_remote_code is False and settings.include_code_files is False
    assert settings.max_bytes_per_dataset == 12 * 1024**3 == DEFAULT_MAX_BYTES_PER_DATASET
    assert settings.max_bytes_per_dataset == 12_884_901_888
    assert settings.max_file_bytes == 1024**3 == DEFAULT_MAX_FILE_BYTES  # por archivo: sin cambios
    assert settings.mode is None and settings.run_id == "run-0001"


def test_dataset_cap_can_be_overridden_but_never_to_something_invalid() -> None:
    lowered = Settings.from_env(make_env(INGEST_MAX_BYTES_PER_DATASET=str(5 * 1024**3)))
    assert lowered.max_bytes_per_dataset == 5 * 1024**3  # el entorno sigue mandando
    for bad in ("0", "-1", "abc", "1.5"):
        with pytest.raises(ConfigError):
            Settings.from_env(make_env(INGEST_MAX_BYTES_PER_DATASET=bad))


@pytest.mark.parametrize("name", FORBIDDEN_ENV_VARS)
def test_keys_and_sas_make_startup_fail(name: str) -> None:
    with pytest.raises(ConfigError) as info:
        Settings.from_env(make_env(**{name: "VALOR-SECRETO-123"}))
    assert name in str(info.value)
    assert "VALOR-SECRETO-123" not in str(info.value)  # el valor nunca se muestra


@pytest.mark.parametrize("value", ["1", "true", "TRUE", "yes", "on"])
def test_trust_remote_code_can_never_be_enabled(value: str) -> None:
    with pytest.raises(ConfigError):
        Settings.from_env(make_env(INGEST_TRUST_REMOTE_CODE=value))


@pytest.mark.parametrize(
    "override",
    [
        {"AZURE_STORAGE_ACCOUNT_NAME": "Bad_Name"},
        {"AZURE_STORAGE_ACCOUNT_NAME": ""},
        {"AZURE_CLIENT_ID": "not-a-guid"},
        {"AZURE_STORAGE_CONTAINER_RAW": "UPPER"},
        {"INGEST_ALLOWED_DOMAINS": "*.com"},
        {"INGEST_ALLOWED_DOMAINS": ""},
        {"INGEST_MODE": "delete"},
        {"INGEST_MAX_FILE_BYTES": "0"},
        {"INGEST_MAX_FILE_BYTES": "abc"},
        {"INGEST_RUN_ID": "../escape"},
        {"INGEST_RUN_ID": "x" * 80},
        {"AZURE_STORAGE_ENDPOINT_SUFFIX": "evil.com/path"},
    ],
)
def test_invalid_configuration_is_rejected(override: dict[str, str]) -> None:
    with pytest.raises(ConfigError):
        Settings.from_env(make_env(**override))


def test_secrets_never_appear_in_repr_or_public_summary() -> None:
    settings = Settings.from_env(make_env(ROBOFLOW_API_KEY="RF-SECRET-1", HF_TOKEN="HF-SECRET-2"))
    dumped = repr(settings) + json.dumps(settings.public_summary())
    assert "RF-SECRET-1" not in dumped and "HF-SECRET-2" not in dumped
    assert settings.public_summary()["has_roboflow_credential"] is True
    assert settings.public_summary()["has_hf_credential"] is True


def test_run_id_falls_back_to_job_execution_name() -> None:
    env = {k: v for k, v in BASE_ENV.items() if k != "INGEST_RUN_ID"}
    env["CONTAINER_APP_JOB_EXECUTION_NAME"] = "job-abc123"
    assert Settings.from_env(env).run_id == "job-abc123"
