"""Configuracion del pipeline desde variables de entorno (fail-closed)."""

from __future__ import annotations

import re
import uuid
from collections.abc import Mapping
from dataclasses import dataclass, field

from invoice_agent.ingestion.errors import ConfigError
from invoice_agent.ingestion.security import DomainAllowlist, parse_domain_list

# Variables que darian acceso a Storage por un camino distinto de Managed Identity.
# Si alguna esta definida, el pipeline se niega a arrancar (no hay fallback).
FORBIDDEN_ENV_VARS = (
    "AZURE_STORAGE_KEY",
    "AZURE_STORAGE_ACCOUNT_KEY",
    "AZURE_STORAGE_ACCESS_KEY",
    "AZURE_STORAGE_CONNECTION_STRING",
    "AZURE_STORAGE_SAS_TOKEN",
    "AZURE_STORAGE_SAS",
)

# 12 GiB: DS-06 (OpenHand-Synth) pesa ~8,2 GiB segun el listado de Hugging Face (dato por
# verificar en `plan`). El tope por archivo sigue en 1 GiB (los shards llegan a ~0,5 GiB).
DEFAULT_MAX_BYTES_PER_DATASET = 12 * 1024**3
DEFAULT_MAX_FILE_BYTES = 1024**3

_ACCOUNT = re.compile(r"^[a-z0-9]{3,24}$")
_CONTAINER = re.compile(r"^[a-z0-9](?:[a-z0-9-]{1,61}[a-z0-9])$")
_RUN_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")
_TRUE = {"1", "true", "yes", "on"}
_ENDPOINT_SUFFIX = re.compile(r"^[a-z0-9]([a-z0-9.-]*[a-z0-9])?$")


@dataclass(frozen=True)
class Settings:
    storage_account_name: str
    storage_endpoint_suffix: str
    managed_identity_client_id: str
    container_raw: str
    container_curated: str
    container_annotations: str
    container_artifacts: str
    max_bytes_per_dataset: int
    max_file_bytes: int
    max_files: int
    max_image_pixels: int
    max_image_bytes: int
    allowed_domains: tuple[str, ...]
    catalog_path: str
    mode: str | None
    dataset_id: str | None
    run_id: str
    extract_archives: bool
    # Constantes de politica (no configurables por entorno a proposito):
    trust_remote_code: bool = False
    include_code_files: bool = False
    # Secretos inyectados por el gestor aprobado (Key Vault -> variables de entorno).
    roboflow_api_key: str | None = field(default=None, repr=False)
    hf_token: str | None = field(default=None, repr=False)

    @property
    def storage_account_url(self) -> str:
        return f"https://{self.storage_account_name}.blob.{self.storage_endpoint_suffix}"

    def allowlist(self) -> DomainAllowlist:
        return DomainAllowlist(self.allowed_domains)

    def public_summary(self) -> dict[str, object]:
        """Resumen seguro para registrar (sin secretos)."""
        return {
            "storage_account": self.storage_account_name,
            "containers": [
                self.container_raw,
                self.container_curated,
                self.container_annotations,
                self.container_artifacts,
            ],
            "max_bytes_per_dataset": self.max_bytes_per_dataset,
            "max_file_bytes": self.max_file_bytes,
            "max_files": self.max_files,
            "max_image_pixels": self.max_image_pixels,
            "allowed_domains": list(self.allowed_domains),
            "mode": self.mode,
            "dataset_id": self.dataset_id,
            "run_id": self.run_id,
            "trust_remote_code": self.trust_remote_code,
            "has_roboflow_credential": bool(self.roboflow_api_key),
            "has_hf_credential": bool(self.hf_token),
        }

    @classmethod
    def from_env(cls, env: Mapping[str, str]) -> Settings:
        present = sorted(name for name in FORBIDDEN_ENV_VARS if env.get(name))
        if present:
            raise ConfigError(
                "variables de acceso a Storage por clave/SAS prohibidas: " + ", ".join(present)
            )
        if env.get("INGEST_TRUST_REMOTE_CODE", "").strip().lower() in _TRUE:
            raise ConfigError("trust_remote_code esta prohibido (siempre False)")

        def required(name: str) -> str:
            value = env.get(name, "").strip()
            if not value:
                raise ConfigError(f"falta la variable de entorno {name}")
            return value

        def positive_int(name: str, default: int) -> int:
            raw = env.get(name, "").strip()
            if not raw:
                return default
            try:
                value = int(raw)
            except ValueError as exc:
                raise ConfigError(f"{name} debe ser un entero") from exc
            if value <= 0:
                raise ConfigError(f"{name} debe ser mayor que cero")
            return value

        account = required("AZURE_STORAGE_ACCOUNT_NAME")
        if not _ACCOUNT.match(account):
            raise ConfigError("AZURE_STORAGE_ACCOUNT_NAME no es un nombre de cuenta valido")

        client_id = required("AZURE_CLIENT_ID")
        try:
            uuid.UUID(client_id)
        except ValueError as exc:
            raise ConfigError("AZURE_CLIENT_ID debe ser un GUID") from exc

        suffix = env.get("AZURE_STORAGE_ENDPOINT_SUFFIX", "core.windows.net").strip().lower()
        if not _ENDPOINT_SUFFIX.match(suffix):
            raise ConfigError("AZURE_STORAGE_ENDPOINT_SUFFIX no es valido")

        containers = {}
        for key, name in (
            ("raw", "AZURE_STORAGE_CONTAINER_RAW"),
            ("curated", "AZURE_STORAGE_CONTAINER_CURATED"),
            ("annotations", "AZURE_STORAGE_CONTAINER_ANNOTATIONS"),
            ("artifacts", "AZURE_STORAGE_CONTAINER_ARTIFACTS"),
        ):
            value = required(name)
            if not _CONTAINER.match(value):
                raise ConfigError(f"{name} no es un nombre de contenedor valido")
            containers[key] = value

        domains = tuple(
            part.strip().lower()
            for part in required("INGEST_ALLOWED_DOMAINS").split(",")
            if part.strip()
        )
        parse_domain_list(",".join(domains))  # valida los patrones (lanza ConfigError)

        mode = env.get("INGEST_MODE", "").strip().lower() or None
        if mode not in (None, "plan", "ingest"):
            raise ConfigError("INGEST_MODE debe ser 'plan' o 'ingest'")

        run_id = (
            env.get("INGEST_RUN_ID", "").strip()
            or env.get("CONTAINER_APP_JOB_EXECUTION_NAME", "").strip()
            or uuid.uuid4().hex
        )
        if not _RUN_ID.match(run_id):  # el run_id forma parte de claves de blob
            raise ConfigError("INGEST_RUN_ID no es valido (usa letras, digitos, '.', '_' o '-')")

        return cls(
            storage_account_name=account,
            storage_endpoint_suffix=suffix,
            managed_identity_client_id=client_id,
            container_raw=containers["raw"],
            container_curated=containers["curated"],
            container_annotations=containers["annotations"],
            container_artifacts=containers["artifacts"],
            max_bytes_per_dataset=positive_int(
                "INGEST_MAX_BYTES_PER_DATASET", DEFAULT_MAX_BYTES_PER_DATASET
            ),
            max_file_bytes=positive_int("INGEST_MAX_FILE_BYTES", DEFAULT_MAX_FILE_BYTES),
            max_files=positive_int("INGEST_MAX_FILES", 200_000),
            max_image_pixels=positive_int("INGEST_MAX_IMAGE_PIXELS", 100_000_000),
            max_image_bytes=positive_int("INGEST_MAX_IMAGE_BYTES", 64 * 1024**2),
            allowed_domains=domains,
            catalog_path=env.get("INGEST_CATALOG_PATH", "data/catalog/datasets.yaml").strip(),
            mode=mode,
            dataset_id=env.get("INGEST_DATASET_ID", "").strip() or None,
            run_id=run_id,
            extract_archives=env.get("INGEST_EXTRACT_ARCHIVES", "true").strip().lower() in _TRUE,
            roboflow_api_key=env.get("ROBOFLOW_API_KEY", "").strip() or None,
            hf_token=env.get("HF_TOKEN", "").strip() or None,
        )
