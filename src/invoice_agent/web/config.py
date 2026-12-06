"""Configuracion de la aplicacion web leida de variables de entorno no sensibles.

`WebAppConfig` solo guarda identificadores y parametros publicos. Los secretos (p. ej.
`FOUNDRY_API_KEY`, `HF_TOKEN` o `TURNSTILE_SECRET`) nunca se copian aqui: solo se registra
*si* el servicio esta configurado, y `__repr__` no muestra ni siquiera el `client_id` de la
identidad administrada.
"""

from __future__ import annotations

import math
import os
import re
from collections.abc import Mapping
from dataclasses import dataclass

DEFAULT_PORT = 7860
DEFAULT_POLICY_THRESHOLD = 0.75
DEFAULT_HF_HUB_REPO = "prxhh/invoice-agent-trocr-catmus-es"
DEFAULT_E01_REVISION = "0f2679ecf7ab2322d4561b4d5f0798ebeecac91f"
DEFAULT_E00_MODEL_ID = "microsoft/trocr-base-handwritten"
# TrOCR-E02: E01 ajustado ademas sobre lineas de facturas en espanol (fijado por SHA).
DEFAULT_E02_HUB_REPO = "prxhh/invoice-agent-trocr-e02-invoices-es"
DEFAULT_E02_REVISION = "b41fe56d01558c5d4c087d76dce76c5e902dd9d4"
# Modelo HTR que relee las regiones dudosas en la Pestana 1.
HTR_MODELS = ("e02", "e01")
DEFAULT_HTR_MODEL = "e02"
# Dataset privado de facturas sinteticas (plantillas de prueba de la UI), fijado por SHA.
DEFAULT_DIFFUSION_DATASET_REPO = "prxhh/invoice-agent-diffusion-v1"
DEFAULT_DIFFUSION_DATASET_REVISION = "41372f5737d9edda4ee48d201c9576d559499adb"
# Proteccion anti-bot Turnstile y limite por IP para modo demo publica.
DEFAULT_TURNSTILE_SESSION_TTL_S = 7200
DEFAULT_DEMO_RATE_LIMIT_MAX = 12
DEFAULT_DEMO_RATE_LIMIT_WINDOW_S = 300

# Variables minimas para que `FoundryLLMClient` pueda construirse.
FOUNDRY_REQUIRED_VARS = ("FOUNDRY_ENDPOINT", "FOUNDRY_API_KEY", "FOUNDRY_DEPLOYMENT")

_SHA40_RE = re.compile(r"^[0-9a-f]{40}$")
_HF_REPO_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]*/[A-Za-z0-9][A-Za-z0-9_.-]*$")
_STORAGE_ACCOUNT_RE = re.compile(r"^[a-z0-9]{3,24}$")
_CONTAINER_RE = re.compile(r"^[a-z0-9](?:[a-z0-9]|-(?=[a-z0-9])){2,62}$")
_SITE_KEY_RE = re.compile(r"^[0-9A-Za-z_-]{8,128}$")
_HOST_RE = re.compile(r"^[a-z0-9](?:[a-z0-9.-]*[a-z0-9])?$")


class ConfigError(ValueError):
    """Configuracion invalida de la aplicacion web (mensaje sin valores sensibles)."""


def _get(env: Mapping[str, str], name: str) -> str:
    value = env.get(name)
    return value.strip() if isinstance(value, str) else ""


def _parse_port(raw: str) -> int:
    if not raw:
        return DEFAULT_PORT
    try:
        port = int(raw)
    except ValueError as exc:
        raise ConfigError("WEB_PORT debe ser un entero entre 1 y 65535") from exc
    if not 1 <= port <= 65535:
        raise ConfigError("WEB_PORT debe ser un entero entre 1 y 65535")
    return port


def _parse_threshold(raw: str) -> float:
    if not raw:
        return DEFAULT_POLICY_THRESHOLD
    try:
        value = float(raw)
    except ValueError as exc:
        raise ConfigError("POLICY_THRESHOLD debe ser un numero entre 0 y 1") from exc
    if not math.isfinite(value) or not 0.0 <= value <= 1.0:
        raise ConfigError("POLICY_THRESHOLD debe ser un numero entre 0 y 1")
    return value


def _parse_positive_int(
    name: str,
    raw: str,
    default: int,
    *,
    min_value: int = 1,
    max_value: int = 86400,
) -> int:
    if not raw:
        return default
    try:
        value = int(raw)
    except ValueError as exc:
        raise ConfigError(f"{name} debe ser un entero entre {min_value} y {max_value}") from exc
    if not min_value <= value <= max_value:
        raise ConfigError(f"{name} debe ser un entero entre {min_value} y {max_value}")
    return value


def _parse_hostnames(raw: str) -> tuple[str, ...]:
    if not raw:
        return ()
    hosts: list[str] = []
    for item in raw.split(","):
        host = item.strip().lower()
        if not host or ".." in host or not _HOST_RE.fullmatch(host):
            raise ConfigError("TURNSTILE_HOSTNAMES contiene un dominio invalido")
        hosts.append(host)
    return tuple(dict.fromkeys(hosts))


_TRUE_VALUES = frozenset({"1", "true", "yes", "si", "on"})
_FALSE_VALUES = frozenset({"0", "false", "no", "off"})


def _parse_bool(name: str, raw: str, default: bool) -> bool:
    if not raw:
        return default
    value = raw.lower()
    if value in _TRUE_VALUES:
        return True
    if value in _FALSE_VALUES:
        return False
    raise ConfigError(f"{name} debe ser true/false")


def _parse_sha(name: str, raw: str, *, required: bool) -> str | None:
    if not raw:
        if required:
            raise ConfigError(f"{name} es obligatorio (commit SHA de 40 hex)")
        return None
    if not _SHA40_RE.fullmatch(raw):
        raise ConfigError(f"{name} debe ser un commit SHA de 40 caracteres hex en minuscula")
    return raw


def _parse_repo(name: str, raw: str) -> str:
    if not _HF_REPO_RE.fullmatch(raw):
        raise ConfigError(f"{name} debe tener la forma '<usuario>/<repo>'")
    return raw


def _parse_htr_model(raw: str) -> str:
    value = (raw or DEFAULT_HTR_MODEL).lower()
    if value not in HTR_MODELS:
        raise ConfigError(f"DEFAULT_HTR_MODEL debe ser uno de {', '.join(HTR_MODELS)}")
    return value


@dataclass(frozen=True)
class WebAppConfig:
    """Parametros de la app web. Inmutable; construir con `WebAppConfig.from_env()`."""

    port: int = DEFAULT_PORT
    policy_threshold: float = DEFAULT_POLICY_THRESHOLD
    hf_hub_repo: str = DEFAULT_HF_HUB_REPO
    e01_revision: str = DEFAULT_E01_REVISION
    e00_model_id: str = DEFAULT_E00_MODEL_ID
    e00_revision: str | None = None
    e02_hub_repo: str = DEFAULT_E02_HUB_REPO
    e02_revision: str = DEFAULT_E02_REVISION
    default_htr_model: str = DEFAULT_HTR_MODEL
    storage_account_name: str | None = None
    annotations_container: str | None = None
    azure_client_id: str | None = None
    foundry_configured: bool = False
    foundry_deployment: str | None = None
    # Ruta VLM: el LLM recibe tambien la imagen de la pagina (solo si Foundry esta configurado).
    llm_vision: bool = True
    # Plantillas de prueba (split `test`) que se descargan perezosamente en runtime.
    diffusion_dataset_repo: str = DEFAULT_DIFFUSION_DATASET_REPO
    diffusion_dataset_revision: str = DEFAULT_DIFFUSION_DATASET_REVISION
    # Turnstile anti-bot y limite por IP para exposicion publica controlada.
    turnstile_site_key: str | None = None
    turnstile_configured: bool = False
    turnstile_hostnames: tuple[str, ...] = ()
    turnstile_session_ttl_s: int = DEFAULT_TURNSTILE_SESSION_TTL_S
    demo_rate_limit_max: int = DEFAULT_DEMO_RATE_LIMIT_MAX
    demo_rate_limit_window_s: int = DEFAULT_DEMO_RATE_LIMIT_WINDOW_S

    def __post_init__(self) -> None:
        # Revalida tambien los objetos construidos a mano (p. ej. en pruebas).
        _parse_port(str(self.port))
        _parse_threshold(str(self.policy_threshold))
        _parse_repo("HF_HUB_REPO", self.hf_hub_repo)
        _parse_repo("E00_MODEL_ID", self.e00_model_id)
        _parse_sha("E01_REVISION", self.e01_revision, required=True)
        _parse_sha("E00_REVISION", self.e00_revision or "", required=False)
        _parse_repo("E02_HUB_REPO", self.e02_hub_repo)
        _parse_sha("E02_REVISION", self.e02_revision, required=True)
        _parse_repo("DIFFUSION_DATASET_REPO", self.diffusion_dataset_repo)
        _parse_sha("DIFFUSION_DATASET_REVISION", self.diffusion_dataset_revision, required=True)
        if self.default_htr_model not in HTR_MODELS:
            raise ConfigError(f"DEFAULT_HTR_MODEL debe ser uno de {', '.join(HTR_MODELS)}")
        if self.storage_account_name and not _STORAGE_ACCOUNT_RE.fullmatch(
            self.storage_account_name
        ):
            raise ConfigError("AZURE_STORAGE_ACCOUNT_NAME no es un nombre de cuenta valido")
        if self.annotations_container and not _CONTAINER_RE.fullmatch(self.annotations_container):
            raise ConfigError("AZURE_STORAGE_CONTAINER_ANNOTATIONS no es un contenedor valido")
        _parse_positive_int(
            "TURNSTILE_SESSION_TTL_S",
            str(self.turnstile_session_ttl_s),
            DEFAULT_TURNSTILE_SESSION_TTL_S,
        )
        _parse_positive_int(
            "DEMO_RATE_LIMIT_MAX",
            str(self.demo_rate_limit_max),
            DEFAULT_DEMO_RATE_LIMIT_MAX,
            max_value=10000,
        )
        _parse_positive_int(
            "DEMO_RATE_LIMIT_WINDOW_S",
            str(self.demo_rate_limit_window_s),
            DEFAULT_DEMO_RATE_LIMIT_WINDOW_S,
        )
        if self.turnstile_site_key and not _SITE_KEY_RE.fullmatch(self.turnstile_site_key):
            raise ConfigError("TURNSTILE_SITE_KEY no tiene un formato valido")
        for host in self.turnstile_hostnames:
            if not host or ".." in host or not _HOST_RE.fullmatch(host):
                raise ConfigError("TURNSTILE_HOSTNAMES contiene un dominio invalido")
        if self.turnstile_configured and (
            not self.turnstile_site_key or not self.turnstile_hostnames
        ):
            raise ConfigError(
                "Turnstile requiere TURNSTILE_SITE_KEY, TURNSTILE_SECRET y TURNSTILE_HOSTNAMES"
            )

    @property
    def storage_enabled(self) -> bool:
        """True si hay cuenta y contenedor de anotaciones (si no, modo solo-local)."""
        return bool(self.storage_account_name and self.annotations_container)

    @property
    def storage_mode_label(self) -> str:
        if self.storage_enabled:
            return f"Azure Storage ({self.storage_account_name}/{self.annotations_container})"
        return "solo-local (Azure Storage no configurado: el JSON se descarga en el navegador)"

    @property
    def llm_mode_label(self) -> str:
        if self.foundry_configured:
            route = "LLM Foundry + visión" if self.llm_vision else "LLM Foundry (solo texto)"
            return f"{route} (deployment `{self.foundry_deployment}`)"
        return "Respaldo determinista (sin variables FOUNDRY_*)"

    @classmethod
    def from_env(cls, env: Mapping[str, str] | None = None) -> WebAppConfig:
        """Lee y valida la configuracion. Lanza `ConfigError` con mensajes sin secretos."""
        source: Mapping[str, str] = os.environ if env is None else env
        foundry_configured = all(_get(source, name) for name in FOUNDRY_REQUIRED_VARS)
        turnstile_site_key = _get(source, "TURNSTILE_SITE_KEY") or None
        turnstile_secret_present = bool(_get(source, "TURNSTILE_SECRET"))
        turnstile_hostnames = _parse_hostnames(_get(source, "TURNSTILE_HOSTNAMES"))
        turnstile_configured = False
        if turnstile_site_key is not None:
            if not turnstile_secret_present:
                raise ConfigError(
                    "TURNSTILE_SECRET es obligatorio cuando TURNSTILE_SITE_KEY esta definido"
                )
            if not turnstile_hostnames:
                raise ConfigError(
                    "TURNSTILE_HOSTNAMES es obligatorio cuando TURNSTILE_SITE_KEY esta definido"
                )
            turnstile_configured = True
        return cls(
            port=_parse_port(_get(source, "WEB_PORT")),
            policy_threshold=_parse_threshold(_get(source, "POLICY_THRESHOLD")),
            hf_hub_repo=_parse_repo(
                "HF_HUB_REPO", _get(source, "HF_HUB_REPO") or DEFAULT_HF_HUB_REPO
            ),
            e01_revision=_parse_sha(
                "E01_REVISION",
                _get(source, "E01_REVISION") or DEFAULT_E01_REVISION,
                required=True,
            )
            or DEFAULT_E01_REVISION,
            e00_model_id=_parse_repo(
                "E00_MODEL_ID", _get(source, "E00_MODEL_ID") or DEFAULT_E00_MODEL_ID
            ),
            e00_revision=_parse_sha("E00_REVISION", _get(source, "E00_REVISION"), required=False),
            e02_hub_repo=_parse_repo(
                "E02_HUB_REPO", _get(source, "E02_HUB_REPO") or DEFAULT_E02_HUB_REPO
            ),
            e02_revision=_parse_sha(
                "E02_REVISION",
                _get(source, "E02_REVISION") or DEFAULT_E02_REVISION,
                required=True,
            )
            or DEFAULT_E02_REVISION,
            default_htr_model=_parse_htr_model(_get(source, "DEFAULT_HTR_MODEL")),
            storage_account_name=_get(source, "AZURE_STORAGE_ACCOUNT_NAME") or None,
            annotations_container=_get(source, "AZURE_STORAGE_CONTAINER_ANNOTATIONS") or None,
            azure_client_id=_get(source, "AZURE_CLIENT_ID") or None,
            foundry_configured=foundry_configured,
            foundry_deployment=(
                _get(source, "FOUNDRY_DEPLOYMENT") or None if foundry_configured else None
            ),
            llm_vision=_parse_bool("LLM_VISION", _get(source, "LLM_VISION"), default=True),
            diffusion_dataset_repo=_parse_repo(
                "DIFFUSION_DATASET_REPO",
                _get(source, "DIFFUSION_DATASET_REPO") or DEFAULT_DIFFUSION_DATASET_REPO,
            ),
            diffusion_dataset_revision=_parse_sha(
                "DIFFUSION_DATASET_REVISION",
                _get(source, "DIFFUSION_DATASET_REVISION") or DEFAULT_DIFFUSION_DATASET_REVISION,
                required=True,
            )
            or DEFAULT_DIFFUSION_DATASET_REVISION,
            turnstile_site_key=turnstile_site_key,
            turnstile_configured=turnstile_configured,
            turnstile_hostnames=turnstile_hostnames,
            turnstile_session_ttl_s=_parse_positive_int(
                "TURNSTILE_SESSION_TTL_S",
                _get(source, "TURNSTILE_SESSION_TTL_S"),
                DEFAULT_TURNSTILE_SESSION_TTL_S,
            ),
            demo_rate_limit_max=_parse_positive_int(
                "DEMO_RATE_LIMIT_MAX",
                _get(source, "DEMO_RATE_LIMIT_MAX"),
                DEFAULT_DEMO_RATE_LIMIT_MAX,
                max_value=10000,
            ),
            demo_rate_limit_window_s=_parse_positive_int(
                "DEMO_RATE_LIMIT_WINDOW_S",
                _get(source, "DEMO_RATE_LIMIT_WINDOW_S"),
                DEFAULT_DEMO_RATE_LIMIT_WINDOW_S,
            ),
        )

    def __repr__(self) -> str:
        # Sin client_id (GUID de la identidad) ni ningun valor FOUNDRY_*/HF_*/TURNSTILE_* sensible.
        return (
            "WebAppConfig("
            f"port={self.port!r}, policy_threshold={self.policy_threshold!r}, "
            f"hf_hub_repo={self.hf_hub_repo!r}, e01_revision={self.e01_revision!r}, "
            f"e00_model_id={self.e00_model_id!r}, e00_revision={self.e00_revision!r}, "
            f"e02_hub_repo={self.e02_hub_repo!r}, e02_revision={self.e02_revision!r}, "
            f"default_htr_model={self.default_htr_model!r}, "
            f"storage_enabled={self.storage_enabled!r}, "
            f"azure_client_id={'<set>' if self.azure_client_id else None!r}, "
            f"foundry_configured={self.foundry_configured!r}, llm_vision={self.llm_vision!r}, "
            f"diffusion_dataset_repo={self.diffusion_dataset_repo!r}, "
            f"diffusion_dataset_revision={self.diffusion_dataset_revision!r}, "
            f"turnstile_configured={self.turnstile_configured!r})"
        )

    __str__ = __repr__


__all__ = [
    "DEFAULT_DEMO_RATE_LIMIT_MAX",
    "DEFAULT_DEMO_RATE_LIMIT_WINDOW_S",
    "DEFAULT_DIFFUSION_DATASET_REPO",
    "DEFAULT_DIFFUSION_DATASET_REVISION",
    "DEFAULT_E00_MODEL_ID",
    "DEFAULT_E01_REVISION",
    "DEFAULT_E02_HUB_REPO",
    "DEFAULT_E02_REVISION",
    "DEFAULT_HF_HUB_REPO",
    "DEFAULT_HTR_MODEL",
    "DEFAULT_POLICY_THRESHOLD",
    "DEFAULT_PORT",
    "DEFAULT_TURNSTILE_SESSION_TTL_S",
    "FOUNDRY_REQUIRED_VARS",
    "HTR_MODELS",
    "ConfigError",
    "WebAppConfig",
]
