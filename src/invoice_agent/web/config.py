"""Configuracion de la aplicacion web leida de variables de entorno no sensibles.

`WebAppConfig` solo guarda identificadores y parametros publicos. Los secretos (p. ej.
`FOUNDRY_API_KEY` o `HF_TOKEN`) nunca se copian aqui: solo se registra *si* el LLM esta
configurado, y `__repr__` no muestra ni siquiera el `client_id` de la identidad administrada.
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

# Variables minimas para que `FoundryLLMClient` pueda construirse.
FOUNDRY_REQUIRED_VARS = ("FOUNDRY_ENDPOINT", "FOUNDRY_API_KEY", "FOUNDRY_DEPLOYMENT")

_SHA40_RE = re.compile(r"^[0-9a-f]{40}$")
_HF_REPO_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]*/[A-Za-z0-9][A-Za-z0-9_.-]*$")
_STORAGE_ACCOUNT_RE = re.compile(r"^[a-z0-9]{3,24}$")
_CONTAINER_RE = re.compile(r"^[a-z0-9](?:[a-z0-9]|-(?=[a-z0-9])){2,62}$")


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


@dataclass(frozen=True)
class WebAppConfig:
    """Parametros de la app web. Inmutable; construir con `WebAppConfig.from_env()`."""

    port: int = DEFAULT_PORT
    policy_threshold: float = DEFAULT_POLICY_THRESHOLD
    hf_hub_repo: str = DEFAULT_HF_HUB_REPO
    e01_revision: str = DEFAULT_E01_REVISION
    e00_model_id: str = DEFAULT_E00_MODEL_ID
    e00_revision: str | None = None
    storage_account_name: str | None = None
    annotations_container: str | None = None
    azure_client_id: str | None = None
    foundry_configured: bool = False
    foundry_deployment: str | None = None
    # Ruta VLM: el LLM recibe tambien la imagen de la pagina (solo si Foundry esta configurado).
    llm_vision: bool = True

    def __post_init__(self) -> None:
        # Revalida tambien los objetos construidos a mano (p. ej. en pruebas).
        _parse_port(str(self.port))
        _parse_threshold(str(self.policy_threshold))
        _parse_repo("HF_HUB_REPO", self.hf_hub_repo)
        _parse_repo("E00_MODEL_ID", self.e00_model_id)
        _parse_sha("E01_REVISION", self.e01_revision, required=True)
        _parse_sha("E00_REVISION", self.e00_revision or "", required=False)
        if self.storage_account_name and not _STORAGE_ACCOUNT_RE.fullmatch(
            self.storage_account_name
        ):
            raise ConfigError("AZURE_STORAGE_ACCOUNT_NAME no es un nombre de cuenta valido")
        if self.annotations_container and not _CONTAINER_RE.fullmatch(self.annotations_container):
            raise ConfigError("AZURE_STORAGE_CONTAINER_ANNOTATIONS no es un contenedor valido")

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
            storage_account_name=_get(source, "AZURE_STORAGE_ACCOUNT_NAME") or None,
            annotations_container=_get(source, "AZURE_STORAGE_CONTAINER_ANNOTATIONS") or None,
            azure_client_id=_get(source, "AZURE_CLIENT_ID") or None,
            foundry_configured=foundry_configured,
            foundry_deployment=(
                _get(source, "FOUNDRY_DEPLOYMENT") or None if foundry_configured else None
            ),
            llm_vision=_parse_bool("LLM_VISION", _get(source, "LLM_VISION"), default=True),
        )

    def __repr__(self) -> str:
        # Sin client_id (GUID de la identidad) ni ningun valor FOUNDRY_*/HF_* sensible.
        return (
            "WebAppConfig("
            f"port={self.port!r}, policy_threshold={self.policy_threshold!r}, "
            f"hf_hub_repo={self.hf_hub_repo!r}, e01_revision={self.e01_revision!r}, "
            f"e00_model_id={self.e00_model_id!r}, e00_revision={self.e00_revision!r}, "
            f"storage_enabled={self.storage_enabled!r}, "
            f"azure_client_id={'<set>' if self.azure_client_id else None!r}, "
            f"foundry_configured={self.foundry_configured!r}, llm_vision={self.llm_vision!r})"
        )

    __str__ = __repr__


__all__ = [
    "DEFAULT_E00_MODEL_ID",
    "DEFAULT_E01_REVISION",
    "DEFAULT_HF_HUB_REPO",
    "DEFAULT_POLICY_THRESHOLD",
    "DEFAULT_PORT",
    "FOUNDRY_REQUIRED_VARS",
    "ConfigError",
    "WebAppConfig",
]
