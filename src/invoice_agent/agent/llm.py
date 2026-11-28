"""Cliente LLM inyectable y adaptador seguro para Azure AI Foundry."""

from __future__ import annotations

import json
import math
import os
import re
import warnings
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Protocol, runtime_checkable

# gpt-5-mini con tool-calling y prompts largos supera con frecuencia 30 s por turno.
DEFAULT_TIMEOUT_S = 90.0
DEFAULT_API_VERSION = "2024-10-21"
DEFAULT_REASONING_EFFORT = "low"
REASONING_EFFORT_VALUES = ("minimal", "low", "medium", "high")
# Endpoints Foundry/Azure OpenAI v1 (`https://<recurso>.openai.azure.com/openai/v1/`): cliente
# `OpenAI(base_url=...)` sin api-version. El resto usa `AzureOpenAI` con api-version.
_V1_PATH_MARKER = "/openai/v1"
# Familias de razonamiento: responden HTTP 400 si se envia `temperature` y son las unicas
# que aceptan `reasoning_effort`.
_REASONING_MODEL_PREFIXES = ("gpt-5", "o1", "o3", "o4")

_SENSITIVE_KEY_NAMES = frozenset(
    {
        "api_key",
        "apikey",
        "authorization",
        "bearer",
        "token",
        "hf_token",
        "foundry_api_key",
        "secret",
        "password",
        "passwd",
        "access_token",
        "client_secret",
        "x-api-key",
    }
)
_ENV_SECRET_NAMES = ("FOUNDRY_API_KEY", "HF_TOKEN", "ROBOFLOW_API_KEY")
_BEARER_RE = re.compile(r"(?i)(bearer\s+)[^\s\"',;]+")
_API_KEY_HEADER_RE = re.compile(r"(?i)((?:api[-_]?key|authorization)\s*[:=]\s*)[^\s\"',;]+")


@dataclass(frozen=True)
class ToolCall:
    """Llamada a herramienta emitida por un modelo LLM."""

    id: str
    name: str
    arguments: dict[str, Any]


@dataclass(frozen=True)
class LLMResponse:
    """Respuesta normalizada de una invocacion `LLMClient.chat`."""

    content: str | None = None
    tool_calls: tuple[ToolCall, ...] = ()
    finish_reason: str | None = None
    # Tokens reportados por el proveedor: {"prompt_tokens": int, "completion_tokens": int}.
    usage: Mapping[str, int] | None = None


@runtime_checkable
class LLMClient(Protocol):
    """Protocolo minimo inyectable para pruebas offline y ejecucion en Foundry."""

    def chat(
        self,
        messages: Sequence[Mapping[str, Any]],
        tools: Sequence[Mapping[str, Any]] | None = None,
    ) -> LLMResponse:
        """Ejecuta un turno de chat con soporte opcional de tool-calling."""
        ...


def _collect_secret_literals(extra_secrets: Sequence[str]) -> list[str]:
    literals: list[str] = []
    for env_name in _ENV_SECRET_NAMES:
        val = os.environ.get(env_name, "").strip()
        if len(val) >= 4:
            literals.append(val)
    for item in extra_secrets:
        if isinstance(item, str) and len(item.strip()) >= 4:
            literals.append(item.strip())
    return literals


def _redact_text(text: str, secret_literals: Sequence[str]) -> str:
    cleaned = _BEARER_RE.sub(r"\1[REDACTED]", text)
    cleaned = _API_KEY_HEADER_RE.sub(r"\1[REDACTED]", cleaned)
    for literal in secret_literals:
        if literal in cleaned:
            cleaned = cleaned.replace(literal, "[REDACTED]")
    return cleaned


def sanitize_for_trace(value: Any, *, secrets: Sequence[str] = ()) -> Any:
    """Elimina bytes de imagen y redacta credenciales/headers antes de registrar trazas."""
    secret_literals = _collect_secret_literals(secrets)

    def _walk(item: Any) -> Any:
        if isinstance(item, (bytes, bytearray, memoryview)):
            return f"<bytes:{len(item)} omitted>"
        if isinstance(item, str):
            return _redact_text(item, secret_literals)
        if isinstance(item, Mapping):
            sanitized: dict[str, Any] = {}
            for key, val in item.items():
                key_str = str(key)
                if key_str.lower() in _SENSITIVE_KEY_NAMES:
                    sanitized[key_str] = "[REDACTED]"
                else:
                    sanitized[key_str] = _walk(val)
            return sanitized
        if isinstance(item, (list, tuple)):
            return [_walk(elem) for elem in item]
        if isinstance(item, (int, float, bool)) or item is None:
            return item
        return _redact_text(repr(item), secret_literals)

    return _walk(value)


class FoundryLLMClient:
    """Cliente Azure AI Foundry compatible con OpenAI Chat Completions + Tools.

    Lee configuracion y credenciales exclusivamente desde variables de entorno.

    - Endpoint con `/openai/v1` -> `openai.OpenAI(base_url=...)`; otro -> `openai.AzureOpenAI`.
    - `temperature=None` (por defecto) no envia el parametro. En deployments `gpt-5*`, `o1*`,
      `o3*` y `o4*` nunca se envia (esos modelos responden HTTP 400) y se emite un aviso.
    - `max_completion_tokens`, si se indica, se envia con ese nombre (nunca `max_tokens`).
    - `reasoning_effort` (por defecto `"low"`) solo se envia a deployments de razonamiento;
      `None` lo omite siempre.
    """

    def __init__(
        self,
        *,
        timeout_s: float = DEFAULT_TIMEOUT_S,
        temperature: float | None = None,
        max_completion_tokens: int | None = None,
        reasoning_effort: str | None = DEFAULT_REASONING_EFFORT,
        env: Mapping[str, str] | None = None,
    ) -> None:
        if timeout_s <= 0 or not math.isfinite(timeout_s):
            raise ValueError("timeout_s debe ser mayor que cero")
        if reasoning_effort is not None and reasoning_effort not in REASONING_EFFORT_VALUES:
            raise ValueError(
                f"reasoning_effort debe ser uno de {REASONING_EFFORT_VALUES} o None, "
                f"no {reasoning_effort!r}"
            )
        if temperature is not None and (
            isinstance(temperature, bool) or not math.isfinite(float(temperature))
        ):
            raise ValueError("temperature debe ser un numero finito o None")
        if max_completion_tokens is not None and (
            isinstance(max_completion_tokens, bool)
            or not isinstance(max_completion_tokens, int)
            or max_completion_tokens <= 0
        ):
            raise ValueError("max_completion_tokens debe ser un entero > 0 o None")

        source = os.environ if env is None else env
        endpoint = source.get("FOUNDRY_ENDPOINT", "").strip()
        api_key = source.get("FOUNDRY_API_KEY", "").strip()
        deployment = source.get("FOUNDRY_DEPLOYMENT", "").strip()
        api_version = source.get("FOUNDRY_API_VERSION", "").strip() or DEFAULT_API_VERSION

        if not endpoint:
            raise ValueError("falta la variable de entorno FOUNDRY_ENDPOINT")
        if not endpoint.startswith("https://"):
            raise ValueError("FOUNDRY_ENDPOINT debe usar esquema https://")
        if not api_key:
            raise ValueError("falta la variable de entorno FOUNDRY_API_KEY")
        if not deployment:
            raise ValueError("falta la variable de entorno FOUNDRY_DEPLOYMENT")

        self.endpoint = endpoint
        self.deployment = deployment
        self.api_version = api_version
        self.timeout_s = float(timeout_s)
        self.temperature = None if temperature is None else float(temperature)
        self.max_completion_tokens = max_completion_tokens
        self.reasoning_effort = reasoning_effort
        self.uses_v1_endpoint = _V1_PATH_MARKER in endpoint.lower()
        if self.temperature is not None and self._rejects_temperature():
            warnings.warn(
                f"el deployment {deployment!r} no admite `temperature`; se omitira",
                UserWarning,
                stacklevel=2,
            )
        self._api_key = api_key
        self._client: Any = None

    def _is_reasoning_deployment(self) -> bool:
        return self.deployment.lower().startswith(_REASONING_MODEL_PREFIXES)

    def _rejects_temperature(self) -> bool:
        return self._is_reasoning_deployment()

    def __repr__(self) -> str:
        return (
            f"FoundryLLMClient(endpoint={self.endpoint!r}, "
            f"deployment={self.deployment!r}, api_version={self.api_version!r}, "
            f"timeout_s={self.timeout_s!r}, reasoning_effort={self.reasoning_effort!r})"
        )

    def _ensure_client(self) -> Any:
        if self._client is None:
            try:
                import openai
            except ImportError as exc:
                raise RuntimeError(
                    "el paquete `openai` es requerido para FoundryLLMClient (extra `agent`)"
                ) from exc
            if self.uses_v1_endpoint:
                self._client = openai.OpenAI(
                    base_url=self.endpoint,
                    api_key=self._api_key,
                    timeout=self.timeout_s,
                    max_retries=0,
                )
            else:
                self._client = openai.AzureOpenAI(
                    azure_endpoint=self.endpoint,
                    api_key=self._api_key,
                    api_version=self.api_version,
                    timeout=self.timeout_s,
                    max_retries=0,
                )
        return self._client

    def chat(
        self,
        messages: Sequence[Mapping[str, Any]],
        tools: Sequence[Mapping[str, Any]] | None = None,
    ) -> LLMResponse:
        """Envia mensajes a Azure AI Foundry y normaliza la respuesta."""
        client = self._ensure_client()
        kwargs: dict[str, Any] = {
            "model": self.deployment,
            "messages": [dict(msg) for msg in messages],
            "timeout": self.timeout_s,
        }
        if self.temperature is not None and not self._rejects_temperature():
            kwargs["temperature"] = self.temperature
        if self.max_completion_tokens is not None:
            kwargs["max_completion_tokens"] = self.max_completion_tokens
        if self.reasoning_effort is not None and self._is_reasoning_deployment():
            kwargs["reasoning_effort"] = self.reasoning_effort
        if tools:
            kwargs["tools"] = [dict(tool) for tool in tools]

        try:
            completion = client.chat.completions.create(**kwargs)
        except Exception as exc:
            safe_msg = sanitize_for_trace(
                f"Error en FoundryLLMClient ({type(exc).__name__}): {exc}",
                secrets=[self._api_key],
            )
            raise RuntimeError(str(safe_msg)) from None

        choice = completion.choices[0]
        message = choice.message
        raw_calls = getattr(message, "tool_calls", None) or []
        parsed_calls: list[ToolCall] = []
        for call in raw_calls:
            raw_args = getattr(call.function, "arguments", "{}")
            if isinstance(raw_args, str):
                args_dict = json.loads(raw_args) if raw_args.strip() else {}
            elif isinstance(raw_args, Mapping):
                args_dict = dict(raw_args)
            else:
                args_dict = {}
            parsed_calls.append(
                ToolCall(
                    id=str(getattr(call, "id", "")),
                    name=str(call.function.name),
                    arguments=args_dict,
                )
            )

        return LLMResponse(
            content=getattr(message, "content", None),
            tool_calls=tuple(parsed_calls),
            finish_reason=getattr(choice, "finish_reason", None),
            usage=_extract_usage(getattr(completion, "usage", None)),
        )


def _extract_usage(raw: Any) -> dict[str, int] | None:
    """Normaliza `completion.usage` (objeto del SDK o dict) a enteros; None si no viene."""
    if raw is None:
        return None
    usage: dict[str, int] = {}
    for key in ("prompt_tokens", "completion_tokens"):
        value = raw.get(key) if isinstance(raw, Mapping) else getattr(raw, key, None)
        if isinstance(value, int) and not isinstance(value, bool) and value >= 0:
            usage[key] = value
    return usage or None
