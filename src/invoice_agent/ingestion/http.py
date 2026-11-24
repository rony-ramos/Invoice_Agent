"""Cliente HTTPS seguro: allowlist de dominios, TLS estricto y redirecciones controladas.

Cada salto de una redireccion se revalida contra la allowlist (defensa contra
SSRF/redirecciones a hosts internos). El token de autorizacion solo se envia a
los hosts explicitamente permitidos para recibirlo; nunca va en la URL.
"""

from __future__ import annotations

import ipaddress
import socket
from collections.abc import Callable, Iterable, Iterator
from typing import Any, Protocol
from urllib.parse import urljoin, urlsplit

from invoice_agent.ingestion.errors import SecurityError, SourceError
from invoice_agent.ingestion.security import DomainAllowlist, redact_url

USER_AGENT = "invoice-agent-ingest/0.1"
_REDIRECT_STATUSES = frozenset({301, 302, 303, 307, 308})

Resolver = Callable[[str], Iterable[str]]


class _Response(Protocol):
    status_code: int
    headers: Any

    def iter_content(self, chunk_size: int) -> Iterator[bytes]: ...

    def close(self) -> None: ...


def default_resolver(host: str) -> list[str]:
    infos = socket.getaddrinfo(host, 443, type=socket.SOCK_STREAM)
    return [str(info[4][0]) for info in infos]


class SafeHttpClient:
    """GET en streaming con verificacion TLS (`verify=True`) y allowlist."""

    def __init__(
        self,
        allowlist: DomainAllowlist,
        *,
        session: Any | None = None,
        max_redirects: int = 5,
        timeout: tuple[float, float] = (10.0, 60.0),
        resolver: Resolver | None = None,
    ) -> None:
        self._allowlist = allowlist
        self._session = session
        self._max_redirects = max_redirects
        self._timeout = timeout
        self._resolver = resolver or default_resolver

    def _get_session(self) -> Any:
        if self._session is None:
            import requests  # noqa: PLC0415 - import diferido: solo se necesita al descargar

            self._session = requests.Session()
            self._session.trust_env = False  # ignora proxies/CA del entorno
        return self._session

    def _assert_public_host(self, host: str) -> None:
        """Rechaza hosts que resuelven a direcciones no publicas (loopback, metadata, privadas)."""
        try:
            addresses = list(self._resolver(host))
        except OSError as exc:
            raise SecurityError("no se pudo resolver el host") from exc
        if not addresses:
            raise SecurityError("el host no resuelve a ninguna direccion")
        for address in addresses:
            if not ipaddress.ip_address(address).is_global:
                raise SecurityError("el host resuelve a una direccion no publica")

    def open(
        self,
        url: str,
        *,
        bearer_token: str | None = None,
        token_hosts: frozenset[str] = frozenset(),
        accept: str | None = None,
    ) -> _Response:
        """Abre `url` en streaming. El llamador debe cerrar la respuesta."""
        session = self._get_session()
        current = url
        for _hop in range(self._max_redirects + 1):
            self._allowlist.check_url(current)
            host = urlsplit(current).hostname or ""
            self._assert_public_host(host)
            headers = {"User-Agent": USER_AGENT, "Accept-Encoding": "identity"}
            if accept:
                headers["Accept"] = accept
            if bearer_token and host.lower() in token_hosts:
                headers["Authorization"] = f"Bearer {bearer_token}"
            response = session.get(
                current,
                headers=headers,
                stream=True,
                timeout=self._timeout,
                allow_redirects=False,
                verify=True,
            )
            if response.status_code in _REDIRECT_STATUSES:
                location = response.headers.get("Location")
                response.close()
                if not location:
                    raise SourceError("redireccion sin cabecera Location")
                current = urljoin(current, location)
                continue
            if response.status_code != 200:
                status = response.status_code
                response.close()
                raise SourceError(f"HTTP {status} desde {redact_url(current)}")
            return response
        raise SourceError("demasiadas redirecciones")

    def get_json(
        self,
        url: str,
        *,
        bearer_token: str | None = None,
        token_hosts: frozenset[str] = frozenset(),
        max_bytes: int = 8 * 1024 * 1024,
    ) -> Any:
        import json  # noqa: PLC0415

        response = self.open(
            url, bearer_token=bearer_token, token_hosts=token_hosts, accept="application/json"
        )
        try:
            body = bytearray()
            for chunk in response.iter_content(64 * 1024):
                body.extend(chunk)
                if len(body) > max_bytes:
                    raise SourceError("respuesta JSON demasiado grande")
        finally:
            response.close()
        try:
            return json.loads(bytes(body))
        except ValueError as exc:
            raise SourceError("respuesta no es JSON valido") from exc
