"""Puerta anti-bot con Cloudflare Turnstile y limite de peticiones por IP (ASGI puro).

Protege la demo web publica sin depender de `BaseHTTPMiddleware` (incompatibilidad conocida
con los streams SSE de Gradio). Valida el token del widget contra el endpoint oficial
`/siteverify` de Cloudflare comprobando `success`, `action` y `hostname`, emite una cookie
de sesion firmada con HMAC-SHA256 y limita los POST de inferencia por IP en ventana deslizante.
"""

from __future__ import annotations

import asyncio
import hashlib
import hmac
import html
import http.cookies
import json
import logging
import math
import os
import secrets
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from collections import deque
from collections.abc import Callable, Mapping, Sequence
from typing import Any

from invoice_agent.web.config import WebAppConfig

logger = logging.getLogger(__name__)

TURNSTILE_SITEVERIFY_URL = "https://challenges.cloudflare.com/turnstile/v0/siteverify"
TURNSTILE_ACTION = "demo_access"
SESSION_COOKIE_NAME = "ia_turnstile_session"
MAX_TOKEN_LENGTH = 2048
MAX_VERIFY_BODY_BYTES = 16_384
SITEVERIFY_TIMEOUT_S = 10.0
VERIFY_RATE_LIMIT_MAX = 15
VERIFY_RATE_LIMIT_WINDOW_S = 60
MAX_RATE_LIMITER_KEYS = 4096
BYPASS_PATHS = frozenset({"/healthz", "/verify"})
INFERENCE_PATH_PREFIXES = (
    "/gradio_api/queue/join",
    "/gradio_api/call/",
    "/run/",
    "/api/predict",
)


class SlidingWindowRateLimiter:
    """Limitador por clave en ventana deslizante, seguro entre hilos y acotado en memoria."""

    def __init__(
        self,
        max_requests: int,
        window_s: int,
        *,
        clock: Callable[[], float] | None = None,
        max_keys: int = MAX_RATE_LIMITER_KEYS,
    ) -> None:
        if max_requests < 1:
            raise ValueError("max_requests debe ser >= 1")
        if window_s < 1:
            raise ValueError("window_s debe ser >= 1")
        self.max_requests = max_requests
        self.window_s = float(window_s)
        self._clock = clock or time.time
        self._max_keys = max(1, max_keys)
        self._lock = threading.Lock()
        self._hits: dict[str, deque[float]] = {}

    def _evict_expired_keys(self, cutoff: float) -> None:
        stale = [k for k, q in self._hits.items() if not q or q[-1] <= cutoff]
        for k in stale:
            del self._hits[k]
        while len(self._hits) >= self._max_keys:
            oldest_key = min(self._hits, key=lambda k: self._hits[k][-1])
            del self._hits[oldest_key]

    def allow(self, key: str) -> tuple[bool, int]:
        """Devuelve `(permitido, retry_after_s)` para `key`."""
        now = float(self._clock())
        cutoff = now - self.window_s
        clean_key = (key or "unknown").strip() or "unknown"
        with self._lock:
            q = self._hits.get(clean_key)
            if q is None:
                if len(self._hits) >= self._max_keys:
                    self._evict_expired_keys(cutoff)
                q = deque()
                self._hits[clean_key] = q
            while q and q[0] <= cutoff:
                q.popleft()
            if len(q) >= self.max_requests:
                retry_after = max(1, math.ceil((q[0] + self.window_s) - now))
                return False, retry_after
            q.append(now)
            return True, 0


def _derive_signing_key(secret: str) -> bytes:
    return hashlib.sha256(b"invoice-agent-turnstile-v1:" + secret.encode("utf-8")).digest()


def sign_session_cookie(secret: str, *, ttl_s: int, now: float | None = None) -> str:
    """Emite `<exp_unix>.<nonce_hex>.<hmac_hex>` firmado con `secret`."""
    if not secret:
        raise ValueError("secret no puede estar vacio")
    issued_at = int(time.time() if now is None else now)
    exp = issued_at + max(1, int(ttl_s))
    nonce = secrets.token_hex(12)
    payload = f"{exp}.{nonce}"
    sig = hmac.new(_derive_signing_key(secret), payload.encode("ascii"), hashlib.sha256).hexdigest()
    return f"{payload}.{sig}"


def verify_session_cookie(cookie_value: str, secret: str, *, now: float | None = None) -> bool:
    """Verifica firma HMAC y expiracion de una cookie emitida por `sign_session_cookie`."""
    if not cookie_value or not secret:
        return False
    parts = cookie_value.strip().split(".")
    if len(parts) != 3:
        return False
    exp_raw, nonce, sig = parts
    if not exp_raw.isdigit() or not nonce or len(sig) != 64:
        return False
    payload = f"{exp_raw}.{nonce}"
    expected_sig = hmac.new(
        _derive_signing_key(secret), payload.encode("ascii"), hashlib.sha256
    ).hexdigest()
    if not hmac.compare_digest(sig, expected_sig):
        return False
    current = time.time() if now is None else now
    return int(exp_raw) > current


def extract_client_ip(headers: Mapping[str, str], client_host: str | None) -> str:
    """Resuelve la IP de cliente desde cabeceras de proxy con respaldo seguro."""
    cf_ip = (headers.get("cf-connecting-ip") or "").strip()
    if cf_ip:
        return cf_ip
    xff = (headers.get("x-forwarded-for") or "").strip()
    if xff:
        first = xff.split(",")[0].strip()
        if first:
            return first
    if client_host and client_host.strip():
        return client_host.strip()
    return "unknown"


def _default_siteverify_post(url: str, form_data: Mapping[str, str], timeout_s: float) -> bytes:
    if not url.startswith("https://"):
        raise ValueError("siteverify requiere HTTPS")
    encoded = urllib.parse.urlencode(dict(form_data)).encode("utf-8")
    req = urllib.request.Request(  # noqa: S310 (URL HTTPS fija validada arriba)
        url,
        data=encoded,
        method="POST",
        headers={"Content-Type": "application/x-www-form-urlencoded"},
    )
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:  # noqa: S310
        status = getattr(resp, "status", 200)
        if status != 200:
            raise OSError(f"HTTP {status} desde siteverify")
        return resp.read()


def verify_turnstile_token(
    token: str,
    *,
    secret: str,
    expected_hostnames: Sequence[str],
    expected_action: str = TURNSTILE_ACTION,
    remote_ip: str | None = None,
    http_post: Callable[[str, Mapping[str, str], float], bytes] | None = None,
) -> bool:
    """Valida el token en Cloudflare Siteverify; falla cerrado ante cualquier anomalia."""
    if not isinstance(token, str):
        return False
    clean_token = token.strip()
    if not clean_token or len(clean_token) > MAX_TOKEN_LENGTH or not secret:
        return False
    allowed_hosts = {h.strip().lower() for h in expected_hostnames if h and h.strip()}
    if not allowed_hosts:
        return False

    form: dict[str, str] = {"secret": secret, "response": clean_token}
    if remote_ip and remote_ip != "unknown":
        form["remoteip"] = remote_ip

    poster = http_post or _default_siteverify_post
    try:
        raw = poster(TURNSTILE_SITEVERIFY_URL, form, SITEVERIFY_TIMEOUT_S)
        payload = json.loads(raw.decode("utf-8"))
    except (OSError, urllib.error.URLError, ValueError, TypeError) as exc:
        logger.warning("Fallo al consultar Turnstile siteverify (%s)", type(exc).__name__)
        return False

    if not isinstance(payload, Mapping):
        return False
    if payload.get("success") is not True:
        return False
    if payload.get("action") != expected_action:
        return False
    hostname = str(payload.get("hostname") or "").strip().lower()
    return hostname in allowed_hosts


def render_verify_page(site_key: str, *, error: str | None = None) -> str:
    """Renderiza una pagina ligera de verificacion Cloudflare Turnstile."""
    escaped_key = html.escape(site_key, quote=True)
    escaped_action = html.escape(TURNSTILE_ACTION, quote=True)
    error_html = f'<div class="err" role="alert">{html.escape(error)}</div>' if error else ""
    return f"""<!doctype html>
<html lang="es">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>Verificación · Invoice Agent Demo</title>
  <script src="https://challenges.cloudflare.com/turnstile/v0/api.js" async defer></script>
  <style>
    :root {{ color-scheme: dark; }}
    body {{
      margin: 0; min-height: 100vh; display: grid; place-items: center; padding: 24px;
      background: #0b1020; color: #e2e8f0;
      font-family: system-ui, -apple-system, Segoe UI, Roboto, sans-serif;
    }}
    .card {{
      width: 100%; max-width: 460px; padding: 28px; border-radius: 16px;
      background: #121a30; border: 1px solid #263354;
      box-shadow: 0 20px 50px rgba(0, 0, 0, 0.45);
    }}
    h1 {{ margin: 0 0 8px; font-size: 1.35rem; color: #f8fafc; }}
    p {{ margin: 0 0 16px; line-height: 1.5; color: #cbd5e1; font-size: 0.95rem; }}
    .note {{
      padding: 10px 12px; border-radius: 10px; background: #0f172a;
      border: 1px solid #1e293b; color: #94a3b8; font-size: 0.85rem; margin-bottom: 18px;
    }}
    .err {{
      padding: 10px 12px; border-radius: 10px; background: #3f1520;
      border: 1px solid #be123c; color: #fecdd3; font-size: 0.9rem; margin-bottom: 16px;
    }}
    .widget-wrap {{ margin: 16px 0 20px; min-height: 68px; }}
    button {{
      width: 100%; padding: 12px 16px; border: 0; border-radius: 10px; cursor: pointer;
      background: #3b82f6; color: #fff; font-weight: 600; font-size: 0.98rem;
    }}
    button:hover {{ background: #2563eb; }}
  </style>
</head>
<body>
  <main class="card">
    <h1>Invoice Agent · Demo pública</h1>
    <p>
      Completa la verificación anti-bot de Cloudflare para acceder a la extracción híbrida de
      facturas (<strong>RapidOCR + TrOCR-E02 + Foundry gpt-5-mini</strong>).
    </p>
    <div class="note">
      Demo académica en modo solo lectura: no subas facturas reales con datos personales (PII).
      En CPU, el arranque inicial o la primera factura puede tomar entre 30 y 50 s.
    </div>
    {error_html}
    <form method="POST" action="/verify">
      <div class="widget-wrap">
        <div class="cf-turnstile" data-sitekey="{escaped_key}" data-action="{escaped_action}"></div>
      </div>
      <button type="submit">Continuar a la demo</button>
    </form>
  </main>
</body>
</html>
"""


def _parse_headers(raw_headers: Sequence[tuple[bytes, bytes]]) -> dict[str, str]:
    parsed: dict[str, str] = {}
    for raw_k, raw_v in raw_headers:
        key = raw_k.decode("latin-1").lower()
        val = raw_v.decode("latin-1")
        if key in parsed:
            sep = "; " if key == "cookie" else ", "
            parsed[key] = f"{parsed[key]}{sep}{val}"
        else:
            parsed[key] = val
    return parsed


def _read_session_cookie(cookie_header: str) -> str:
    if not cookie_header:
        return ""
    jar = http.cookies.SimpleCookie()
    try:
        jar.load(cookie_header)
    except http.cookies.CookieError:
        return ""
    morsel = jar.get(SESSION_COOKIE_NAME)
    return morsel.value if morsel is not None else ""


async def _send_http_response(
    send: Any,
    *,
    status: int,
    body: bytes,
    headers: Sequence[tuple[bytes, bytes]],
) -> None:
    full_headers = list(headers) + [
        (b"content-length", str(len(body)).encode("ascii")),
        (b"cache-control", b"no-store"),
    ]
    await send({"type": "http.response.start", "status": status, "headers": full_headers})
    await send({"type": "http.response.body", "body": body})


class TurnstileGateMiddleware:
    """Middleware ASGI puro que exige sesion Turnstile valida y aplica rate limit."""

    def __init__(
        self,
        app: Any,
        *,
        secret: str,
        inference_limiter: SlidingWindowRateLimiter,
        clock: Callable[[], float] | None = None,
    ) -> None:
        self.app = app
        self._secret = secret
        self._inference_limiter = inference_limiter
        self._clock = clock or time.time

    async def __call__(self, scope: Mapping[str, Any], receive: Any, send: Any) -> None:
        scope_type = scope.get("type")
        if scope_type not in {"http", "websocket"}:
            await self.app(scope, receive, send)
            return

        path = str(scope.get("path") or "/")
        normalized_path = path.rstrip("/") or "/"
        if normalized_path in BYPASS_PATHS:
            await self.app(scope, receive, send)
            return

        headers = _parse_headers(scope.get("headers") or ())
        cookie_val = _read_session_cookie(headers.get("cookie", ""))
        authenticated = verify_session_cookie(cookie_val, self._secret, now=self._clock())

        if not authenticated:
            if scope_type == "websocket":
                await send({"type": "websocket.close", "code": 1008})
                return
            method = str(scope.get("method") or "GET").upper()
            accept = headers.get("accept", "").lower()
            if method in {"GET", "HEAD"} and "text/html" in accept:
                await _send_http_response(
                    send,
                    status=303,
                    body=b"",
                    headers=[(b"location", b"/verify")],
                )
                return
            payload = json.dumps({"detail": "Turnstile verification required"}).encode("utf-8")
            await _send_http_response(
                send,
                status=403,
                body=payload,
                headers=[(b"content-type", b"application/json")],
            )
            return

        method = str(scope.get("method") or "GET").upper()
        if method == "POST" and any(path.startswith(prefix) for prefix in INFERENCE_PATH_PREFIXES):
            client = scope.get("client")
            client_host = client[0] if isinstance(client, (tuple, list)) and client else None
            client_ip = extract_client_ip(headers, client_host)
            allowed, retry_after = self._inference_limiter.allow(client_ip)
            if not allowed:
                payload = json.dumps(
                    {"detail": f"Rate limit exceeded. Retry in {retry_after}s."}
                ).encode("utf-8")
                await _send_http_response(
                    send,
                    status=429,
                    body=payload,
                    headers=[
                        (b"content-type", b"application/json"),
                        (b"retry-after", str(retry_after).encode("ascii")),
                    ],
                )
                return

        await self.app(scope, receive, send)


def install_turnstile_gate(
    app: Any,
    config: WebAppConfig,
    *,
    secret: str | None = None,
    http_post: Callable[[str, Mapping[str, str], float], bytes] | None = None,
    clock: Callable[[], float] | None = None,
) -> None:
    """Registra `/verify` y activa `TurnstileGateMiddleware` si `config.turnstile_configured`."""
    if not config.turnstile_configured:
        return
    resolved_secret = (
        (os.environ.get("TURNSTILE_SECRET") or "").strip() if secret is None else secret
    )
    if not resolved_secret:
        raise RuntimeError("TURNSTILE_SECRET es obligatorio cuando Turnstile esta habilitado")
    if not config.turnstile_site_key:
        raise RuntimeError("TURNSTILE_SITE_KEY es obligatorio cuando Turnstile esta habilitado")

    from fastapi import Request
    from fastapi.responses import HTMLResponse, JSONResponse, RedirectResponse

    site_key = config.turnstile_site_key
    hostnames = config.turnstile_hostnames
    ttl_s = config.turnstile_session_ttl_s
    verify_limiter = SlidingWindowRateLimiter(
        VERIFY_RATE_LIMIT_MAX,
        VERIFY_RATE_LIMIT_WINDOW_S,
        clock=clock,
    )
    inference_limiter = SlidingWindowRateLimiter(
        config.demo_rate_limit_max,
        config.demo_rate_limit_window_s,
        clock=clock,
    )

    @app.get("/verify", include_in_schema=False)
    def verify_get() -> Any:
        return HTMLResponse(
            content=render_verify_page(site_key),
            headers={"Cache-Control": "no-store"},
        )

    async def verify_post(request: Any) -> Any:
        client_host = request.client.host if request.client else None
        client_ip = extract_client_ip(request.headers, client_host)
        allowed, retry_after = verify_limiter.allow(client_ip)
        if not allowed:
            return JSONResponse(
                status_code=429,
                content={"detail": f"Demasiados intentos. Espera {retry_after}s."},
                headers={"Retry-After": str(retry_after), "Cache-Control": "no-store"},
            )

        raw_body = await request.body()
        if len(raw_body) > MAX_VERIFY_BODY_BYTES:
            return HTMLResponse(
                status_code=413,
                content=render_verify_page(site_key, error="Solicitud demasiado grande."),
                headers={"Cache-Control": "no-store"},
            )

        form = urllib.parse.parse_qs(raw_body.decode("utf-8", errors="replace"))
        token = (form.get("cf-turnstile-response") or [""])[0]
        ok = await asyncio.to_thread(
            verify_turnstile_token,
            token,
            secret=resolved_secret,
            expected_hostnames=hostnames,
            expected_action=TURNSTILE_ACTION,
            remote_ip=client_ip,
            http_post=http_post,
        )
        if not ok:
            return HTMLResponse(
                status_code=403,
                content=render_verify_page(
                    site_key,
                    error="Verificación fallida o expirada. Completa el desafío de nuevo.",
                ),
                headers={"Cache-Control": "no-store"},
            )

        now_ts = time.time() if clock is None else clock()
        cookie_val = sign_session_cookie(resolved_secret, ttl_s=ttl_s, now=now_ts)
        forwarded_proto = request.headers.get("x-forwarded-proto", "").split(",")[0].strip().lower()
        is_https = request.url.scheme == "https" or forwarded_proto == "https"
        response = RedirectResponse(url="/", status_code=303, headers={"Cache-Control": "no-store"})
        response.set_cookie(
            key=SESSION_COOKIE_NAME,
            value=cookie_val,
            max_age=ttl_s,
            httponly=True,
            samesite="lax",
            secure=is_https,
            path="/",
        )
        return response

    verify_post.__annotations__["request"] = Request
    app.post("/verify", include_in_schema=False)(verify_post)

    app.add_middleware(
        TurnstileGateMiddleware,
        secret=resolved_secret,
        inference_limiter=inference_limiter,
        clock=clock,
    )


__all__ = [
    "BYPASS_PATHS",
    "INFERENCE_PATH_PREFIXES",
    "MAX_TOKEN_LENGTH",
    "MAX_VERIFY_BODY_BYTES",
    "SESSION_COOKIE_NAME",
    "TURNSTILE_ACTION",
    "TURNSTILE_SITEVERIFY_URL",
    "SlidingWindowRateLimiter",
    "TurnstileGateMiddleware",
    "extract_client_ip",
    "install_turnstile_gate",
    "render_verify_page",
    "sign_session_cookie",
    "verify_session_cookie",
    "verify_turnstile_token",
]
