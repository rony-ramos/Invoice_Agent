"""Pruebas offline de la puerta Cloudflare Turnstile y limite por IP (`invoice_agent.web`)."""

from __future__ import annotations

import json
import urllib.error
from collections.abc import Mapping
from typing import Any

import pytest

from invoice_agent.web.app import EngineRegistry, WebApp, create_fastapi_app
from invoice_agent.web.config import ConfigError, WebAppConfig
from invoice_agent.web.samples import SampleRepository
from invoice_agent.web.turnstile import (
    SESSION_COOKIE_NAME,
    TURNSTILE_ACTION,
    SlidingWindowRateLimiter,
    sign_session_cookie,
    verify_session_cookie,
    verify_turnstile_token,
)

TEST_SITE_KEY = "0x4AAAAAAGTESTSITEKEY123"
TEST_HOST = "demo.example.com"


class _FakeClock:
    def __init__(self, initial: float = 1_700_000_000.0) -> None:
        self.now = initial

    def __call__(self) -> float:
        return self.now


def _turnstile_config(**overrides: str) -> WebAppConfig:
    env: dict[str, str] = {
        "TURNSTILE_SITE_KEY": TEST_SITE_KEY,
        "TURNSTILE_SECRET": "test-only-turnstile-secret-value",
        "TURNSTILE_HOSTNAMES": TEST_HOST,
    }
    env.update(overrides)
    return WebAppConfig.from_env(env)


def _offline_webapp(config: WebAppConfig) -> WebApp:
    def explode(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("las pruebas offline de Turnstile no deben cargar motores ni datos")

    registry = EngineRegistry(
        config, ocr_factory=explode, trocr_factory=explode, llm_factory=explode
    )
    samples = SampleRepository(
        config.diffusion_dataset_repo, config.diffusion_dataset_revision, downloader=explode
    )
    return WebApp(config, registry=registry, samples=samples)


# --- Configuracion --------------------------------------------------------------------------


def test_turnstile_disabled_by_default() -> None:
    cfg = WebAppConfig.from_env({})
    assert cfg.turnstile_configured is False
    assert cfg.turnstile_site_key is None
    assert cfg.turnstile_hostnames == ()


def test_turnstile_config_requires_secret_and_valid_hostnames() -> None:
    with pytest.raises(ConfigError, match="TURNSTILE_SECRET"):
        WebAppConfig.from_env(
            {"TURNSTILE_SITE_KEY": TEST_SITE_KEY, "TURNSTILE_HOSTNAMES": TEST_HOST}
        )

    with pytest.raises(ConfigError, match="TURNSTILE_HOSTNAMES"):
        WebAppConfig.from_env({"TURNSTILE_SITE_KEY": TEST_SITE_KEY, "TURNSTILE_SECRET": "sec"})

    for bad_hosts in ("https://demo.example.com", "bad..host.com", "demo.example.com,"):
        with pytest.raises(ConfigError, match="TURNSTILE_HOSTNAMES"):
            _turnstile_config(TURNSTILE_HOSTNAMES=bad_hosts)

    for bad_int_key in ("TURNSTILE_SESSION_TTL_S", "DEMO_RATE_LIMIT_MAX"):
        with pytest.raises(ConfigError, match=bad_int_key):
            _turnstile_config(**{bad_int_key: "0"})


def test_turnstile_config_hides_secret_from_repr() -> None:
    secret_val = "super-secret-turnstile-not-in-repr"
    cfg = _turnstile_config(
        TURNSTILE_SECRET=secret_val,
        TURNSTILE_HOSTNAMES="Demo.Example.Com, app.Example.com",
    )
    assert cfg.turnstile_configured is True
    assert cfg.turnstile_hostnames == ("demo.example.com", "app.example.com")
    assert secret_val not in repr(cfg)
    assert secret_val not in str(cfg)
    assert "turnstile_configured=True" in repr(cfg)


# --- Cookies firmadas y rate limiter --------------------------------------------------------


def test_session_cookie_sign_and_verify() -> None:
    secret = "cookie-signing-test-secret"
    t0 = 1_700_000_000.0
    cookie = sign_session_cookie(secret, ttl_s=60, now=t0)

    assert verify_session_cookie(cookie, secret, now=t0 + 59) is True
    assert verify_session_cookie(cookie, secret, now=t0 + 60) is False
    assert verify_session_cookie(cookie, "other-secret", now=t0 + 1) is False

    exp, nonce, sig = cookie.split(".")
    assert verify_session_cookie(f"{int(exp) + 100}.{nonce}.{sig}", secret, now=t0 + 1) is False
    flipped = ("0" if sig[0] != "0" else "1") + sig[1:]
    assert verify_session_cookie(f"{exp}.{nonce}.{flipped}", secret, now=t0 + 1) is False
    assert verify_session_cookie("malformed", secret, now=t0 + 1) is False


def test_sliding_window_rate_limiter_enforces_and_resets() -> None:
    clock = _FakeClock()
    limiter = SlidingWindowRateLimiter(max_requests=2, window_s=10, clock=clock)

    assert limiter.allow("203.0.113.10") == (True, 0)
    clock.now += 2.0
    assert limiter.allow("203.0.113.10") == (True, 0)

    allowed, retry_after = limiter.allow("203.0.113.10")
    assert allowed is False
    assert retry_after >= 8

    # Otra IP sigue independiente.
    assert limiter.allow("203.0.113.11") == (True, 0)

    # Tras expirar la primera marca de la ventana, vuelve a permitir.
    clock.now += 8.1
    assert limiter.allow("203.0.113.10") == (True, 0)


# --- Siteverify fail-closed -----------------------------------------------------------------


def test_verify_turnstile_token_cases() -> None:
    secret = "siteverify-test-secret"
    called = False

    def ok_post(url: str, form: Mapping[str, str], timeout_s: float) -> bytes:
        nonlocal called
        called = True
        assert form["secret"] == secret
        return json.dumps(
            {"success": True, "action": TURNSTILE_ACTION, "hostname": "Demo.Example.Com"}
        ).encode("utf-8")

    assert (
        verify_turnstile_token(
            "valid-token",
            secret=secret,
            expected_hostnames=[TEST_HOST],
            remote_ip="198.51.100.5",
            http_post=ok_post,
        )
        is True
    )
    assert called is True

    called = False
    assert (
        verify_turnstile_token("", secret=secret, expected_hostnames=[TEST_HOST], http_post=ok_post)
        is False
    )
    assert (
        verify_turnstile_token(
            "x" * 2049, secret=secret, expected_hostnames=[TEST_HOST], http_post=ok_post
        )
        is False
    )
    assert called is False

    for bad_payload in (
        b'{"success": false, "action": "demo_access", "hostname": "demo.example.com"}',
        b'{"success": true, "action": "other", "hostname": "demo.example.com"}',
        b'{"success": true, "action": "demo_access", "hostname": "evil.example.com"}',
        b"not-json",
    ):
        assert (
            verify_turnstile_token(
                "tok",
                secret=secret,
                expected_hostnames=[TEST_HOST],
                http_post=lambda u, f, t, body=bad_payload: body,
            )
            is False
        )

    def raise_err(url: str, form: Mapping[str, str], timeout_s: float) -> bytes:
        raise urllib.error.URLError("timeout")

    assert (
        verify_turnstile_token(
            "tok",
            secret=secret,
            expected_hostnames=[TEST_HOST],
            http_post=raise_err,
        )
        is False
    )


# --- Integracion FastAPI / Gradio -----------------------------------------------------------


def test_turnstile_fastapi_gate_flow_and_rate_limit(monkeypatch: pytest.MonkeyPatch) -> None:
    import urllib.request

    from fastapi.testclient import TestClient

    def no_real_urlopen(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("las pruebas offline no deben abrir conexiones externas")

    monkeypatch.setattr(urllib.request, "urlopen", no_real_urlopen)

    secret = "integration-turnstile-secret"
    cfg = _turnstile_config(
        TURNSTILE_SECRET=secret,
        DEMO_RATE_LIMIT_MAX="2",
        DEMO_RATE_LIMIT_WINDOW_S="300",
    )

    def mock_siteverify(url: str, form: Mapping[str, str], timeout_s: float) -> bytes:
        if form.get("response") == "good-token":
            return json.dumps(
                {"success": True, "action": TURNSTILE_ACTION, "hostname": TEST_HOST}
            ).encode("utf-8")
        return json.dumps({"success": False, "error-codes": ["invalid-input-response"]}).encode(
            "utf-8"
        )

    app = create_fastapi_app(
        _offline_webapp(cfg),
        turnstile_secret=secret,
        turnstile_http_post=mock_siteverify,
    )
    client = TestClient(app, raise_server_exceptions=False)

    # 1) /healthz siempre responde 200 sin cookie.
    health = client.get("/healthz")
    assert health.status_code == 200
    assert health.json() == {"status": "ok"}

    # 2) Navegador en / redirige 303 a /verify; llamadas API sin cookie reciben 403.
    root_browser = client.get("/", headers={"Accept": "text/html"}, follow_redirects=False)
    assert root_browser.status_code == 303
    assert root_browser.headers["location"] == "/verify"

    api_unauth = client.post("/gradio_api/queue/join", json={})
    assert api_unauth.status_code == 403

    # 3) Pagina /verify incluye widget oficial con sitekey y accion esperada.
    verify_page = client.get("/verify")
    assert verify_page.status_code == 200
    assert "https://challenges.cloudflare.com/turnstile/v0/api.js" in verify_page.text
    assert TEST_SITE_KEY in verify_page.text
    assert f'data-action="{TURNSTILE_ACTION}"' in verify_page.text

    # 4) Token rechazado -> 403 y sin cookie de sesion.
    bad_post = client.post(
        "/verify",
        data={"cf-turnstile-response": "bad-token"},
        follow_redirects=False,
    )
    assert bad_post.status_code == 403
    assert SESSION_COOKIE_NAME not in client.cookies

    # 4b) En esquema https (o X-Forwarded-Proto: https) la cookie lleva Secure.
    https_post = client.post(
        "/verify",
        data={"cf-turnstile-response": "good-token"},
        headers={"X-Forwarded-Proto": "https", "CF-Connecting-IP": "198.51.100.88"},
        follow_redirects=False,
    )
    assert https_post.status_code == 303
    assert "Secure" in https_post.headers["set-cookie"]
    assert "HttpOnly" in https_post.headers["set-cookie"]
    client.cookies.clear()

    # 5) Token valido sobre http://testserver (sin X-Forwarded-Proto) -> 303 a / con HttpOnly.
    ok_post = client.post(
        "/verify",
        data={"cf-turnstile-response": "good-token"},
        headers={"CF-Connecting-IP": "198.51.100.77"},
        follow_redirects=False,
    )
    assert ok_post.status_code == 303
    assert ok_post.headers["location"] == "/"
    set_cookie = ok_post.headers["set-cookie"]
    assert f"{SESSION_COOKIE_NAME}=" in set_cookie
    assert "HttpOnly" in set_cookie

    # 6) Con cookie valida, / y /config devuelven Gradio directamente (sin redirigir a /verify).
    authed_root = client.get("/", headers={"Accept": "text/html"}, follow_redirects=False)
    assert authed_root.status_code == 200
    assert client.get("/config", follow_redirects=False).status_code == 200

    # 7) Rate limit de inferencia (max=2) en POST /gradio_api/queue/join.
    ip_hdr = {"CF-Connecting-IP": "198.51.100.77"}
    r1 = client.post("/gradio_api/queue/join", json={}, headers=ip_hdr)
    r2 = client.post("/gradio_api/queue/join", json={}, headers=ip_hdr)
    r3 = client.post("/gradio_api/queue/join", json={}, headers=ip_hdr)
    assert r1.status_code not in (403, 429)
    assert r2.status_code not in (403, 429)
    assert r3.status_code == 429
    assert int(r3.headers["retry-after"]) >= 1
