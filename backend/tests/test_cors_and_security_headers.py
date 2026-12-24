"""CORS allowlist and security header middleware (VAPT 5.5, 5.6)."""

from __future__ import annotations

import pytest
from fastapi import FastAPI
from starlette.testclient import TestClient


@pytest.fixture
def cors_app(monkeypatch):
    import backend.middleware.cors_strict as cors_mod
    import backend.middleware.response_hardening as hard_mod
    import backend.middleware.security_headers as sec_mod

    monkeypatch.setattr(cors_mod.settings, "CORS_ALLOW_ALL", False)
    monkeypatch.setattr(
        cors_mod.settings,
        "CORS_ORIGINS",
        ["https://api.example.com"],
    )
    # Default to edge NOT owning transport so security-header tests are env-independent.
    # test_security_headers_edge_owns_transport overrides this to True explicitly.
    monkeypatch.setattr(sec_mod.settings, "SECURITY_EDGE_OWNS_TRANSPORT_HEADERS", False)

    app = FastAPI()
    app.add_middleware(hard_mod.ResponseHardeningMiddleware)
    app.add_middleware(sec_mod.SecurityHeadersMiddleware)
    app.add_middleware(cors_mod.StrictCorsMiddleware)

    @app.get("/api/chat/ping")
    def _ping():
        return {"ok": True}

    return TestClient(app)


def test_cors_rejects_untrusted_origin(cors_app):
    r = cors_app.get(
        "/api/chat/ping",
        headers={"Origin": "https://api.example.com"},
    )
    assert r.status_code == 200
    assert r.headers.get("access-control-allow-origin") is None
    assert r.headers.get("access-control-allow-credentials") is None


def test_cors_allows_trusted_origin(cors_app):
    origin = "https://api.example.com"
    r = cors_app.get("/api/chat/ping", headers={"Origin": origin})
    assert r.status_code == 200
    assert r.headers.get("access-control-allow-origin") == origin
    assert r.headers.get("access-control-allow-credentials") == "true"


def test_cors_preflight_untrusted_has_no_acao(cors_app):
    r = cors_app.options(
        "/api/chat/ping",
        headers={
            "Origin": "https://api.example.com",
            "Access-Control-Request-Method": "POST",
        },
    )
    assert r.status_code == 204
    assert r.headers.get("access-control-allow-origin") is None


def test_security_headers_present(cors_app):
    r = cors_app.get("/api/chat/ping")
    assert r.headers.get("x-frame-options") == "DENY"
    csp = (r.headers.get("content-security-policy") or "").lower()
    assert "frame-ancestors" in csp
    assert "unsafe-inline" not in csp
    assert "style-src 'self'" in csp
    assert r.headers.get("x-content-type-options") == "nosniff"
    assert r.headers.get("referrer-policy") == "strict-origin-when-cross-origin"
    assert "camera=()" in (r.headers.get("permissions-policy") or "")
    hsts = r.headers.get("strict-transport-security") or ""
    assert "max-age=" in hsts
    assert "includeSubDomains" in hsts
    assert "preload" in hsts
    assert r.headers.get("cache-control") == "no-store, no-cache, must-revalidate"
    raw = getattr(r.headers, "raw", None) or []
    for header_name in (
        b"strict-transport-security",
        b"content-security-policy",
        b"x-content-type-options",
    ):
        assert sum(1 for n, _ in raw if n.lower() == header_name) <= 1


def test_security_header_values_unit(monkeypatch):
    import backend.middleware.security_headers as sec_mod
    from backend.middleware.security_headers import _security_header_values

    # Test with edge NOT owning transport so HSTS is emitted by the app.
    monkeypatch.setattr(sec_mod.settings, "SECURITY_EDGE_OWNS_TRANSPORT_HEADERS", False)
    headers = _security_header_values("/api/chat/ping")
    assert "unsafe-inline" not in headers["Content-Security-Policy"]
    assert headers["X-Content-Type-Options"] == "nosniff"
    assert "preload" in headers["Strict-Transport-Security"]
    assert headers["Cache-Control"] == "no-store, no-cache, must-revalidate"
    meta = _security_header_values("/health")
    assert "Cache-Control" not in meta

    monkeypatch.setattr(sec_mod.settings, "SECURITY_HSTS_ENABLED", False)
    no_hsts = _security_header_values("/api/chat/ping")
    assert "Strict-Transport-Security" not in no_hsts


def test_security_headers_middleware_disabled(monkeypatch):
    from fastapi import FastAPI
    from starlette.testclient import TestClient

    import backend.middleware.security_headers as sec_mod

    monkeypatch.setattr(sec_mod.settings, "SECURITY_HEADERS_ENABLED", False)
    app = FastAPI()
    app.add_middleware(sec_mod.SecurityHeadersMiddleware)

    @app.get("/api/chat/ping")
    def _ping():
        return {"ok": True}

    client = TestClient(app)
    r = client.get("/api/chat/ping")
    assert r.status_code == 200
    assert r.headers.get("x-frame-options") is None


def test_security_headers_edge_owns_transport(cors_app, monkeypatch):
    import backend.middleware.security_headers as sec_mod

    monkeypatch.setattr(sec_mod.settings, "SECURITY_EDGE_OWNS_TRANSPORT_HEADERS", True)
    r = cors_app.get("/api/chat/ping")
    assert r.headers.get("x-frame-options") == "DENY"
    assert "unsafe-inline" not in (r.headers.get("content-security-policy") or "").lower()
    assert r.headers.get("strict-transport-security") is None
    # x-content-type-options is a content header (not transport) — always set regardless of edge ownership
    assert r.headers.get("x-content-type-options") == "nosniff"
    raw = getattr(r.headers, "raw", None) or []
    assert sum(1 for n, _ in raw if n.lower() == b"strict-transport-security") == 0
