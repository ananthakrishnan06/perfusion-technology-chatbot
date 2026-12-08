import base64
import json
import time
from unittest.mock import AsyncMock

from fastapi.testclient import TestClient

from api import routes_auth
from config import settings
from main import app
from storage.admin_models import AppSession
from storage.admin_state import digest
from storage.db import get_session_factory


def provider_token(session_id: str, issued_at: int) -> str:
    claims = {"sub": "google-user", "session_id": session_id, "iat": issued_at}
    payload = base64.urlsafe_b64encode(json.dumps(claims).encode()).decode().rstrip("=")
    return f"eyJhbGciOiJIUzI1NiJ9.{payload}.signature"


def test_google_session_survives_access_expiry_and_restart(monkeypatch):
    monkeypatch.setattr(settings, "SUPABASE_URL", "https://provider.example")
    monkeypatch.setattr(settings, "SUPABASE_ANON_KEY", "public-test-key")
    old_access = provider_token("same-provider-session", 1760000000)
    new_access = provider_token("same-provider-session", 1760001000)
    user = {"id": "google-user", "email": "student@example.org",
            "email_confirmed_at": "2026-01-01T00:00:00Z", "user_metadata": {"name": "Student"}}
    accepted_access = {old_access}

    async def provider(method, path, json_data=None, bearer_token=None):
        if path == "/user":
            return (200, user) if bearer_token in accepted_access else (401, {})
        if path == "/token?grant_type=refresh_token":
            assert json_data == {"refresh_token": "first-refresh"}
            accepted_access.add(new_access)
            return 200, {"access_token": new_access, "refresh_token": "second-refresh"}
        if path == "/logout":
            return 204, {}
        raise AssertionError(path)

    monkeypatch.setattr(routes_auth, "supabase_request", AsyncMock(side_effect=provider))
    browser = TestClient(app, base_url="https://testserver",
                         headers={"X-Perfusion-Session": "cookie"})
    signed_in = browser.post("/api/v1/auth/session", json={
        "access_token": old_access, "refresh_token": "first-refresh"})
    assert signed_in.status_code == 200
    assert signed_in.json()["token"] is None
    assert "first-refresh" not in signed_in.text
    cookie_headers = signed_in.headers.get_list("set-cookie")
    assert any("perfusion_refresh=" in cookie and "HttpOnly" in cookie and
               "Secure" in cookie and "SameSite=lax" in cookie and "Max-Age=2592000" in cookie
               for cookie in cookie_headers)

    # A new browser process retains cookies but loses the in-memory Supabase client.
    restarted = TestClient(app, base_url="https://testserver",
                           headers={"X-Perfusion-Session": "cookie"})
    for cookie in browser.cookies.jar:
        restarted.cookies.set(cookie.name, cookie.value, domain=cookie.domain, path=cookie.path)
    accepted_access.remove(old_access)
    assert restarted.get("/api/v1/auth/me").status_code == 401
    renewed = restarted.post("/api/v1/auth/refresh")
    assert renewed.status_code == 200, renewed.text
    assert renewed.json()["sub"] == "google-user"
    assert renewed.json()["token"] is None
    assert restarted.cookies.get("perfusion_refresh") == "second-refresh"
    assert restarted.get("/api/v1/auth/me").json()["sub"] == "google-user"

    # Logout revokes the server session and clears both browser cookies.
    assert restarted.post("/api/v1/auth/logout").status_code == 200
    assert restarted.cookies.get("perfusion_refresh") is None
    assert restarted.cookies.get("perfusion_session") is None
    assert restarted.post("/api/v1/auth/refresh").status_code == 401


def test_revoked_google_session_cannot_refresh(monkeypatch):
    monkeypatch.setattr(settings, "SUPABASE_URL", "https://provider.example")
    monkeypatch.setattr(settings, "SUPABASE_ANON_KEY", "public-test-key")
    old_access = provider_token("revoked-provider-session", 1760000000)
    new_access = provider_token("revoked-provider-session", 1760001000)
    user = {"id": "google-user", "email": "student@example.org",
            "email_confirmed_at": "2026-01-01T00:00:00Z"}

    async def provider(method, path, json_data=None, bearer_token=None):
        if path == "/user":
            return 200, user
        if path == "/token?grant_type=refresh_token":
            return 200, {"access_token": new_access, "refresh_token": "new-refresh"}
        raise AssertionError(path)

    monkeypatch.setattr(routes_auth, "supabase_request", AsyncMock(side_effect=provider))
    browser = TestClient(app, base_url="https://testserver",
                         headers={"X-Perfusion-Session": "cookie"})
    assert browser.post("/api/v1/auth/session", json={
        "access_token": old_access, "refresh_token": "old-refresh"}).status_code == 200
    with get_session_factory()() as db:
        session = db.query(AppSession).filter_by(digest=digest(old_access)).one()
        session.revoked = True
        db.commit()
    assert browser.post("/api/v1/auth/refresh").status_code == 401


def test_refresh_requires_same_origin_browser_cookie():
    client = TestClient(app, base_url="https://testserver")
    assert client.post("/api/v1/auth/refresh").status_code == 403
    assert client.post("/api/v1/auth/refresh", headers={
        "X-Perfusion-Session": "cookie", "Origin": "https://attacker.example"}).status_code == 403


def test_expired_access_can_still_log_out(monkeypatch):
    monkeypatch.setattr(settings, "SUPABASE_URL", "https://provider.example")
    monkeypatch.setattr(settings, "SUPABASE_ANON_KEY", "public-test-key")
    old_access = provider_token("expired-logout", int(time.time()))
    renewed_access = provider_token("expired-logout", int(time.time()) + 1)
    user = {"id": "google-user", "email": "student@example.org",
            "email_confirmed_at": "2026-01-01T00:00:00Z"}
    provider_logout = []

    async def provider(method, path, json_data=None, bearer_token=None):
        if path == "/user":
            return (200, user) if bearer_token in {old_access, renewed_access} else (401, {})
        if path == "/token?grant_type=refresh_token":
            assert json_data == {"refresh_token": "first-refresh"}
            return 200, {"access_token": renewed_access, "refresh_token": "second-refresh"}
        if path == "/logout":
            provider_logout.append(bearer_token)
            return 204, {}
        raise AssertionError(path)

    monkeypatch.setattr(routes_auth, "supabase_request", AsyncMock(side_effect=provider))
    browser = TestClient(app, base_url="https://testserver",
                         headers={"X-Perfusion-Session": "cookie"})
    assert browser.post("/api/v1/auth/session", json={
        "access_token": old_access, "refresh_token": "first-refresh"}).status_code == 200
    browser.cookies.set("perfusion_session", "expired", domain="testserver.local", path="/api/")
    assert browser.post("/api/v1/auth/logout").status_code == 200
    assert provider_logout == [renewed_access]
    with get_session_factory()() as db:
        assert db.query(AppSession).filter_by(digest=digest(renewed_access)).one().revoked
    assert browser.cookies.get("perfusion_refresh") is None


def test_provider_outage_does_not_discard_refresh_cookie(monkeypatch):
    monkeypatch.setattr(settings, "SUPABASE_URL", "https://provider.example")
    monkeypatch.setattr(settings, "SUPABASE_ANON_KEY", "public-test-key")
    monkeypatch.setattr(routes_auth, "supabase_request", AsyncMock(return_value=(503, {})))
    browser = TestClient(app, base_url="https://testserver",
                         headers={"X-Perfusion-Session": "cookie"})
    browser.cookies.set("perfusion_refresh", "first-refresh", domain="testserver.local", path="/api/v1/auth")
    response = browser.post("/api/v1/auth/refresh")
    assert response.status_code == 503
    assert browser.cookies.get("perfusion_refresh") == "first-refresh"
