"""Deployment guards: passcode, chat rate limit, daily spend cap."""

import time

import pytest
from fastapi.testclient import TestClient

from app import config, db, main


@pytest.fixture
def client(fresh_db, monkeypatch):
    monkeypatch.setattr(main, "_recent_chats", main.defaultdict(main.deque))
    return TestClient(main.app)


def test_no_passcode_needed_by_default(client):
    assert client.get("/api/applications").status_code == 200
    assert client.get("/api/health").json()["auth_required"] is False


def test_passcode_guards_every_route_but_health(client, monkeypatch):
    monkeypatch.setattr(config, "ACCESS_TOKEN", "s3cret-pass")
    h = client.get("/api/health").json()
    assert h == {"ok": True, "auth_required": True, "authorized": False}   # says nothing about the setup
    for path in ("/api/applications", "/api/drafts", "/api/metrics", "/api/resume-versions"):
        assert client.get(path).status_code == 401
    assert client.post("/api/chat", json={"message": "hi"}).status_code == 401
    assert client.get("/api/applications", headers={"Authorization": "Bearer wrong"}).status_code == 401
    ok = {"Authorization": "Bearer s3cret-pass"}
    assert client.get("/api/applications", headers=ok).status_code == 200
    assert client.get("/api/health", headers=ok).json()["authorized"] is True


def test_cors_preflight_is_not_blocked_by_passcode(client, monkeypatch):
    monkeypatch.setattr(config, "ACCESS_TOKEN", "s3cret-pass")
    r = client.options("/api/chat", headers={"Origin": "http://localhost:3000", "Access-Control-Request-Method": "POST",
                                             "Access-Control-Request-Headers": "authorization,content-type"})
    assert r.status_code == 200


def test_chat_rate_limit_per_ip(client, monkeypatch):
    monkeypatch.setattr(config, "CHAT_RATE_LIMIT", 2)
    req = lambda ip: client.post("/api/chat", json={"message": "hi"}, headers={"X-Forwarded-For": ip})  # noqa: E731
    # Limits are checked before the model is called, so these never reach the API.
    monkeypatch.setattr(main.Agent, "run", lambda self, *a, **k: _empty())
    assert req("1.1.1.1").status_code == 200
    assert req("1.1.1.1").status_code == 200
    r = req("1.1.1.1")
    assert r.status_code == 429 and "Rate limit" in r.json()["detail"]
    assert req("2.2.2.2").status_code == 200   # other visitors are unaffected


def test_daily_budget_cap(client, monkeypatch):
    monkeypatch.setattr(config, "DAILY_BUDGET_USD", 1.0)
    monkeypatch.setattr(main.Agent, "run", lambda self, *a, **k: _empty())
    assert client.post("/api/chat", json={"message": "hi"}).status_code == 200
    db.log_llm_call(ts=time.time(), conversation_id="x", step=1, model="m", input_tokens=1, output_tokens=1,
                    cache_read_tokens=0, cache_write_tokens=0, cost_usd=1.2, known_price=1, latency_ms=1,
                    ttft_ms=1, stop_reason="end_turn", error=None)
    r = client.post("/api/chat", json={"message": "hi"})
    assert r.status_code == 429 and "spending cap" in r.json()["detail"]


async def _empty():
    if False:
        yield {}


def test_unknown_model_is_refused(client):
    r = client.post("/api/chat", json={"message": "hi", "model": "gpt-9"})
    assert r.status_code == 400 and "Unknown or unavailable model" in r.json()["detail"]


def test_chosen_model_is_used(client, monkeypatch):
    seen = {}
    monkeypatch.setattr(main.Agent, "run", lambda self, *a, **k: (seen.setdefault("model", self.llm.model), _empty())[1])
    assert client.post("/api/chat", json={"message": "hi", "model": "claude-haiku-5-5"}).status_code == 200
    assert seen["model"] == "claude-haiku-5-5"


def test_demo_mode_blocks_uploads_and_restricts_models(client, monkeypatch):
    monkeypatch.setattr(config, "DEMO_MODE", True)
    monkeypatch.setattr(config, "ALLOWED_MODELS", ["claude-haiku-5-5"])
    h = client.get("/api/health").json()
    assert h["demo"] is True and h["models"] == ["claude-haiku-5-5"]
    r = client.post("/api/resume", files={"file": ("r.md", b"# Me\\n" + b"x" * 300, "text/markdown")})
    assert r.status_code == 403 and "sample resume" in r.json()["detail"]
    r = client.post("/api/chat", json={"message": "hi", "model": "claude-opus-5-5"})
    assert r.status_code == 400


def test_sample_job_for_demo_visitors(client):
    r = client.get("/api/sample-job")
    assert r.status_code == 200 and "Senior AI Engineer" in r.json()["text"]
