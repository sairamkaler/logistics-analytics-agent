"""Bearer-auth tests: the unit ones need no DB, the HTTP ones skip without SQL_DATABASE_URL."""
from __future__ import annotations

import os

import pytest
from starlette.testclient import TestClient

from sql_server.config import SQLConfig
from sql_server.server import create_app

TOKEN = "test-token-123"
INIT = {
    "jsonrpc": "2.0", "id": 1, "method": "initialize",
    "params": {"protocolVersion": "2025-03-26", "capabilities": {},
               "clientInfo": {"name": "t", "version": "0"}},
}
HEADERS = {"Accept": "application/json, text/event-stream", "Content-Type": "application/json"}


def test_refuses_to_start_without_token(monkeypatch):
    monkeypatch.setenv("SQL_DATABASE_URL", "postgresql://u:p@localhost/db")
    monkeypatch.delenv("SQL_AUTH_TOKEN", raising=False)
    with pytest.raises(RuntimeError, match="SQL_AUTH_TOKEN"):
        create_app(SQLConfig(_env_file=None))


@pytest.fixture
def http():
    if not os.environ.get("SQL_DATABASE_URL"):
        pytest.skip("SQL_DATABASE_URL not set")
    config = SQLConfig(auth_token=TOKEN)
    with TestClient(create_app(config), base_url="http://localhost:8000") as c:
        yield c


def test_mcp_requires_token(http):
    assert http.post("/mcp", json=INIT, headers=HEADERS).status_code == 401
    bad = {**HEADERS, "Authorization": "Bearer wrong"}
    assert http.post("/mcp", json=INIT, headers=bad).status_code == 401


def test_mcp_accepts_token(http):
    ok = {**HEADERS, "Authorization": f"Bearer {TOKEN}"}
    assert http.post("/mcp", json=INIT, headers=ok).status_code == 200


def test_health_and_ready_are_public(http):
    assert http.get("/health").json() == {"status": "ok"}
    r = http.get("/ready")
    assert r.status_code == 200 and r.json()["status"] == "ready"
