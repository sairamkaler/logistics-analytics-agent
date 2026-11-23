"""Milestone 4: the HTTP API, with a scripted LLM and canned MCP results (no network)."""
from __future__ import annotations

import threading
import time

from fastapi.testclient import TestClient

from agent_host.api import create_app
from agent_host.settings import HostSettings

from .test_agent import (APPROVAL, GOOD, METRIC, METRICS_LIST, DataHub, ScriptedLLM, calls, metric_reply, plan_reply, step)

Q = "Who must approve a purchase over USD 50,000?"


class HubWithPing(DataHub):
    def __init__(self, *a, down: dict[str, str] | None = None, **kw):
        super().__init__(*a, **kw)
        self.down = down or {}
        self.status = {}

    async def ping(self):
        return {"sql": self.down.get("sql"), "rag": self.down.get("rag")}


def client_for(llm, hub=None, **settings):
    hub = hub or HubWithPing({"rag.search_documents": APPROVAL, "sql.get_metric": METRIC, "sql.list_metrics": METRICS_LIST})
    app = create_app(HostSettings(**{"allow_degraded": False, "retry_backoff_seconds": 0.0, **settings}), hub=hub, llm=llm)
    return TestClient(app), hub


def chat(client, message, thread_id=None):
    r = client.post("/v1/chat", json={"message": message, "thread_id": thread_id})
    assert r.status_code == 200, r.text
    return r.json()


def doc_llm(answer="A director must approve it [E1]."):
    return ScriptedLLM(plan=[plan_reply(step("s1", "rag", Q))],
                        step={Q: [calls(("rag.search_documents", {"query": Q}))]}, grade=[GOOD], synth=[answer])


def test_chat_returns_the_answer_with_evidence_and_citations():
    with client_for(doc_llm())[0] as client:
        body = chat(client, Q)
    assert body["answer"] == "A director must approve it [E1]." and body["thread_id"]
    assert body["citations"] == [{"n": 1, "source_type": "rag", "provenance": "POL-APPROVAL"}]
    assert body["evidence"][0]["provenance"] == "POL-APPROVAL"
    assert body["limit_hit"] is None and body["tool_calls_used"] == 1 and body["elapsed_ms"] > 0


def test_clarification_then_reply_in_the_same_thread_continues_the_run():
    q = "How many shipments were late in September 2026?"
    llm = ScriptedLLM(plan=[plan_reply(clarification="Which period?"), plan_reply(step("s1", "sql", q))],
                      sql=[metric_reply()], grade=[GOOD], synth=["97 [E1]"])
    with client_for(llm)[0] as client:
        first = chat(client, "How are we doing?")
        assert first["clarification"] == "Which period?" and first["answer"] == ""
        assert client.get(f"/v1/threads/{first['thread_id']}").json()["pending_clarification"] == "Which period?"
        second = chat(client, "September 2026", first["thread_id"])
    assert second["answer"] == "97 [E1]" and second["clarification"] is None


def test_thread_endpoint_returns_the_conversation():
    with client_for(doc_llm())[0] as client:
        tid = chat(client, Q)["thread_id"]
        body = client.get(f"/v1/threads/{tid}").json()
        assert [m["role"] for m in body["messages"]] == ["user", "assistant"]
        assert body["messages"][0]["content"] == Q and body["citations"][0]["provenance"] == "POL-APPROVAL"
        assert client.get("/v1/threads/nope").status_code == 404


def test_request_validation_and_errors():
    with client_for(doc_llm(), max_message_chars=20)[0] as client:
        assert client.post("/v1/chat", json={"message": ""}).status_code == 422
        assert client.post("/v1/chat", json={"message": "x" * 21}).status_code == 422
        assert client.post("/v1/chat", json={"message": "hi", "thread_id": "../etc"}).status_code == 422
        assert client.post("/v1/chat", json={}).status_code == 422


def test_llm_failure_returns_502_without_internals():
    llm = ScriptedLLM(plan=["not json", "still not json"])
    with client_for(llm)[0] as client:
        r = client.post("/v1/chat", json={"message": Q})
    assert r.status_code == 502
    assert "valid output" not in r.text and "Traceback" not in r.text


def test_unexpected_exception_is_hidden_from_the_client():
    class Boom(ScriptedLLM):
        async def complete(self, *a, **k):
            raise RuntimeError("secret internal detail")
    with client_for(Boom())[0] as client:
        r = client.post("/v1/chat", json={"message": Q})
    assert r.status_code == 500 and "secret" not in r.text


def test_busy_thread_is_rejected_with_409_while_answering():
    llm = doc_llm()
    llm.delay = {"plan": 0.6}
    with client_for(llm)[0] as client:
        out = {}
        th = threading.Thread(target=lambda: out.update(first=client.post("/v1/chat", json={"message": Q, "thread_id": "t1"})))
        th.start()
        time.sleep(0.25)
        assert client.post("/v1/chat", json={"message": Q, "thread_id": "t1"}).status_code == 409
        th.join()
    assert out["first"].status_code == 200 and out["first"].json()["answer"]


def test_request_id_header_is_generated_echoed_and_sanitised():
    with client_for(doc_llm())[0] as client:
        assert len(client.get("/healthz").headers["x-request-id"]) == 16
        assert client.get("/healthz", headers={"X-Request-ID": "abc-123"}).headers["x-request-id"] == "abc-123"
        bad = client.get("/healthz", headers={"X-Request-ID": "bad id\twith spaces"}).headers["x-request-id"]
        assert bad != "bad id\twith spaces" and len(bad) == 16


def test_health_and_readiness():
    with client_for(doc_llm())[0] as client:
        assert client.get("/healthz").json() == {"status": "ok"}
        r = client.get("/readyz")
        assert r.status_code == 200 and r.json()["status"] == "ready" and r.json()["servers"]["rag"]["ok"]
    with client_for(doc_llm(), hub=HubWithPing(down={"rag": "ConnectError: refused"}))[0] as client:
        r = client.get("/readyz")
        assert r.status_code == 503 and r.json()["servers"]["rag"] == {"ok": False, "error": "ConnectError: refused"}
    with client_for(doc_llm(), hub=HubWithPing(down={"rag": "x"}), allow_degraded=True)[0] as client:
        assert client.get("/readyz").json()["status"] == "degraded"
    with client_for(doc_llm(), hub=HubWithPing(down={"rag": "x", "sql": "y"}), allow_degraded=True)[0] as client:
        assert client.get("/readyz").status_code == 503


def test_ui_is_served_with_a_restrictive_csp_and_assets():
    with client_for(doc_llm())[0] as client:
        page = client.get("/")
        assert page.status_code == 200 and "Logistics assistant" in page.text
        csp = page.headers["content-security-policy"]
        assert "default-src 'self'" in csp and "unsafe-inline" not in csp
        assert "<script>" not in page.text and 'style="' not in page.text      # nothing the CSP would block
        assert client.get("/static/app.js").status_code == 200 and client.get("/static/style.css").status_code == 200

