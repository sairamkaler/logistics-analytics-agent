"""FastAPI host: POST /v1/chat (JSON), GET /v1/threads/{id}, /healthz, /readyz, and the web UI at /."""
from __future__ import annotations

import asyncio
import logging
import time
import uuid
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import AsyncIterator

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from ..agent import Agent
from ..llm import make_llm
from ..llm.provider import LLMError, OpenAICompatProvider
from ..mcp_client import McpHub
from ..settings import HostSettings
from .middleware import RequestIdMiddleware
from .schemas import ChatRequest, ChatResponse, Component, Health, Message, Ready, ThreadResponse

# === Constants ===

log = logging.getLogger("agent_host.api")

WEB_DIR = Path(__file__).resolve().parent.parent / "web"
# The UI renders text that came from an LLM and from tool results: allow only our own scripts and styles.
UI_HEADERS = {"Content-Security-Policy": "default-src 'self'; img-src 'self' data:; object-src 'none'; base-uri 'none'; "
                                         "frame-ancestors 'none'",
              "X-Content-Type-Options": "nosniff", "Cache-Control": "no-cache"}


# === Runtime state ===

@dataclass
class Runtime:
    """Hold the per-app objects that the request handlers share.

    Attributes:
        settings: Host configuration.
        hub: Connected MCP servers.
        llm: Language model client.
        agent: Agent built on the hub and the LLM.
        locks: One lock per thread id that is currently being answered.
    """

    settings: HostSettings
    hub: McpHub
    llm: OpenAICompatProvider
    agent: Agent
    locks: dict[str, asyncio.Lock] = field(default_factory=dict)       # one running answer per thread


def _runtime(request: Request) -> Runtime:
    """Return the Runtime that the lifespan stored on the app."""
    return request.app.state.runtime

# === App factory ===

def create_app(settings: HostSettings | None = None, *, hub: McpHub | None = None,
               llm: OpenAICompatProvider | None = None) -> FastAPI:
    """Create the FastAPI app with its routes, middleware and lifespan.

    `hub` and `llm` are keyword-only so tests must inject them by name.

    Args:
        settings: Host configuration; read from the environment when omitted.
        hub: An already connected MCP hub. When given, the lifespan uses it as is and
            does not connect or close it.
        llm: The language model client; built from `settings` when omitted.

    Returns:
        The configured FastAPI application.
    """
    
    settings = settings or HostSettings()
    llm_client = llm or make_llm(settings)

    def build(h: McpHub, model: OpenAICompatProvider) -> Runtime:
        return Runtime(settings, h, model, Agent(h, model, settings))

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        if hub is not None:
            app.state.runtime = build(hub, llm_client)
            yield
            return
        async with McpHub.from_settings(settings) as connected:        # fails fast
            app.state.runtime = build(connected, llm_client)
            log.info("api ready", extra={"servers": connected.status})
            yield

    app = FastAPI(title="Logistic agent host", version="0.4.0", lifespan=lifespan)
    app.add_middleware(RequestIdMiddleware)
    
    # Chat
    @app.post("/v1/chat", response_model=ChatResponse)
    async def chat(body: ChatRequest, request: Request) -> ChatResponse:
        rt = _runtime(request)
        # 1. Validate the user's message
        message = _clean_message(body.message, rt.settings.max_message_chars)
        # 2. Continue an existing conversation, or start a new one
        thread_id = body.thread_id or uuid.uuid4().hex
        # 3. One running answer per thread (409 if busy), then run the agent and return its answer
        lock = _get_free_lock(rt, thread_id)
        try:
            async with lock:
                return await _answer(rt, thread_id, message)
        finally:
            rt.locks.pop(thread_id, None)         # nobody waits on a lock (a busy thread gets 409), so drop it

    # Threads
    @app.get("/v1/threads/{thread_id}", response_model=ThreadResponse)
    async def get_thread(thread_id: str, request: Request) -> ThreadResponse:
        rt = _runtime(request)
        values = await rt.agent.thread_values(thread_id)
        if values is None:
            raise HTTPException(404, "unknown thread")
        return ThreadResponse(
            thread_id=thread_id, messages=[Message(**m) for m in values.get("messages", [])],
            pending_clarification=await rt.agent.pending_clarification(thread_id),
            citations=values.get("citations", []), evidence=values.get("evidence", []))

    # Health
    @app.get("/healthz", response_model=Health)
    async def healthz() -> Health:
        return Health()

    @app.get("/readyz", response_model=Ready)
    async def readyz(request: Request):
        rt = _runtime(request)
        pings = await rt.hub.ping()
        servers = {name: Component(ok=reason is None, error=reason) for name, reason in pings.items()}
        llm_ping = getattr(rt.llm, "ping", None)
        llm_state = Component(ok=(reason := await llm_ping()) is None, error=reason) if llm_ping else None
        down = [n for n, c in servers.items() if not c.ok]
        if (llm_state and not llm_state.ok) or (down and not rt.settings.allow_degraded) or len(down) == len(servers):
            status = "unavailable"
        else:
            status = "degraded" if down else "ready"
        body = Ready(status=status, servers=servers, llm=llm_state)
        return JSONResponse(body.model_dump(), status_code=503 if status == "unavailable" else 200)

    # Web UI
    @app.get("/", include_in_schema=False)
    async def index() -> FileResponse:
        return FileResponse(WEB_DIR / "index.html", headers=UI_HEADERS)

    app.mount("/static", StaticFiles(directory=WEB_DIR), name="static")
    return app


# === Request helpers ===

async def _answer(rt: Runtime, thread_id: str, message: str) -> ChatResponse:
    """Run the agent for one user message and return its final answer."""
    started = time.perf_counter()
    
    try:
        if await rt.agent.pending_clarification(thread_id) is not None:
            result = await rt.agent.resume(thread_id, message)       # the message answers the agent's question
        else:
            result = await rt.agent.ask(message, thread_id)
    except LLMError as exc:
        log.warning("llm failed", extra={"thread_id": thread_id, "error": str(exc)[:500]})
        raise HTTPException(502, "The language model could not produce a usable result. Try rephrasing the question.")
    except Exception:
        log.exception("chat failed", extra={"thread_id": thread_id})
        raise HTTPException(500, "Something went wrong. Please try again.")
    
    elapsed_ms = round((time.perf_counter() - started) * 1000, 1)
    log.info("chat answered", extra={"thread_id": thread_id, "elapsed_ms": elapsed_ms,
                                     "iterations": result.iterations, "tool_calls_used": result.tool_calls_used,
                                     "limit_hit": result.limit_hit})
    
    return ChatResponse(
        thread_id=thread_id, answer=result.answer, clarification=result.clarification,
        citations=result.citations, evidence=result.evidence, errors=result.errors,
        limit_hit=result.limit_hit, iterations=result.iterations, tool_calls_used=result.tool_calls_used,
        elapsed_ms=elapsed_ms)


def _clean_message(raw_message: str, max_chars: int) -> str:
    """Strip spaces and reject empty or too-long messages (HTTP 422)."""
    message = raw_message.strip()
    if not message:
        raise HTTPException(422, "message is empty")
    if len(message) > max_chars:
        raise HTTPException(422, f"message is longer than {max_chars} characters")
    return message

def _get_free_lock(rt: Runtime, thread_id: str) -> asyncio.Lock:
    """Return the thread's lock, or raise HTTP 409 if it is already held."""
    
    lock = rt.locks.get(thread_id)

    if lock is None:
        lock = asyncio.Lock()
        rt.locks[thread_id] = lock

    if lock.locked():
        raise HTTPException(
            409,
            "this conversation is still answering the previous message"
        )

    return lock
