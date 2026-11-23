"""Pure ASGI middleware (BaseHTTPMiddleware would interfere with streaming responses)."""
from __future__ import annotations

import logging
import re
import time
import uuid

from ..logging_setup import request_id

log = logging.getLogger("agent_host.http")
_VALID_ID = re.compile(r"^[A-Za-z0-9._-]{1,64}$")


class RequestIdMiddleware:
    """Give every HTTP request an id and log one line per request.

    A well-formed incoming X-Request-ID is reused; otherwise a new id is generated. The id is
    returned in the X-Request-ID response header and stamped on every log line of the request.
    """

    def __init__(self, app) -> None:
        """Wrap the given ASGI app."""
        self.app = app

    async def __call__(self, scope, receive, send) -> None:
        """Handle one ASGI connection; non-HTTP scopes pass through untouched."""
        if scope["type"] != "http":
            return await self.app(scope, receive, send)
        supplied = dict(scope["headers"]).get(b"x-request-id", b"").decode("latin-1")
        rid = supplied if _VALID_ID.match(supplied) else uuid.uuid4().hex[:16]
        token = request_id.set(rid)
        started = time.perf_counter()
        status = 0

        async def send_with_id(message) -> None:
            """Record the status and add the X-Request-ID header to the response start."""
            nonlocal status
            if message["type"] == "http.response.start":
                status = message["status"]
                message = {**message, "headers": [*message.get("headers", []), (b"x-request-id", rid.encode())]}
            await send(message)

        try:
            await self.app(scope, receive, send_with_id)
        finally:
            log.info("request", extra={"method": scope["method"], "path": scope["path"], "status": status,
                                       "latency_ms": round((time.perf_counter() - started) * 1000, 1)})
            request_id.reset(token)
