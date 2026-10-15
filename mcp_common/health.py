import logging

from starlette.applications import Starlette
from starlette.concurrency import run_in_threadpool
from starlette.requests import Request
from starlette.responses import JSONResponse
from starlette.routing import Route

logger = logging.getLogger(__name__)


def add_health_routes(app: Starlette, retriever) -> None:
    """Add /health (liveness) and /ready (readiness) to the app."""

    async def health(request: Request) -> JSONResponse:
        return JSONResponse({"status": "ok"})

    async def ready(request: Request) -> JSONResponse:
        try:
            # check_ready() blocks, so run it off the event loop.
            details = await run_in_threadpool(retriever.check_ready)
        except Exception as error:
            logger.warning("Readiness check failed: %s", error)
            return JSONResponse(
                {"status": "unavailable", "error": str(error)},
                status_code=503,
            )
        return JSONResponse({"status": "ready", **details})

    app.router.routes.append(Route("/health", health, methods=["GET"]))
    app.router.routes.append(Route("/ready", ready, methods=["GET"]))