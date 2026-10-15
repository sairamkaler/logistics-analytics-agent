import hmac
from starlette.responses import JSONResponse

PUBLIC_PATHS = ("/health", "/ready")


class BearerAuthMiddleware:
    """Require 'Authorization: Bearer <token>' on every request except health checks."""

    def __init__(self, app, token, skip_paths=PUBLIC_PATHS):
        
        if not token:
            raise ValueError("MCP_AUTH_TOKEN must be set")
        
        self.app = app
        self.token = token.encode()
        self.skip_paths = skip_paths

    def is_authorized(self, scope):
        headers = dict(scope["headers"])
        auth_header = headers.get(b"authorization", b"")
        prefix = b"bearer "

        if not auth_header.lower().startswith(prefix):
            return False

        supplied_token = auth_header[len(prefix):].strip()
        return hmac.compare_digest(supplied_token, self.token)
   
    async def __call__(self, scope, receive, send):
        
        # Only HTTP/WebSocket requests to non-public paths need a token
        needs_auth = scope["type"] in ("http", "websocket") and scope["path"] not in self.skip_paths

        if not needs_auth or self.is_authorized(scope):
            return await self.app(scope, receive, send)

        if scope["type"] == "websocket":
            return await send({"type": "websocket.close", "code": 1008})

        response = JSONResponse(
            {"error": {"error_type": "unauthorized", "message": "Missing or invalid bearer token.", "retryable": False}},
            status_code=401,
            headers={"WWW-Authenticate": "Bearer"},
        )
        await response(scope, receive, send)