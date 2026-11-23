"""Exceptions raised by the host-side MCP client."""


class McpClientError(Exception):
    """Base class for host-side MCP client errors."""


class ServerStartupError(McpClientError):
    """A server could not be reached or is missing expected tools.

    Attributes:
        server: Name of the server that failed.
        missing_tools: Expected tools the server did not offer; empty for connection failures.
    """

    def __init__(self, server: str, message: str, missing_tools: list[str] | None = None) -> None:
        super().__init__(f"[{server}] {message}")
        self.server = server
        self.missing_tools = missing_tools or []
