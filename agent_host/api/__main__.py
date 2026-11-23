"""Run the agent host API server with uvicorn.

Usage: python -m agent_host.api  ->  http://127.0.0.1:8080  (UI at /, API docs at /docs)
"""
import uvicorn

from ..logging_setup import configure_logging
from ..settings import HostSettings
from .app import create_app

if __name__ == "__main__":
    settings = HostSettings()
    configure_logging(settings.log_level)
    uvicorn.run(create_app(settings), host=settings.api_host, port=settings.api_port,
                log_config=None, access_log=False)       # our middleware logs each request as JSON
