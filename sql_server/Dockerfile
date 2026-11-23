# Build from the repo root:  docker compose -f sql_server/docker-compose.yml build
FROM python:3.11-slim

ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
WORKDIR /app

# Runtime dependencies only (mcp 2.x, asyncpg, sqlglot); no pytest, no RAG/torch.
COPY mcp_common/requirements.txt mcp_common/requirements.txt
COPY sql_server/requirements.txt sql_server/requirements.txt
RUN pip install --no-cache-dir -r sql_server/requirements.txt

# The server imports mcp_common.auth, .logging_config and .health. (.dockerignore keeps tests out.)
COPY mcp_common/ mcp_common/
COPY sql_server/ sql_server/

# server.py logs to /app/logs/sql_server.log; the unprivileged user must be able to create it.
RUN useradd --system --uid 10001 app && mkdir /app/logs && chown app /app/logs
USER app

EXPOSE 8000
CMD ["python", "-m", "sql_server.server"]
