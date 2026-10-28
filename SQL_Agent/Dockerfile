# Build from the repo root:  docker compose -f SQL_Agent/docker-compose.yml build
FROM python:3.11-slim

ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
WORKDIR /app

# The SQL server needs mcp 2.x; do not use the root requirements.txt (RAG server, mcp 1.x).
COPY SQL_Agent/requirements.txt SQL_Agent/requirements.txt
RUN grep -v '^pytest' SQL_Agent/requirements.txt > /tmp/req.txt \
    && pip install --no-cache-dir -r /tmp/req.txt

COPY mcp_common/__init__.py mcp_common/__init__.py
COPY mcp_common/auth.py mcp_common/auth.py
COPY SQL_Agent/ SQL_Agent/

RUN useradd --system --uid 10001 app
USER app

EXPOSE 8000
CMD ["python", "-m", "SQL_Agent.server"]
