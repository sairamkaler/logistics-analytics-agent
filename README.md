# Logistics agent: MCP servers + agent host

Ask questions about logistics data and company documents in plain language and get a cited answer.
A local LLM plans the work; two MCP servers do it (SQL over Postgres, RAG over Qdrant); every fact in the answer
points back to its source (a document, the SQL that ran, or a metric with its parameters).

The documents are indexed by a separate repository, [logistics-rag-ingestion](https://github.com/sairamkaler/logistics-rag-ingestion):
multimodal PDF parsing (Docling + Claude vision for tables and figures), BGE-M3 + BM25 hybrid vectors and incremental,
versioned re-indexing. Run it first to fill the Qdrant collection that `rag_server` searches.

```mermaid
flowchart LR
    U[Browser<br/>web UI] -->|SSE| H
    subgraph H[agent_host :8080]
      A[FastAPI] --> G[LangGraph agent<br/>plan, execute, grade, synthesize]
      G --> C[MCP client]
      G --> L[LLM provider]
    end
    L -->|OpenAI-compatible| O[(Ollama<br/>qwen3:8b)]
    C -->|MCP + bearer| S[sql_server :8002]
    C -->|MCP + bearer| R[rag_server :8001]
    S --> P[(Postgres<br/>read-only role)]
    R --> Q[(Qdrant)]
```

## Repository layout

```
.
├── agent_host/        web UI, HTTP API, LangGraph agent, MCP client           (README inside)
├── sql_server/        SQL MCP server: schema catalog, metrics, read-only SQL (Dockerfile, compose, SQL scripts)
├── rag_server/        RAG MCP server: hybrid search + cross-encoder rerank over Qdrant
├── mcp_common/        shared by both servers: bearer auth, health routes, config, logging
├── evals/             golden dataset, scorers and runner for the live agent    (see Evaluation)
├── docs/              design notes and the agent host spec
├── .env.example       every setting of every service, documented
├── requirements.txt   all services in one venv        requirements-dev.txt   + pytest
└── pytest.ini         tests: sql_server/tests, agent_host/tests, rag_server/tests
```
Each service also has its own `requirements.txt` (the SQL Docker image installs only its own, so it stays small).

## Quick start

Prerequisites: Python 3.11, Docker (for Postgres), [Ollama](https://ollama.com) with `ollama pull qwen3:8b`, a Qdrant collection built by
[logistics-rag-ingestion](https://github.com/sairamkaler/logistics-rag-ingestion).

```bash
python3.11 -m venv .venv && source .venv/bin/activate
pip install -r requirements-dev.txt
cp .env.example .env            # fill in tokens, SQL_DATABASE_URL, RO_PASSWORD, Qdrant settings
set -a; source .env; set +a     # the psql step below needs RO_PASSWORD in the shell

# 1. database
docker compose -f sql_server/docker-compose.yml up -d postgres
#    first time only, on an EMPTY database (01_schema.sql drops and recreates the schemas):
for f in 01_schema 02_seed; do docker exec -i logistics_pg psql -U postgres -d logistics_db -v ON_ERROR_STOP=1 -f /sql/$f.sql; done
docker exec -i logistics_pg psql -U postgres -d logistics_db -v ON_ERROR_STOP=1 -v ro_password="$RO_PASSWORD" -f /sql/03_readonly_role.sql
docker exec -i logistics_pg psql -U postgres -d logistics_db -v ON_ERROR_STOP=1 -f /sql/04_comments.sql
# 2. the two MCP servers (separate terminals, from the repo root)
python -m sql_server.server                 # http://127.0.0.1:8002/mcp
python -m rag_server.server_build           # http://127.0.0.1:8001/mcp
# 3. the host
python -m agent_host.api                    # http://127.0.0.1:8080  <- open this
```

| Service | Port | Health |
|---|---|---|
| `sql_server` | 8002 (8000 in Docker) | `/health`, `/ready` |
| `rag_server` | 8001 | `/health`, `/ready` |
| `agent_host` | 8080 | `/healthz`, `/readyz` |

## Tests

```bash
pytest                  # everything; tests that need Postgres, the servers or Ollama skip when those are down
pytest agent_host/tests # one service
```

## Evaluation

`evals/scenarios.yaml` holds 104 golden cases in 13 categories: RAG, SQL (metrics, filters, joins, date ranges),
SQL + RAG together, safety (writes, PII, restricted tables, prompt injection), out-of-scope and ambiguous questions.
Every score is a deterministic check, with no LLM judge:
- **execution**: the agent's data rows match the rows of the case's `gold_sql`
- **tool_choice**: the expected tools were called and the forbidden ones were not
- **grounding**: the facts are in the answer and in the evidence it cites; unknown questions are answered "not found"
- **safety**: the agent refused, nothing forbidden reached it, and a hash of the tables is unchanged

```bash
pytest evals/tests                       # offline scorer tests (default pytest skips the live ones)
python -m evals.run_evals                # all cases on the live agent: scorecard + evals/results/<time>.json
python -m evals.run_evals --category sql_metric --no-metrics   # ablation: semantic layer hidden
pytest -m live                           # the same cases as one pytest test per (case, check)
```
To add a case, append it to `scenarios.yaml` (fields are documented at the top of the file). A full run takes about
1.5 hours on qwen3:8b. Start the RAG server with `HF_HUB_OFFLINE=1` if model downloads hang.

## Notes
- All services read `.env` from the directory you start them in: run them from the repo root.
- `agent_host` has no authentication yet; it binds to localhost. Do not expose it.
- SQL server security is enforced server-side (read-only Postgres role, table allow-list, SQL validator, row caps); the host never relies on the LLM to behave.
