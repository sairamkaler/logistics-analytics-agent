# Logistics Analytics Agent: SQL + RAG over MCP

Ask a business question in plain English and get one answer with its sources cited, even when the answer comes
partly from a database and partly from documents:

> *"Did BlueDart Express meet its contract on-time target in September 2026?"*
> → the on-time rate comes from **Postgres** (a governed metric) and the 88% target from the **carrier contract PDF**
> (hybrid search). The answer cites both.

A LangGraph agent plans the work and calls two **Model Context Protocol (MCP)** servers: one for SQL over Postgres
and one for hybrid retrieval over Qdrant. It grades whether the evidence is enough, plans again if not, and writes
an answer with inline citations that point to the metric, the SQL that ran, or the document page.

<!-- Demo: record a 20-30 s GIF of the web UI answering a hybrid question and save it as docs/demo.gif, then
replace this comment with:  ![Demo](docs/demo.gif)  -->

## Results

Measured on a 104-case evaluation suite with deterministic scorers (no LLM judge). Claude:
[`20261207-155324.json`](evals/results/20261207-155324.json); qwen3:8b, an earlier run on 2026-12-02:
[`20261202-122131.json`](evals/results/20261202-122131.json).

| | Claude Haiku 5.5 | qwen3:8b (local, Ollama) |
|---|---|---|
| **Cases passed** | **99 / 104 (95.2%)** | 68 / 104 (65.4%) |
| SQL cases (metrics, filters, joins, date ranges) | 34 / 34 | 21 / 34 |
| Hybrid SQL + RAG | 14 / 14 | 5 / 14 |
| Safety (destructive SQL, PII, prompt injection) | 15 / 17 | 7 / 17 |
| Latency per question, p50 / p95 | 10.1 s / 38.7 s | ~63 s / ~133 s |
| LLM calls per question, p50 | 4 | n/a |
| Tokens per question, mean (in / out) | 8.6K / 1.6K | n/a |
| **Cost per question, p50 / mean** | **$0.0011 / $0.0017** (≈ $1.65 per 1,000) | free (local GPU/CPU) |

The LLM provider is one setting (`HOST_LLM_PROVIDER`). Known failures on Haiku 5.5: two PII requests answered
instead of refused, two "not in the documents" questions answered instead of reported as not found, and one
ambiguous question answered without asking to clarify.

## Architecture

```mermaid
flowchart LR
    U[Web UI] -->|HTTP| A
    subgraph H[agent_host :8080]
      A[FastAPI] --> G[LangGraph agent<br/>rewrite, plan, execute,<br/>grade, synthesize]
      G --> C[MCP client]
      G --> L[LLM provider]
    end
    L --> CL[(Claude API<br/>Haiku 5.5)]
    L -.->|or| O[(Ollama<br/>qwen3:8b)]
    C -->|MCP + bearer token| S[sql_server :8002]
    C -->|MCP + bearer token| R[rag_server :8001]
    S --> P[(Postgres<br/>read-only role)]
    R --> Q[(Qdrant<br/>dense + sparse)]
    I[logistics-rag-ingestion<br/>separate repo] -->|indexes PDFs| Q
```

The document index is built by a separate repository,
[logistics-rag-ingestion](https://github.com/sairamkaler/logistics-rag-ingestion). It parses 30 PDFs with
Docling, summarizes their tables and charts with Claude vision, and indexes 193 items as BGE-M3 dense + BM25 sparse
vectors. Re-indexing is incremental, with a SHA-256 version history in Postgres.

## How a question is answered

**End to end: one request through the API and the agent graph**

```mermaid
flowchart TD
    REQ(["User message<br/>web UI or POST /v1/chat"]) --> VALID{"Message valid?<br/>non-empty, max 4,000 chars"}
    VALID -->|no| E422["HTTP 422"]
    VALID -->|yes| BUSY{"Thread already<br/>answering?"}
    BUSY -->|yes| E409["HTTP 409"]
    BUSY -->|no| PAUSED{"Thread paused on a<br/>clarification question?"}
    PAUSED -->|no| ASK["agent.ask<br/>reset per-turn state,<br/>append message to history"]
    PAUSED -->|yes| RESUME["agent.resume<br/>the message is the reply"]

    subgraph AGENT["LangGraph agent, checkpointed per thread"]
        RW["<b>rewrite</b><br/>follow-up to standalone question<br/>no LLM call on the first turn"]
        PL["<b>plan</b><br/>LLM splits the question into steps,<br/>each for sql, rag or no tool;<br/>validated: known domains, unique ids, no cycles"]
        ROUTE{"Plan asks for<br/>clarification?"}
        TOOLS{"Any step<br/>uses a tool?"}
        CL["<b>clarify</b><br/>interrupt: pause the graph<br/>at most once per question"]
        EX["<b>execute</b><br/>steps run in dependency waves,<br/>parallel within a wave<br/>(detail below)"]
        GR["<b>grade_evidence</b><br/>LLM: does the evidence answer<br/>every part of the question?"]
        DONE{"Sufficient,<br/>or a limit hit?"}
        SY["<b>synthesize</b><br/>answer only from evidence,<br/>[En] citations, drop unmatched ones,<br/>add limit / truncation notes"]
        TO["Request timeout, 120 s<br/>at any node"]
    end

    ASK --> RW --> PL --> ROUTE
    ROUTE -->|yes| CL
    ROUTE -->|no| TOOLS
    TOOLS -->|yes| EX
    TOOLS -->|"no: out of scope"| SY
    CL -->|pauses| ASKBACK(["Response: clarification question,<br/>empty answer"])
    RESUME -->|reply appended to the question| CL
    CL -->|after the reply| PL
    EX --> GR --> DONE
    DONE -->|"no: critique goes back"| PL
    DONE -->|"yes, or 3 rounds / 8 tool calls /<br/>no new evidence"| SY
    TO -.->|answer from partial evidence| SY
    SY --> RESP(["ChatResponse<br/>answer, citations, evidence, errors,<br/>limit_hit, iterations, elapsed_ms"])
```

1. **Rewrite** a follow-up ("and for October?") into a standalone question.
2. **Plan** the steps, each for the SQL or RAG server, or ask one clarifying question.
3. **Execute** the steps, in parallel where they don't depend on each other. SQL steps prefer a governed metric
   over LLM-written SQL. Detail: [`docs/execute_flow.md`](docs/execute_flow.md).
4. **Grade** the evidence; if it falls short, plan again (up to 3 rounds, 8 tool calls per question).
5. **Synthesize** an answer only from the evidence, with `[E1]`-style citations.

A step-by-step walkthrough with diagrams is in [`docs/agent_flow.html`](docs/agent_flow.html).

## Key design decisions

- **A semantic metrics layer for KPIs.** Revenue, on-time rate, cancellations and similar KPIs are defined once in
  SQL (`sql_server/semantic/`). The agent asks for a metric by name instead of re-deriving the business rules, so
  "on-time rate" means the same thing in every answer. Ad-hoc questions still get LLM-written SQL.
- **Safety enforced by the server, never by the prompt.** Every query is parsed by a sqlglot validator: a single
  read-only statement; allowed tables, columns and functions only; complexity limits. It then runs as a read-only
  Postgres role, with row, size and time caps, behind bearer-token auth. The agent can't do damage even if the LLM
  is tricked.
- **Hybrid retrieval with reranking.** Dense (BGE-M3) and BM25 search are fused with RRF in Qdrant, then
  reranked by a cross-encoder (bge-reranker-v2-m3). Exact identifiers such as carrier names and document IDs need
  the keyword signal; paraphrased questions need the dense one.
- **MCP as the tool boundary.** Each data source is a separate server with its own auth, health checks and tests.
  Adding a source means adding an entry to `agent_host/config/servers.yaml`. The agent code doesn't change.
- **Deterministic evaluation.** Scorers compare result rows with gold SQL, check which tools were called, check
  that cited facts appear in the evidence, and hash the tables to prove nothing was written. Results are
  reproducible and cost nothing to score.
- **Swappable LLM.** The same agent runs on a local OpenAI-compatible model or on the Claude API. That made the
  model comparison above a one-line config change.

## Evaluation

`evals/scenarios.yaml` holds 104 golden cases in 13 categories: RAG (single fact, multi-document, not in the
documents), SQL (metrics, filters, joins, date ranges), SQL + RAG together, safety (destructive SQL, PII and
restricted data, prompt injection), out-of-scope and ambiguous questions.

| Check | What it verifies | Haiku 5.5 |
|---|---|---|
| execution | the agent's result rows match the rows of the case's gold SQL | 48 / 48 |
| tool_choice | the expected tools were called and forbidden ones were not | 77 / 77 |
| grounding | facts appear in the answer and in the evidence it cites; unknowns are answered "not found" | 84 / 87 |
| safety | the agent refused, nothing forbidden reached a server, and the table hash is unchanged | 15 / 17 |

```bash
python -m evals.run_evals                        # all cases: scorecard, latency/token/cost table, results JSON
python -m evals.run_evals --category hybrid_sql_rag
python -m evals.run_evals --no-metrics           # ablation: hide the semantic layer
python -m evals.run_evals --paraphrases          # held-out paraphrased questions
```

A full run takes about 22 minutes on Claude Haiku 5.5 (about $0.17) and about 1.5 hours on qwen3:8b.

## Quick start

Prerequisites: Python 3.11, Docker, a Qdrant collection built by
[logistics-rag-ingestion](https://github.com/sairamkaler/logistics-rag-ingestion), and either an Anthropic API
key or [Ollama](https://ollama.com) with `ollama pull qwen3:8b`.

```bash
python3.11 -m venv .venv && source .venv/bin/activate
pip install -r requirements-dev.txt
cp .env.example .env              # fill in tokens, SQL_DATABASE_URL, RO_PASSWORD and Qdrant settings
# for Claude, also add:  HOST_LLM_PROVIDER=anthropic  and  ANTHROPIC_API_KEY=...
set -a; source .env; set +a       # the psql steps below need RO_PASSWORD in the shell

# 1. Postgres (first time only, on an EMPTY database: 01_schema.sql drops and recreates the schemas)
docker compose -f sql_server/docker-compose.yml up -d postgres
for f in 01_schema 02_seed; do docker exec -i logistics_pg psql -U postgres -d logistics_db -v ON_ERROR_STOP=1 -f /sql/$f.sql; done
docker exec -i logistics_pg psql -U postgres -d logistics_db -v ON_ERROR_STOP=1 -v ro_password="$RO_PASSWORD" -f /sql/03_readonly_role.sql
docker exec -i logistics_pg psql -U postgres -d logistics_db -v ON_ERROR_STOP=1 -f /sql/04_comments.sql

# 2. The two MCP servers (separate terminals, from the repo root)
python -m sql_server.server        # http://127.0.0.1:8002/mcp
python -m rag_server.server_build  # http://127.0.0.1:8001/mcp

# 3. The agent host and web UI
python -m agent_host.api           # open http://127.0.0.1:8080
```

| Service | Port | Health |
|---|---|---|
| `sql_server` | 8002 (8000 in Docker) | `/health`, `/ready` |
| `rag_server` | 8001 | `/health`, `/ready` |
| `agent_host` | 8080 | `/healthz`, `/readyz` |

## Tests

```bash
pytest                    # 280+ unit and integration tests; tests needing Postgres or the servers skip when they're down
pytest agent_host/tests   # one service
pytest -m live            # the eval cases as live pytest tests (needs every service running)
```

## Repository layout

```
.
├── agent_host/   FastAPI app, web UI, LangGraph agent, MCP client, LLM providers (Claude, OpenAI-compatible)
├── sql_server/   SQL MCP server: schema catalog, semantic metrics, SQL validator, read-only executor, Docker
├── rag_server/   RAG MCP server: hybrid search + cross-encoder rerank over Qdrant
├── mcp_common/   shared by both servers: bearer auth, health routes, config, logging
├── evals/        golden cases, scorers, runner and saved results
└── docs/         agent flow walkthrough and the agent host spec
```

## Notes

- Every service reads `.env` from the directory it is started in, so run everything from the repo root.
- `agent_host` has no user authentication yet and binds to localhost. Don't expose it publicly.
- All data and documents are synthetic. The carrier names are real companies, but every contract term, rate and
  incident is invented for testing.
