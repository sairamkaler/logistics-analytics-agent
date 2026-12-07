# agent_host

The host that answers questions: **web UI / HTTP API -> LangGraph agent -> MCP client -> MCP servers** (`sql`, `rag`).
Spec and milestone plan: [`docs/agent_host_spec.md`](../docs/agent_host_spec.md). Run commands from the repository root.

```
agent_host/
  settings.py          HOST_* settings (pydantic-settings): LLM, limits, API
  logging_setup.py     structured JSON logging, request-id stamping
  config/servers.yaml  one entry per MCP server: url, auth env var, timeout, expected_tools, routing hint
  mcp_client/          connect to every server, validate tools, call with timeout/retry/latency logging
  llm/provider.py      OpenAI-compatible LLM client (Ollama qwen3:8b default): complete, JSON repair-retry
  agent/               Milestones 2-3: LangGraph flow (nodes/), SQL path, tool calls (tool_calls.py), evidence and citations
  api/                 Milestone 4: FastAPI app, response models, request-id middleware
  web/                 the browser UI (plain HTML/CSS/JS, no build step), served by the API
  scripts/             CLIs: chat.py (full agent)
  tests/               unit tests (scripted LLM, canned MCP results) + live acceptance tests
```

## Run
```
python -m agent_host.api                       # UI + API on http://127.0.0.1:8080
python -m agent_host.scripts.chat "Total freight revenue for September 2026?" --trace
HOST_ALLOW_DEGRADED=true python -m agent_host.api                                      # start with a server down
pytest agent_host/tests                         # live tests skip themselves when Ollama/servers are not running
```
Tokens come from `SQL_AUTH_TOKEN` and `MCP_AUTH_TOKEN` in the environment or `.env` (see [`.env.example`](../.env.example)).
Adding a server (e.g. weather) = one new entry in `servers.yaml`.

## Milestone 2: the agent

```
python -m agent_host.scripts.chat "Total freight revenue for September 2026?" --trace
```

```mermaid
flowchart TD
    S([question]) --> R[rewrite<br/>follow-up to standalone question]
    R --> P[plan<br/>steps with tool_domain and depends_on]
    P -->|ambiguous, asked once| C[clarify<br/>LangGraph interrupt]
    C --> P
    P -->|only none steps: declined| Y
    P --> E[execute<br/>independent steps in parallel,<br/>several tool rounds per step]
    E --> G[grade_evidence]
    G -->|insufficient and under limits| P
    G -->|sufficient or limit hit| Y[synthesize<br/>answer only from evidence, inline n citations]
    Y --> F([answer + citations])
```

- **plan** splits the question into `PlanStep`s (`rag`, `sql`, or `none` when no source can answer; any server name from `servers.yaml` works, so a weather server needs no code change). Steps with `depends_on` wait for those steps and see their evidence.
- **execute** runs ready steps concurrently. Inside a step the LLM may take several rounds, so `list_metrics` can be followed by `get_metric`. A failed call gets another round so the LLM can correct its arguments from the error message. Discovery calls are scratch work; only `search_documents`, `get_metric` and `execute_readonly_sql` produce `Evidence` (see `agent/evidence.py`).
- **grade_evidence** loops back to `plan` with a critique when the evidence is not enough, and stops when a round finds nothing new.
- **synthesize** answers only from the numbered evidence; `[En]` (e.g. `[E1]`) maps to its provenance (document id, executed SQL, or metric + params). Truncated results and hit limits are stated in the answer. With no evidence it says so without asking the LLM to write an answer. A plan of only `none` steps (greetings, general knowledge) with no evidence collected gets a fixed "I cannot answer this request" reply: the LLM never answers without evidence.
- **Limits** (`HOST_MAX_ITERATIONS`=3, `HOST_MAX_TOOL_CALLS`=8, `HOST_REQUEST_TIMEOUT_SECONDS`=120): on any limit the agent answers from the partial evidence and says so. After a timeout, writing that answer gets at most `HOST_SYNTH_GRACE_SECONDS`=60 more.
- **Clarification:** if a required detail is missing, `Agent.ask()` returns `clarification`; pass the user's reply to `Agent.resume(thread_id, reply)`.

## Milestone 3: the SQL path

SQL steps (`tool_domain: sql`, when the server offers `list_metrics`, `get_metric`, `describe_tables`, `execute_readonly_sql`) skip the generic loop and use `agent/sql_path.py`:

1. `list_metrics` (cached, `HOST_CATALOG_TTL_SECONDS`) gives the metric and dimension catalog.
2. **One LLM decision per attempt** (`SqlPlan`): a metric request, or, when no metric fits, `use_metric=false`. Then `describe_tables` is fetched (cached) and the LLM writes one `SELECT`.
3. **Checked before any tool call**, so mistakes cost no round trip: unknown metric, a filter the metric does not have or a value outside its allowed list (a breakdown is the metric's `group_by` option, limited to the dimensions the metric lists), missing or reversed dates, `SELECT *`, multiple statements.
4. **A metric needs a real period.** The LLM must quote the words of the question that name it (`period_quote`); a quote that is not in the question, or is not a period ("shipments table", "up to today"), is rejected, so all-time questions go to SQL instead of getting an invented date window. A partial quote is fine when the question as a whole names the period (`so far` in "in 2026 so far").
5. If the server returns an error the LLM can fix (`INVALID_ARGUMENT`, `INVALID_OBJECT`, `PERMISSION_DENIED`, `TABLE_NOT_ALLOWED`, ...), it sees the error text and tries again, up to `HOST_SQL_MAX_RETRIES`=2 times. Errors rewording cannot fix (`DB_UNAVAILABLE`, `INTERNAL_ERROR`) are not retried.

All tool calls count toward `HOST_MAX_TOOL_CALLS`. No EXPLAIN, no example retrieval.

## Milestone 4: HTTP API and web UI

```
python -m agent_host.api          # http://127.0.0.1:8080  (UI at /, OpenAPI docs at /docs)
```
Needs the two MCP servers and Ollama running; it fails fast, naming the server, like the CLI. Open the URL, type a question, wait for the answer, and click the `[En]` citations that open the source (document id, executed SQL, or metric + parameters).

| Endpoint | |
|---|---|
| `POST /v1/chat` | body `{message, thread_id?}` -> one JSON response `{thread_id, answer, clarification, citations, evidence, errors, limit_hit, iterations, tool_calls_used, elapsed_ms}` once the agent has finished. Send the returned `thread_id` to continue; if `clarification` is set, the next message in that thread is the user's answer. `409` while that thread is still answering; `502` if the language model fails; `500` for anything unexpected (no internals in the message). |
| `GET /v1/threads/{id}` | messages, pending clarification, citations and evidence of the latest answer |
| `GET /healthz` | liveness |
| `GET /readyz` | pings both MCP servers and the LLM; `503` if not ready (`degraded` + `200` when `HOST_ALLOW_DEGRADED` and some servers are down) |

Every response carries `X-Request-ID` (an incoming one is honoured if sane) and every log line of the request is stamped with it. The UI is plain HTML/CSS/JS under `web/` (no build step) and is served with a strict Content-Security-Policy; model and tool text is only ever inserted as text nodes.

**Not built yet (deferred in the spec):** authentication, rate limiting, persistent threads (they live in memory and are lost on restart). Anyone who can reach the port can use it and read a thread whose id they know, so keep it on localhost.
