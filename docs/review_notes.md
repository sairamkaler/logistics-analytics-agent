# Review Notes

Bugs and risks found during the documentation pass but not fixed.
There is one section per file, named by its repo-relative path. Line numbers match the file as it was when it was reviewed.

Tags: [Certain], [Likely], [Guessing]

## agent_host/agent/nodes/clarify.py

- L24: `reply = str(interrupt({"question": state["clarification"]}))` — an empty or whitespace reply still gets appended, so the question ends with "()". [Likely]

## agent_host/agent/nodes/execute.py

- L150: `budget = _Budget(left=settings.max_tool_calls - state.get("tool_calls_used", 0),` — if `tool_calls_used` is already above the max, `left` starts negative. `take()` then grants a negative count, which raises `left` and turns `calls_to_run` into a wrong slice. [Guessing]
- L265: `outcomes = await asyncio.gather(*step_tasks)` — there is no `return_exceptions`, so one step raising anything except `LLMError` fails the whole node and drops the evidence from the other steps. [Guessing]

## agent_host/agent/nodes/grade_evidence.py

- L60: `grade_result = await complete_structured(llm, GRADE_SYSTEM, user, GradeResult)` — the grader can return `sufficient=False` with the default empty critique, which sends the planner back with no guidance. Reproduced: plan.py:119 skips the re-plan block on an empty critique, so the round-2 planner prompt is identical to round 1 (no "Earlier results were not enough", no evidence so far). [Certain] **Fixed 2026-11-21:** grade_evidence.py now fills a default critique when the verdict is insufficient and the critique is blank; covered by test_agent.py::test_blank_critique_still_gives_planner_replan_context.

## agent_host/agent/nodes/plan.py

- L18: `log = logging.getLogger("agent_host.agent")` — the name is hard-coded, while the other nodes use `__name__`, so per-module log levels and filters skip this node. [Certain] Verified: nothing configures per-module levels or filters today (logging_setup.py only sets the root level), so the only current effect was that plan, rewrite and graph all logged as `"logger": "agent_host.agent"` and could not be told apart. **Fixed 2026-11-21:** now `__name__`.

## agent_host/agent/nodes/rewrite.py

- L16: `log = logging.getLogger("agent_host.agent")` — the name is hard-coded instead of `__name__`, as in plan.py, so per-module log config skips this node. [Certain] **Fixed 2026-11-21:** now `__name__`.
- L41: `return text.strip().strip('"')` — this also strips a real closing quote, so `What does "OTIF"` loses its last `"`. [Likely] Reproduced: the planner received `What does "OTIF`. **Fixed 2026-11-23:** only one pair of quotes that wraps the whole text is removed now. Covered by test_agent.py::test_rewrite_only_strips_a_wrapping_pair_of_quotes.

## agent_host/agent/nodes/synthesize.py

- L120: `numbers_to_check = cited_numbers or range(1, len(evidence) + 1)` — when the LLM call fails (L83), there are no citations, so every truncated item gets a "truncated" note added to the "could not write the answer" reply. [Likely] **Fixed 2026-11-23:** the LLM-failure reply now checks no evidence for truncation (synthesize.py L122–123). Covered by test_synthesize.py::test_llm_failure_reply_has_no_truncation_note.

## agent_host/agent/evidence.py

- L61: `content=chunk["text"],` — a chunk without a `text` key raises KeyError and crashes the whole execute node. [Guessing] Verified 2026-11-23: the KeyError is real (reproduced). But it does not crash the node: `run_step` (execute.py L227–241) catches it, so only that step fails, with the note "step … failed: KeyError: 'text'". The step loses every chunk from that call, including the good ones, plus any evidence it had already collected. Our RAG server can't send this today, because `Chunk.text` is required and retriever.py L171/L194 would raise first. Only a different or changed RAG server could trigger it. [Certain]
- L76: `content = f"{metric_name} ({unit}): {definition}\n{_format_table(payload)}"` — an unparseable or empty payload still becomes evidence (" (): "), so the step counts as successful. [Likely] Verified 2026-11-23: reproduced. A successful `get_metric` result with `data={}`, or with non-JSON text, becomes one Evidence with content `' (): \n'` and no note. The SQL path then returns it as the step's evidence (sql_path.py L428–430). A failed call can't get here, because `extract` returns early on `not result.ok`. Our SQL server can't send this today: `get_metric` always sets metric, definition and unit on success (server.py L279–281), and errors come back with `is_error=True`. Only a different or changed server could trigger it. [Certain]
- L99: `content=_format_table(payload),` — the same problem: an empty SQL payload gives evidence with empty content instead of a "no data" note. [Likely] Verified 2026-11-23: reproduced. A successful `execute_readonly_sql` result with `data={}`, or with non-JSON text, becomes one Evidence with content `''` and no note. Our server can't send that, because the executor always returns columns/rows/row_count/truncated (executor.py L54–57). A related case is reachable today, though: a valid query that matches no rows (`columns=["carrier","otif"], rows=[]`) gives content `'carrier | otif'`, a header line with nothing saying there were zero rows. The same applies to a zero-row `get_metric` result (L76). [Certain]

## agent_host/agent/graph.py

- L168: `patch = await self._synthesize(values)` — this runs after the request timeout with no timeout of its own, so a slow synthesis LLM call can hold the request open indefinitely. [Likely] Verified 2026-11-23: reproduced. With `request_timeout_seconds=0.5` and a synthesis call that takes 3 s, `ask` returned after 3.5 s with `limit_hit="timeout"`, so the request timeout is not a hard limit. It is not indefinite, though: `llm.complete` has no retries, and its httpx client has `llm_timeout_seconds` (120 s), so with the defaults a request can run for about 240 s, twice the configured limit. httpx counts its read timeout from the last byte received, so a server that keeps sending bytes slowly could keep it open longer. [Certain] **Fixed 2026-11-23:** after a timeout, synthesis gets at most `synth_grace_seconds` (default 60, `HOST_SYNTH_GRACE_SECONDS`). If it runs over, the answer is the "could not write the answer" reply plus the timeout note, with no citations (graph.py `_answer_from_partial`). Covered by test_agent.py::test_slow_synthesis_after_timeout_is_capped_by_grace.
- L24: `log = logging.getLogger("agent_host.agent")` — the name is hard-coded instead of `__name__`, as in plan.py and rewrite.py. [Certain] **Fixed 2026-11-21:** now `__name__`.

## agent_host/agent/render.py

- L38: `header += " TRUNCATED"  # the retriever had already shortened this content` — the comment is misleading: `truncated` is only set for SQL results that hit the row limit (evidence.py), never by the retriever. [Likely] **Fixed 2026-11-23:** verified that `truncated` is set only from the SQL server's payload (evidence.py L89 `get_metric`, L102 `execute_readonly_sql`). The comment now reads "the SQL server cut these rows at its row limit".
- L61: `return text if len(text) <= limit else text[:limit] + "…"` — a capped result is `limit + 1` characters long, so it slightly overshoots the cap. [Certain] **Fixed 2026-11-23:** now `text[:limit - 1] + "…"`, so a capped result is exactly `limit` characters. Prompts built in plan.py (hints, evidence previews) lose one character per capped line. Covered by test_render.py::test_one_line_cap_includes_ellipsis.

## agent_host/agent/schemas.py

- L103: `limit_hit: str | None = None          # iterations | tool_calls | timeout` — the comment leaves out "no_progress", which grade_evidence.py also sets. [Certain] **Fixed 2026-11-23:** comment now lists `iterations | tool_calls | no_progress | timeout`, matching api/schemas.py:27.
- L12: `class PlanStep(BaseModel):` — I deliberately added no docstrings to the LLM-facing models (PlanStep, PlanOutput, GradeResult, PlannedCall, RoutingDecision). Pydantic copies a class docstring into `model_json_schema()` (llm/provider.py:106), so a docstring would change the prompt. The same applies to the existing StepDecision (L45) and SqlPlan docstrings. [Certain]

## agent_host/agent/sql_path.py

- L28: `log = logging.getLogger("SQL_path.agent")` — this logger is outside the `agent_host` hierarchy. The root handlers and root level still apply, but any level or filter set on `agent_host` or `agent_host.agent` would miss it. No such config exists today, so there is no current effect. [Certain] **Fixed 2026-11-23:** now `__name__` (`agent_host.agent.sql_path`), as in plan.py, rewrite.py and graph.py. Nothing else referenced the old name.
- L37: `"INVALID_ARGUMENT", "PERMISSION_DENIED", "INVALID_OBJECT", "QUERY_TIMEOUT"}` — QUERY_TIMEOUT is retried as fixable, but the comment at the "can't be fixed" branch lists a timeout as unfixable, so the code and comment disagree. [Likely] **Fixed 2026-11-23:** the code was right and the comment was wrong. `QUERY_TIMEOUT` is the database's statement timeout, and the server's message tells the model to add filters, aggregate or reduce joins (executor.py L163–168), so retrying makes sense. A transport timeout arrives with no error code, and waiting for a pool connection arrives as `DB_UNAVAILABLE`, so neither is retried. The comment at L440 now says "transport timeout" and notes that QUERY_TIMEOUT is retried. No code change.
- L111: `return {"metrics": {m["name"]: m for m in data.get("metrics", [])}}` — this reads only `result.data`. If the server returns the catalog in `text` only, the catalog is empty and every metric is rejected as unknown, whereas evidence.py falls back to parsing `text`. [Guessing] Verified 2026-11-23: reproduced. A successful text-only result gives `{"metrics": {}}`. That is truthy, so the prompt shows an empty "Metrics:" list instead of "(metric catalog unavailable: write SQL)", and any metric plan fails as unknown. Our SQL server can't trigger this today, because it always sets `structured_content` (server.py L181). [Certain] **Fixed 2026-11-23:** `_catalog` now uses evidence.py's `_parse_payload`, the same fallback the evidence code uses. Covered by test_sql_path.py::test_catalog_is_read_from_text_when_the_server_sends_no_structured_data.
- L231: `if plan.start_date >= plan.end_date:` — this rejects a single-day range (start == end), unless end_date is meant to be exclusive. [Guessing] Verified 2026-11-23: not a bug. end_date is exclusive everywhere: in the SQL prompt (prompts.py L84), in every metric's `-- param: end_date` header, and in the server's own check (metrics.py L263). One day D is `D` to `D+1`, so `start == end` is an empty window and is rightly rejected. [Certain] **Changed 2026-11-23:** the error message, which the model sees on retry, now says end_date is exclusive and how to write one day, matching the server's wording. No logic change.
- L269: `if ";" in sql.rstrip(";"):` — a semicolon inside a string literal (`WHERE note = 'a;b'`) is wrongly rejected as a second statement. [Likely] Verified 2026-11-23: reproduced. `SELECT note FROM logistics.shipments WHERE note = 'a;b'` was rejected with "exactly one statement is allowed" before it reached the server. [Certain] **Fixed 2026-11-23:** quoted strings (with `''` escapes), quoted names and `--` / `/* */` comments are now blanked out (`_QUOTED_OR_COMMENT`) before looking for `;`. A trailing `;` followed by a comment is also accepted. Real second statements are still rejected. Postgres `E'...'` and `$$...$$` strings are not handled here, but the server still parses the SQL fully. Covered by test_sql_path.py::test_semicolon_inside_quotes_or_a_comment_is_not_a_second_statement.

## agent_host/agent/tool_calls.py

- L30: `params = ", ".join(f"{k}{'*' if k in required else ''}: {v.get('type', 'any')}"` — optional parameters are declared with `anyOf` (e.g. `str | None`) and have no top-level `type`, so the LLM sees them as `any`. [Likely] Verified 2026-11-23: reproduced. MCPServer gives `filters` (`dict[str, str] | None`) and `as_of` (`date | None`) in get_metric only `anyOf: [{type: object|string}, {type: null}]`, so they rendered as `filters: any, as_of: any`. [Certain] **Fixed 2026-11-23:** `_param_type` falls back to the non-null `anyOf` types (`filters: object, as_of: string`). The missing `*` already marks a parameter as optional. Covered by test_tool_calls.py::test_render_shows_the_type_of_optional_params_declared_with_anyof.

## agent_host/api/__main__.py

No issues found.

## agent_host/api/app.py

- L138: `if (llm_state and not llm_state.ok) or (down and not rt.settings.allow_degraded) or len(down) == len(servers):` — with no MCP servers configured, `0 == 0` makes /readyz always report "unavailable" (503). [Likely]
- L133: `pings = await rt.hub.ping()` — an exception from ping (or from the LLM ping) is not caught, so /readyz returns 500 instead of a 503 "unavailable" body. [Guessing]

## agent_host/api/middleware.py

- L34: `status = 0` — if the app raises before it sends a response, the exception passes through this middleware before Starlette's ServerErrorMiddleware sends the 500, so the access log records status 0 instead of 500. [Likely]

## agent_host/api/schemas.py

No issues found.

## agent_host/llm/provider.py

- L150: `log.info("structured output", extra={"attempt": attempt, "raw": raw})` — the full LLM reply (and, nearby, the schema and parsed object) is logged at INFO, so user data ends up in normal logs and they get very noisy. [Likely]
- L107: `return re.sub(r"<think>.*?</think>", "", content, flags=re.DOTALL).strip()` — an unclosed `<think>` (reply cut off at max_tokens) is not removed, and `_extract_json` may then parse braces from inside the reasoning. [Guessing]
- L67: `except httpx.HTTPError as exc:` — `httpx.InvalidURL` is not an HTTPError, so a malformed base URL makes /readyz fail with 500 instead of reporting a reason. [Guessing]

## agent_host/mcp_client/config.py

- L24: `raw = yaml.safe_load(Path(path).read_text()) or {}` — if the YAML top level is a list rather than a mapping, `raw.get` raises AttributeError, not a clear config error. [Guessing]
- L25: `specs = [ServerSpec(**entry) for entry in raw.get("servers", [])]` — a bad entry raises pydantic ValidationError (or TypeError for a non-dict entry), not the ValueError the other checks raise. [Likely]
- L49: `dotenv_path = find_dotenv(usecwd=True)` — the .env search starts from the current working directory, so the token found depends on where the host is launched. [Likely]

## agent_host/mcp_client/errors.py

No issues found.

## agent_host/mcp_client/models.py

- L48: `return f"{self.server}.{self.name}"` — a server or tool name that contains "." makes the qualified name ambiguous when it is split back into server and tool. [Guessing]

## agent_host/mcp_client/connection.py

- L141: `latency_ms=self._ms(started), attempts=attempts,` — `_ms` (and `_log` on L143) are not defined on ServerConnection, so every failed call (timeout, transport error, retries used up) raises AttributeError instead of returning `ok=False`. This breaks the "never raises" promise of `call_tool` and `McpHub.call`. [Certain] **Fixed 2026-11-23 (cleanup pass):** reproduced (`AttributeError: 'ServerConnection' object has no attribute '_ms'` after a ConnectError). The latency is now computed inline and the failure logged as a warning, so a failed call returns `ok=False`. Covered by test_mcp_client.py::test_transport_failure_after_retries_returns_failed_result_instead_of_raising.
- L123: `assert self._client is not None, "connection not open"` — under `python -O` the assert is removed, and a closed connection fails with AttributeError on None instead. [Likely]
- L127: `while attempts <= self._max_retries:` — a timeout is retried, but the server may already have run the first call, so a tool with side effects can run twice. [Guessing]
- L28: `return isinstance(exc, (asyncio.TimeoutError, TimeoutError, httpx.TransportError, ConnectionError))` — if the MCP client wraps transport failures in its own error type (e.g. McpError), nothing is retried. A retry on the same broken session may also never reconnect. [Guessing]
- L190: `except BaseException:      # closing a half-open transport must not mask the real error` — this also swallows CancelledError, so cancelling a task while it closes does not propagate. [Likely]

## agent_host/mcp_client/hub.py

- L14: `log = logging.getLogger("agent_host.mcp")` — `log` is never used in hub.py (dead code). [Certain] **Fixed 2026-11-23 (cleanup pass):** removed, with its `logging` import.
- L60: `connections = [create_connection(spec, self._settings) for spec in self._specs]` — calling connect() a second time overwrites `self.connections` without closing the old connections, which leaks them. [Guessing]
- L133: `self.connections = {}` — aclose() does not clear `status`/`failures`, so after closing, a call to a formerly working server reports "unavailable: " with an empty reason instead of "not connected". [Guessing]

## agent_host/mcp_client/server_startup.py

- L119: `first_failed_server = errors[0].server` — an empty list raises IndexError. The only caller guards with `if failed:`, so it is not reachable today. [Certain]
- L113: `full_message += "  (set HOST_ALLOW_DEGRADED=true to continue without failed servers)"` — the variable name is hard-coded and will be wrong if HostSettings' `env_prefix` ever changes. [Guessing]

## agent_host/logging_setup.py

- L33: `payload.update({k: v for k, v in record.__dict__.items() if k not in _STANDARD})` — an `extra` key named `ts`, `level`, `logger` or `request_id` silently overwrites the built-in field. [Certain]
- L57: `root.handlers[:] = [file_handler, stream_handler]` — the old handlers are dropped without being closed, so calling this more than once leaks open log file handles. [Likely]
- L26: `"ts": self.formatTime(record, "%Y-%m-%dT%H:%M:%S"),` — the timestamp is local time with no timezone or milliseconds, so lines are ambiguous across hosts and lines from the same second can't be ordered. [Likely]

## agent_host/settings.py

- L22: `model_config = SettingsConfigDict(env_prefix="HOST_", env_file=".env", extra="ignore")` — `.env` is resolved against the current working directory, so starting the host from another directory silently skips it. [Likely]
- L25: `log_level: str = "INFO"` — not validated; a typo such as HOST_LOG_LEVEL=verbose only fails later inside `root.setLevel` with a ValueError. [Likely]

## mcp_common/auth.py

- L33: `headers = dict(scope["headers"])` — with duplicate Authorization headers only the last one is checked, so behavior can differ from proxies that read the first. [Guessing]
- L47: `needs_auth = scope["type"] in ("http", "websocket") and scope["path"] not in self.skip_paths` — exact match only, so `/health/` or a mounted path such as `/rag/health` needs a token and the probe gets 401. [Likely]

## mcp_common/config.py

- L16: `qdrant_url: str = os.getenv("QDRANT_URL", "")` — field defaults read the environment once at import, so env changes made later (tests, monkeypatch) are ignored. [Certain]
- L19: `qdrant_timeout: int = int(os.getenv("QDRANT_TIMEOUT_S", "30"))` — a non-numeric value raises ValueError at import time, which crashes every importer of mcp_common.config, not just the RAG server. [Likely]

## mcp_common/health.py

- L35: `{"status": "unavailable", "error": str(error)},` — /ready is public, so raw exception text (hosts, collection names) is returned to unauthenticated callers. [Likely]
- L41: `app.router.routes.append(Route("/ready", ready, methods=["GET"]))` — appended after existing routes, so an earlier catch-all Mount("/") would shadow /health and /ready. [Guessing]

## rag_server/__init__.py

No issues found.

## rag_server/models.py

- L37: `return CrossEncoder(name, max_length=self.max_length, activation_fn=Sigmoid())` — there is no fallback model, although the old class docstring promised one. If the single model fails to load, startup fails with a generic RuntimeError (I corrected the docstring). [Certain]

## rag_server/utils.py

- L75: `logger.warning("AUTH_TOKEN is not set; the server accepts requests without auth.")` — a missing token only logs a warning. Together with host 0.0.0.0 in server_build.py, the server is then open on every interface. [Likely] **Fixed 2026-11-23:** `create_app` now raises RuntimeError when MCP_AUTH_TOKEN is not set, as the SQL server does, and the server binds 127.0.0.1 by default (`RAG_MCP_HOST` to override; 0.0.0.0 only inside Docker), matching the README and servers.yaml. Covered by rag_server/tests/test_retriever_unit.py::test_app_refuses_to_start_without_auth_token.

## rag_server/tools.py

- L22: `return await run_in_threadpool(function, *args)` — `fail_after` stops waiting but cannot stop the worker thread, so a timed-out search keeps running and holds a threadpool slot. [Likely]
- L44: `"search_documents query=%r top_k=%d filters=%s chunk_count=%d duration_ms=%.1f",` — the user's full query is logged at INFO. [Guessing]
- L38: `"""Find the document chunks most relevant to a query. Returns the matching text...` — I deliberately left the tool and resource docstrings unchanged. MCP sends them to the LLM as tool descriptions, so editing them would change the prompt. [Certain]
- L36: `"Allowed keys: source_file, page, type. A value can be a list.")] = None,` — the tool advertises filters, but Retriever.search ignores them (see retriever.py L91). [Certain] **Fixed 2026-11-23:** filters are now applied (see retriever.py L91). The description is unchanged.

## rag_server/retriever.py

- L91: `def search(self, query: str, top_k: int = 5, filters: dict | None = None) -> dict:` — `filters` is never used, so filtered searches silently return unfiltered results. [Certain] **Fixed 2026-11-23:** `_build_filter` maps source_file→document_name, page→page_number, type→type, uses MatchAny for every value (a list matches any of its values), and puts the filter on both prefetches (dense and BM25), so RRF only sees matching points. Unknown keys and invalid values raise ValueError before embedding. Values must match the payload's type: a page sent as "3" will not match an integer page_number. Covered by rag_server/tests/test_retriever_unit.py.
- L17: `FILTER_FIELDS = {"source_file": "document_name", "page": "page_number", "type": "type"}` — this constant is unused anywhere in the repo (dead code until filters are wired in). [Certain] **Fixed 2026-11-23 (cleanup pass):** removed. Filters are still accepted and ignored (see L91).
- L14: `NO_RELEVANT = "no_relevant_documents"` — unused. L120 repeats the literal, and L112 returns a differently worded reason ("no candidates found"), so clients see two reason formats. [Certain] **Fixed 2026-11-23 (cleanup pass):** the unused constant is removed. The two reason wordings remain.
- L123: `# Next steps (we'll build these one by one):` — stale comment after the return; these steps are already implemented. [Certain] **Fixed 2026-11-23 (cleanup pass):** removed.
- L150: `dense_search = models.Prefetch(` — there is no `using=`, so this only works if the dense vector is the collection's unnamed default. collection_info (L214) handles named vectors, which suggests they may exist. [Guessing]
- L164: `limit=cfg.rerank_candidates,` — if `max_top_k` (L135) is larger than `rerank_candidates`, a valid top_k can never be filled. [Guessing]
- L171: `texts = [point.payload["text"] for point in candidates]` — a point without a `text` payload raises KeyError and fails the whole search. [Guessing]

## rag_server/server_build.py

- L5: `import sys` — unused import. [Certain] **Fixed 2026-11-23 (cleanup pass):** removed.
- L44: `args = parser.parse_args()` — `--query`/`--top-k` are parsed but never used, because the test mode (L56) and run_test_query (L21) are disabled as string literals. [Certain] **Fixed 2026-11-23 (cleanup pass):** removed the argparse flags, the disabled test mode, run_test_query and the unused `import sys`.
- L16: `load_dotenv()` — this line and configure_logging (L19) run at import time, so importing the module rewires the logging config. [Likely]

## sql_server/catalog/schema_catalog.py

- L161: `AND array_length(con.conkey, 1) = 1` — composite PKs/FKs are silently dropped, which contradicts the "single/composite" comment at L144. [Certain]
- L276: `row_estimate = raw_estimate if raw_estimate >= 0 else None` — views (relkind 'v') always have reltuples 0, so they report "~0 rows" instead of unknown. [Likely]
- L172: `return tuple(val.replace("''", "'") for val in _QUOTED.findall(definition))` — every quoted literal in the CHECK is captured, so a CHECK mixing ANY(...) with other string comparisons yields wrong allowed values. [Likely]
- L264: `enums[(table, col)] = allowed_vals` — a second enum CHECK on the same column overwrites the first. [Guessing]
- L186: `tables: dict[str, TableInfo]` — frozen=True doesn't stop the dict being mutated, so the catalog is not truly immutable. [Likely]
- L330: `clean_name = name.strip().strip('"').lower()` — `"logistics"."shipments"` becomes `logistics"."shipments` and is rejected. [Likely]
- L390: `desc = (c.description or "").replace("|", "\\|")` — newlines in a column comment are not escaped and break the Markdown table row. [Likely]

## sql_server/database/executor.py

- L88: `limit = self._config.default_max_rows` — no caller limit is accepted or clamped, so the "(after clamping)" comment at L47 is stale. [Certain]
- L193: `asyncpg.PostgresConnectionError, asyncpg.InterfaceError,` — asyncpg raises InterfaceError for a wrong number of bind params, so a bad metric query shows up as "database unavailable". [Likely]

## sql_server/database/pool.py

- L49: `if self._pool is not None:` — two concurrent start() calls both pass this check and create two pools, and one of them leaks. [Guessing]
- L151: `problems = [` — only role attributes are checked. Membership in roles such as pg_write_all_data, or write GRANTs, still passes as "safe". [Likely]

## sql_server/database/serializer.py

- L67: `if isinstance(value, (list, tuple)):          # Postgres arrays, composite records` — asyncpg.Record is not a tuple, so composite values fall through to str() and become "<Record ...>". [Likely]
- L43: `if isinstance(value, str):` — json/jsonb arrive as str by default and get cut mid-document, which leaves invalid JSON. [Likely]
- L101: `if total_bytes + row_bytes > max_result_bytes:` — when the first row alone is over the budget, zero rows come back with only truncated=True. [Likely]
- L54: `# datetime is a subclass of date -> check it first` — the stale comment: a single isinstance with a tuple doesn't depend on order. [Certain]

## sql_server/security/validator.py

- L152: `except ParseError as e:` — sqlglot raises TokenError, not ParseError, for input such as an unterminated string, so it escapes as a raw exception instead of PARSE_ERROR. [Likely] **Fixed 2026-11-23 (cleanup pass):** reproduced: `SELECT 'abc FROM ...` raised TokenError, which run_tool turned into INTERNAL_ERROR, a code the host does not retry. TokenError is now caught as PARSE_ERROR. Covered by sql_server/tests/test_validator_unit.py.
- L48: `FORBIDDEN_NODE_CLASSES = tuple(` — names missing from the installed sqlglot version are dropped silently, which weakens the blocklist without any warning. [Likely]
- L219: `schema = schema or self.default_schema` — this assumes unqualified names resolve to default_schema. If the role's search_path differs, Postgres can read a different table than the one that was approved. [Guessing]
- L89: `self.allowed_schemas = {t.split(".")[0] for t in self.allowed_tables}` — an allowed table configured without a schema adds its table name as an "allowed schema". [Guessing]
- L71: `sql: str                 # The original text to execute` — the value is `sql.strip()`, not the original text. [Certain]

## sql_server/semantic/metrics.py

- L332: `await executor.execute(metric.sql + "\nLIMIT 0", bind(metric, args))` — a metric that ends with `;` or already has a LIMIT gives invalid SQL or two statements, so startup fails. [Likely]
- L193: `METRICS: dict[str, Metric] = load_metrics(METRICS_DIR)` — this runs at import, so one bad or missing metric file breaks every import of this module, tests included. [Likely]
- L183: `# If two files define the same name, the later one (alphabetically) wins.` — this can't happen: name must equal the file stem, and stems in one directory are unique. [Certain]
- L260: `if not (start and end):` — when only start_date is given, the window has no limit, so MAX_WINDOW_DAYS is bypassed. [Likely]
- L204: `if isinstance(value, date):` — datetime passes as a date, and comparing it with a date at L262 raises TypeError instead of INVALID_ARGUMENT. [Guessing]

## sql_server/server.py

- L349: `return state.catalog.list_tables()` — when a tool is called before startup finishes, or after shutdown, `state` is None, so the call raises AttributeError and returns a generic INTERNAL_ERROR instead of a "not ready" error. The same applies to every tool. [Likely]
- L302: `nonlocal state` — one shared closure variable. If the SDK runs the lifespan per session (stateless HTTP), each request reopens the pool and re-runs the metric checks, and one request's shutdown at L330 sets `state = None` under other requests that are still running. [Guessing]
- L133: `- Results are capped at 200 rows and queries time out after a few seconds.` — 200 is hard-coded in the description, but the cap comes from `config.default_max_rows`, so the two drift apart if the config changes. [Likely]

## sql_server/config.py

- L50: `hard_max_rows: int = 500` — nothing reads this setting, and default_max_rows is never checked against it, so the documented row clamp doesn't exist. [Certain] **Fixed 2026-11-23 (cleanup pass):** removed the setting, its `.env.example` line and the stale "(after clamping)" comment in executor.py.
- L35: `query_timeout_seconds: float = 5.0` — there's no lower bound. A value of 0 or under 1 ms becomes `statement_timeout = 0` in the pool/executor, which turns the timeout off. [Likely]
- L38: `default_schema: str = "logistics"` — this isn't checked against the schemas of allowed_tables, so a mismatch rejects every unqualified table name. [Guessing]

## sql_server/errors.py

- L37: `INVALID_OBJECT = "INVALID_OBJECT"        # column / table / function doesn't exist` — nothing in sql_server produces this code (the executor maps these errors to DB_ERROR), but the execute_readonly_sql description promises it, along with a hint. [Certain]
- L33: `INVALID_ARGUMENT = "INVALID_ARGUMENT"    # bad dimension / date range / group_by` — the comment is stale: metrics take filters now, and there's no group_by or dimension argument. [Likely]
- L58: `return {"error": {"code": self.code.value, "message": self.message, **self.details}}` — a details key named "code" or "message" silently overwrites the real one. [Guessing]
