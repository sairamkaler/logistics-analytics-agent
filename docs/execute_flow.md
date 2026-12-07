# Inside execute: how one step reaches the data

The `execute` node of the agent graph (see the end-to-end diagram in the [README](../README.md#how-a-question-is-answered))
runs the plan's steps in dependency waves. This is what happens to each step.

```mermaid
flowchart TD
    WAVE["Next wave: steps whose<br/>dependencies have finished"] --> DEP{"A dependency<br/>gave no evidence?"}
    DEP -->|yes| SKIP["Skip the step,<br/>record an error"]
    DEP -->|no| DOMAIN{"Step's<br/>tool_domain"}

    DOMAIN -->|sql| LM["list_metrics<br/>catalog, cached 5 min"]
    LM --> SQLPLAN["LLM writes a SqlPlan:<br/>a governed metric, or one SELECT"]
    SQLPLAN --> PRE{"Host pre-checks<br/>metric: known, period quoted, filters asked for<br/>SQL: one read-only SELECT, no SELECT *"}
    PRE -->|"fails: error shown to the LLM"| SQLPLAN
    PRE -->|"SQL, tables not yet seen"| DT["describe_tables<br/>cached"] --> SQLPLAN
    PRE -->|metric| GM["get_metric"]
    PRE -->|SQL| XS["execute_readonly_sql"]

    subgraph SQLSRV["sql_server :8002"]
        AUTH1["Bearer token check"] --> VAL["sqlglot validator<br/>single read-only statement,<br/>allowed tables, columns, functions,<br/>complexity limits"]
        VAL --> PG[("Postgres, read-only role<br/>row, size and time caps")]
    end
    GM --> AUTH1
    XS --> AUTH1
    PG --> SQLOK{"Call ok?"}
    SQLOK -->|yes| EVID
    SQLOK -->|"fixable error, retries left (max 2)"| SQLPLAN
    SQLOK -->|"not fixable, or out of retries"| NOTE["Note, no evidence"]

    DOMAIN -->|"rag, or any other server"| PICK["LLM picks tool calls<br/>e.g. search_documents"]
    subgraph RAGSRV["rag_server :8001"]
        AUTH2["Bearer token check"] --> EMB["Embed query<br/>BGE-M3 dense + BM25 sparse"]
        EMB --> QD[("Qdrant hybrid search<br/>RRF fusion")]
        QD --> RR["Cross-encoder rerank<br/>bge-reranker-v2-m3, top k"]
    end
    PICK --> AUTH2
    RR --> MORE{"LLM wants more calls,<br/>or a call failed?<br/>max 3 rounds"}
    MORE -->|yes| PICK
    MORE -->|no| EVID

    EVID["Evidence items<br/>source type, provenance, content"] --> MERGE["Merge into state,<br/>skip duplicates"]
    SKIP --> PENDING
    NOTE --> PENDING
    MERGE --> PENDING{"Steps still<br/>pending?"}
    PENDING -->|yes| WAVE
    PENDING -->|no| GRADE(["to grade_evidence"])
```

Every MCP call spends one of the 8 tool calls allowed per question, shared by all steps; when the budget runs out,
the step stops and `limit_hit` is set.
