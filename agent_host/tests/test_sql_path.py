"""Milestone 3: metric first, else describe_tables -> SELECT -> execute_readonly_sql; fixable errors retried."""
from __future__ import annotations

import json

from agent_host.agent.sql_path import _catalog
from agent_host.mcp_client import CallResult

from .test_agent import (GOOD, METRIC, DataHub, ScriptedLLM, make_agent, plan_reply, step)

Q = "How many shipments were late in September 2026?"

_WINDOW = [{"name": "start_date", "type": "date", "required": True}, {"name": "end_date", "type": "date", "required": True}]
_MODE = {"name": "mode", "type": "text", "required": False, "values": ["road", "rail", "air", "sea"]}
CATALOG = {"metrics": [
    {"name": "late_shipments", "description": "Late.", "unit": "shipments",
     "params": [*_WINDOW, {"name": "as_of", "type": "date", "required": False}, _MODE,
                {"name": "carrier", "type": "text", "required": False}]},
    {"name": "freight_revenue", "description": "Revenue.", "unit": "INR", "params": [*_WINDOW, _MODE]},
    {"name": "freight_revenue_by_mode", "description": "Revenue per mode.", "unit": "INR", "params": _WINDOW}]}
TABLES = {"tables": [{"name": "logistics.shipments", "columns": [{"name": "shipment_id", "type": "integer"}]}]}
ROWS = {"columns": ["n"], "rows": [[500]], "row_count": 1, "truncated": False}


def metric_plan(**kw) -> str:
    base = dict(use_metric=True, metric="late_shipments", period_quote="September 2026", start_date="2026-09-01",
                end_date="2026-10-01", reason="r")
    return json.dumps({**base, **kw})


def sql_plan(sql: str | None) -> str:
    return json.dumps(dict(use_metric=False, sql=sql, reason="no metric fits"))


def setup(llm, **hub_kw):
    settings = hub_kw.pop("settings", {})
    payloads = {"sql.list_metrics": CATALOG, "sql.describe_tables": TABLES, "sql.get_metric": METRIC,
                "sql.execute_readonly_sql": ROWS, **hub_kw.pop("payloads", {})}
    return make_agent(llm, DataHub(payloads, **hub_kw), **settings)


def names(hub) -> list[str]:
    return [c[1] for c in hub.calls]


async def test_metric_is_preferred_one_llm_call_two_tool_calls():
    llm = ScriptedLLM(plan=[plan_reply(step("s1", "sql", Q))], sql=[metric_plan()],
                      grade=[GOOD], synth=["97 [E1]"])
    agent, hub = setup(llm)
    out = await agent.ask(Q)
    assert names(hub) == ["list_metrics", "get_metric"]
    assert hub.calls[1][2] == {"metric": "late_shipments", "start_date": "2026-09-01", "end_date": "2026-10-01"}   # no as_of, no empty filters
    assert llm.count("sql") == 1 and llm.count("step") == 0
    assert out.evidence[0].provenance.startswith("metric=late_shipments") and out.tool_calls_used == 2


async def test_no_metric_fits_describes_tables_then_runs_generated_sql():
    sql = "SELECT COUNT(*) AS n FROM logistics.shipments"
    llm = ScriptedLLM(plan=[plan_reply(step("s1", "sql", "How many shipments are there?"))],
                      sql=[sql_plan(None), sql_plan(sql)], grade=[GOOD], synth=["500 [E1]"])
    agent, hub = setup(llm)
    out = await agent.ask("How many shipments are there?")
    assert names(hub) == ["list_metrics", "describe_tables", "execute_readonly_sql"]
    assert hub.calls[2][2] == {"sql": sql}
    prompts_ = [u for n, u in llm.log if n == "sql"]
    assert "logistics.shipments" not in prompts_[0] and "logistics.shipments" in prompts_[1]   # tables shown only when needed
    assert out.evidence[0].provenance == sql and out.limit_hit is None


async def test_optional_filter_is_passed_to_the_metric():
    q = "How many shipments were late by air in September 2026?"
    llm = ScriptedLLM(plan=[plan_reply(step("s1", "sql", q))], sql=[metric_plan(filters={"mode": "air"})],
                      grade=[GOOD], synth=["97 [E1]"])
    agent, hub = setup(llm)
    await agent.ask(q)
    assert hub.calls[1][2]["filters"] == {"mode": "air"}


async def test_filter_the_metric_does_not_have_is_fixed_before_any_tool_call():
    llm = ScriptedLLM(plan=[plan_reply(step("s1", "sql", Q))],
                      sql=[metric_plan(metric="freight_revenue_by_mode", filters={"mode": "sea"}), metric_plan()],
                      grade=[GOOD], synth=["97 [E1]"])
    agent, hub = setup(llm)
    await agent.ask(Q)
    assert names(hub) == ["list_metrics", "get_metric"]
    assert "cannot filter by 'mode'" in [u for n, u in llm.log if n == "sql"][1]
    assert "filters" not in hub.calls[1][2]


async def test_filter_value_outside_the_allowed_list_is_fixed_before_any_tool_call():
    q = "How many shipments were late by rocket in September 2026?"
    llm = ScriptedLLM(plan=[plan_reply(step("s1", "sql", q))],
                      sql=[metric_plan(filters={"mode": "rocket"}), metric_plan()], grade=[GOOD], synth=["97 [E1]"])
    agent, hub = setup(llm)
    await agent.ask(q)
    assert "must be one of" in [u for n, u in llm.log if n == "sql"][1]


async def test_unknown_metric_is_fixed_before_any_tool_call():
    llm = ScriptedLLM(plan=[plan_reply(step("s1", "sql", Q))],
                      sql=[metric_plan(metric="late_shipment"), metric_plan()], grade=[GOOD], synth=["97 [E1]"])
    agent, hub = setup(llm)
    await agent.ask(Q)
    assert names(hub) == ["list_metrics", "get_metric"]
    assert "unknown metric 'late_shipment'" in [u for n, u in llm.log if n == "sql"][1]


async def test_invented_by_metric_for_one_value_points_to_the_base_metric_filter():
    llm = ScriptedLLM(plan=[plan_reply(step("s1", "sql", Q))],
                      sql=[metric_plan(metric="late_shipments_by_carrier"), metric_plan()], grade=[GOOD], synth=["97 [E1]"])
    agent, hub = setup(llm)
    await agent.ask(Q)
    assert names(hub) == ["list_metrics", "get_metric"]
    assert "use metric 'late_shipments' with filters {\"carrier\"" in [u for n, u in llm.log if n == "sql"][1]


async def test_select_star_is_rejected_before_execution():
    good = "SELECT shipment_id FROM logistics.shipments"
    llm = ScriptedLLM(plan=[plan_reply(step("s1", "sql", "list ids"))],
                      sql=[sql_plan(None), sql_plan("SELECT * FROM logistics.shipments"), sql_plan(good)],
                      grade=[GOOD], synth=["ok [E1]"])
    agent, hub = setup(llm)
    await agent.ask("list ids")
    assert hub.calls[-1][2] == {"sql": good} and names(hub).count("execute_readonly_sql") == 1
    assert "do not use SELECT *" in [u for n, u in llm.log if n == "sql"][2]


async def test_multiple_statements_are_rejected_before_execution():
    good = "SELECT shipment_id FROM logistics.shipments"
    llm = ScriptedLLM(plan=[plan_reply(step("s1", "sql", "list ids"))],
                      sql=[sql_plan(None), sql_plan("SELECT 1; DROP TABLE x"), sql_plan(good)],
                      grade=[GOOD], synth=["ok [E1]"])
    agent, hub = setup(llm)
    await agent.ask("list ids")
    assert names(hub).count("execute_readonly_sql") == 1 and hub.calls[-1][2] == {"sql": good}


async def test_semicolon_inside_quotes_or_a_comment_is_not_a_second_statement():
    sql = "SELECT shipment_id FROM logistics.shipments WHERE note = 'a;b' -- x; y"
    llm = ScriptedLLM(plan=[plan_reply(step("s1", "sql", "list ids"))],
                      sql=[sql_plan(None), sql_plan(sql)], grade=[GOOD], synth=["ok [E1]"])
    agent, hub = setup(llm)
    await agent.ask("list ids")
    assert hub.calls[-1][2] == {"sql": sql}


async def test_fixable_server_error_is_retried_with_the_error_message():
    llm = ScriptedLLM(plan=[plan_reply(step("s1", "sql", Q))],
                      sql=[metric_plan(), metric_plan(end_date="2026-10-02")], grade=[GOOD], synth=["97 [E1]"])
    agent, hub = setup(llm, fail_once={"get_metric"})
    out = await agent.ask(Q)
    assert names(hub) == ["list_metrics", "get_metric", "get_metric"]
    retry_prompt = [u for n, u in llm.log if n == "sql"][1]
    assert "Earlier attempts that FAILED" in retry_prompt and "Cannot filter by 'month'" in retry_prompt
    assert out.errors == [] and len(out.evidence) == 1


async def test_retries_stop_after_two_corrections():
    sql = "SELECT nope FROM logistics.shipments"
    llm = ScriptedLLM(plan=[plan_reply(step("s1", "sql", "q"))],
                      sql=[sql_plan(None)] + [sql_plan(sql)] * 3)
    agent, hub = setup(llm, always_error={"execute_readonly_sql": "INVALID_OBJECT"}, settings={"max_iterations": 1})
    out = await agent.ask("q")
    assert names(hub).count("execute_readonly_sql") == 3              # 1 attempt + 2 retries
    assert any("gave up after 3 attempts" in e for e in out.errors) and "could not find" in out.answer


async def test_unfixable_error_is_not_retried():
    llm = ScriptedLLM(plan=[plan_reply(step("s1", "sql", Q))], sql=[metric_plan()] * 3)
    agent, hub = setup(llm, always_error={"get_metric": "DB_UNAVAILABLE"}, settings={"max_iterations": 1})
    out = await agent.ask(Q)
    assert names(hub).count("get_metric") == 1 and llm.count("sql") == 1
    assert any("DB_UNAVAILABLE" in e for e in out.errors)


async def test_catalog_is_fetched_once_across_requests():
    llm = ScriptedLLM(plan=[plan_reply(step("s1", "sql", Q))] * 2, sql=[metric_plan()] * 2,
                      grade=[GOOD] * 2, synth=["a [E1]", "b [E1]"])
    agent, hub = setup(llm)
    await agent.ask(Q, thread_id="a")
    await agent.ask(Q, thread_id="b")
    assert names(hub).count("list_metrics") == 1 and names(hub).count("get_metric") == 2


async def test_sql_calls_share_the_tool_budget():
    llm = ScriptedLLM(plan=[plan_reply(step("s1", "sql", Q))], sql=[metric_plan()], grade=[], synth=[])
    agent, hub = setup(llm, settings={"max_tool_calls": 1, "max_iterations": 1})
    out = await agent.ask(Q)
    assert names(hub) == ["list_metrics"] and out.limit_hit == "tool_calls"


async def test_metric_step_can_use_evidence_from_a_document_step():
    q_doc, q_sql = "which carrier does the contract name?", "late shipments in September 2026 for that carrier"
    chunk = {"chunks": [{"text": "The contract is with BlueDart Express.", "source_file": "CON-01"}], "reason": None}
    llm = ScriptedLLM(plan=[plan_reply(step("s1", "rag", q_doc), step("s2", "sql", q_sql, ["s1"]))],
                      step={q_doc: [json.dumps({"calls": [{"tool": "rag.search_documents", "arguments": {"query": q_doc}}]})]},
                      sql=[metric_plan()], grade=[GOOD], synth=["x [E1][E2]"])
    agent, _ = setup(llm, payloads={"rag.search_documents": chunk})
    await agent.ask("combined")
    assert "BlueDart Express" in [u for n, u in llm.log if n == "sql"][0]


async def test_metric_with_an_invented_period_is_rejected_and_sql_over_all_rows_is_used():
    q = "How many shipments are in the shipments table?"
    sql = "SELECT COUNT(*) AS n FROM logistics.shipments"
    llm = ScriptedLLM(plan=[plan_reply(step("s1", "sql", q))],
                      sql=[metric_plan(period_quote="September 2026"),   # not in the question
                           sql_plan(None), sql_plan(sql)], grade=[GOOD], synth=["500 [E1]"])
    agent, hub = setup(llm)
    out = await agent.ask(q)
    assert names(hub) == ["list_metrics", "describe_tables", "execute_readonly_sql"]
    assert "must be copied word for word" in [u for n, u in llm.log if n == "sql"][1]
    assert out.evidence[0].provenance == sql


async def test_metric_with_no_period_quote_is_rejected():
    q = "Which carrier handled the most shipments?"
    llm = ScriptedLLM(plan=[plan_reply(step("s1", "sql", q))],
                      sql=[metric_plan(period_quote=None), sql_plan(None), sql_plan("SELECT 1")], grade=[GOOD], synth=["x [E1]"])
    agent, hub = setup(llm)
    await agent.ask(q)
    assert "get_metric" not in names(hub)


_ALL_TIME = [{"name": "start_date", "type": "date", "required": False}, {"name": "end_date", "type": "date", "required": False}]
ALL_TIME_CATALOG = {"metrics": [*CATALOG["metrics"],
    {"name": "shipment_count", "description": "Shipments.", "unit": "shipments", "params": [*_ALL_TIME, _MODE]}]}


async def test_no_period_in_question_uses_an_all_time_metric_without_dates():
    q = "How many shipments have been booked in total?"
    llm = ScriptedLLM(plan=[plan_reply(step("s1", "sql", q))],
                      sql=[metric_plan(metric="shipment_count", period_quote=None, start_date=None, end_date=None)],
                      grade=[GOOD], synth=["x [E1]"])
    agent, hub = setup(llm, payloads={"sql.list_metrics": ALL_TIME_CATALOG})
    await agent.ask(q)
    first = [u for n, u in llm.log if n == "sql"][0]
    assert "Metric catalog:" in first and "[needs a period]" in first      # date-required metrics are marked
    assert names(hub) == ["list_metrics", "get_metric"]
    assert hub.calls[1][2] == {"metric": "shipment_count"}                  # no dates sent: all time


async def test_metric_that_needs_a_period_is_rejected_without_one():
    q = "How many shipments were late?"
    llm = ScriptedLLM(plan=[plan_reply(step("s1", "sql", q))],
                      sql=[metric_plan(period_quote=None, start_date=None, end_date=None), sql_plan(None), sql_plan("SELECT 1")],
                      grade=[GOOD], synth=["x [E1]"])
    agent, hub = setup(llm)
    await agent.ask(q)
    assert "get_metric" not in names(hub)
    assert "needs a time period" in [u for n, u in llm.log if n == "sql"][1]


async def test_question_with_a_period_still_gets_the_metric_catalog():
    llm = ScriptedLLM(plan=[plan_reply(step("s1", "sql", Q))], sql=[metric_plan()], grade=[GOOD], synth=["x [E1]"])
    agent, hub = setup(llm)
    await agent.ask(Q)
    first = [u for n, u in llm.log if n == "sql"][0]
    assert "Metric catalog:" in first and "names no time period" not in first


def test_what_counts_as_a_period():
    from agent_host.agent.sql_path import names_a_period
    for ok in ["September 2026", "last month", "this year", "Q3 2026", "in 2025", "from January 2026 up to today", "yesterday"]:
        assert names_a_period(ok), ok
    for bad in ["shipments table", "up to today", "as of today", "all time", "overall", "the most", ""]:
        assert not names_a_period(bad), bad


def test_partial_quote_is_accepted_when_the_question_names_the_period():
    import pytest
    from agent_host.agent.schemas import SqlPlan
    from agent_host.agent.sql_path import validate_plan
    plan = lambda **kw: SqlPlan.model_validate_json(metric_plan(**kw))
    cat = {"metrics": {"late_shipments": {}}}
    q = "How many shipments were cancelled in 2026 so far?"
    validate_plan(plan(period_quote="so far"), cat, False, q)          # no error
    with pytest.raises(ValueError):
        validate_plan(plan(period_quote="so far"), cat, False, "How many shipments were cancelled so far?")


async def test_quote_that_is_not_a_period_is_rejected():
    q = "How many shipments are in the shipments table?"
    llm = ScriptedLLM(plan=[plan_reply(step("s1", "sql", q))],
                      sql=[metric_plan(period_quote="shipments table"), sql_plan(None), sql_plan("SELECT COUNT(*) AS n FROM logistics.shipments")],
                      grade=[GOOD], synth=["500 [E1]"])
    agent, hub = setup(llm)
    await agent.ask(q)
    assert "get_metric" not in names(hub) and "execute_readonly_sql" in names(hub)


async def test_filter_the_question_never_named_is_rejected_before_any_tool_call():
    llm = ScriptedLLM(plan=[plan_reply(step("s1", "sql", Q))],
                      sql=[metric_plan(filters={"mode": "road"}), metric_plan()],      # "road" is invented
                      grade=[GOOD], synth=["97 [E1]"])
    agent, hub = setup(llm)
    await agent.ask(Q)
    assert hub.calls[1][2].get("filters") is None and names(hub) == ["list_metrics", "get_metric"]
    assert "not in the sub-question" in [u for n, u in llm.log if n == "sql"][1]


async def test_filter_named_in_the_question_is_kept_even_as_part_of_a_longer_value():
    q = "How many shipments were late in September 2026 for BlueDart shipments?"
    llm = ScriptedLLM(plan=[plan_reply(step("s1", "sql", q))],
                      sql=[metric_plan(filters={"carrier": "BlueDart Express"})], grade=[GOOD], synth=["97 [E1]"])
    agent, hub = setup(llm)
    await agent.ask(q)
    assert hub.calls[1][2]["filters"] == {"carrier": "BlueDart Express"}


def test_catalog_is_read_from_text_when_the_server_sends_no_structured_data():
    result = CallResult(server="sql", tool="list_metrics", arguments={}, ok=True,
                        text=json.dumps(CATALOG), data=None, latency_ms=1)
    assert set(_catalog(result)["metrics"]) == {"late_shipments", "freight_revenue", "freight_revenue_by_mode"}


# ---- group_by on a metric ----------------------------------------------------- #
_GROUPED = {"name": "shipment_count", "description": "Shipments.", "unit": "shipments",
            "params": [*_ALL_TIME, _MODE, {"name": "segment", "type": "text", "required": False,
                                           "values": ["retail", "sme", "enterprise"]}],
            "group_by": ["segment", "carrier", "mode", "month"]}


def _metric_plan_check(sub_question: str, **kw) -> None:
    from agent_host.agent.schemas import SqlPlan
    from agent_host.agent.sql_path import validate_plan
    plan = SqlPlan.model_validate_json(metric_plan(**{"metric": "shipment_count", "period_quote": None,
                                                      "start_date": None, "end_date": None, **kw}))
    validate_plan(plan, {"metrics": {"shipment_count": _GROUPED}}, False, sub_question)


async def test_group_by_is_shown_in_the_catalog_and_sent_to_get_metric():
    q = "How many shipments in total has each carrier been booked for?"
    llm = ScriptedLLM(plan=[plan_reply(step("s1", "sql", q))],
                      sql=[metric_plan(metric="shipment_count", period_quote=None, start_date=None, end_date=None,
                                       group_by="carrier")], grade=[GOOD], synth=["x [E1]"])
    agent, hub = setup(llm, payloads={"sql.list_metrics": {"metrics": [_GROUPED]}})
    await agent.ask(q)
    assert "[group_by: segment|carrier|mode|month]" in [u for n, u in llm.log if n == "sql"][0]
    assert hub.calls[1][2] == {"metric": "shipment_count", "group_by": "carrier"}


def test_group_by_must_be_listed_and_asked_for():
    import pytest
    _metric_plan_check("How many shipments has each transport mode carried?", group_by="mode")      # no error
    with pytest.raises(ValueError, match="cannot group by"):
        _metric_plan_check("How many shipments went to each destination city?", group_by="dest_city")
    with pytest.raises(ValueError, match="not in the sub-question"):
        _metric_plan_check("How many shipments have been booked in total?", group_by="carrier")


def test_filter_that_is_a_group_by_option_hints_at_group_by():
    import pytest
    with pytest.raises(ValueError, match='set group_by "segment" instead of a filter'):
        _metric_plan_check("How many shipments has each customer segment booked in total?",
                           filters={"segment": "retail"})


def test_group_by_the_metric_lacks_names_metrics_that_have_it_or_sql():
    import pytest
    from agent_host.agent.schemas import SqlPlan
    from agent_host.agent.sql_path import validate_plan
    cat = {"metrics": {"shipment_count": _GROUPED, "on_time_rate": {"name": "on_time_rate", "params": _ALL_TIME,
                                                                    "group_by": ["carrier"]}}}
    plan = lambda g: SqlPlan.model_validate_json(metric_plan(metric="on_time_rate", period_quote=None, start_date=None,
                                                             end_date=None, group_by=g))
    with pytest.raises(ValueError, match="Metrics that can group by 'mode': shipment_count"):
        validate_plan(plan("mode"), cat, False, "What is the on-time rate per transport mode?")
    with pytest.raises(ValueError, match="No metric groups by 'week': use SQL"):
        validate_plan(plan("week"), cat, False, "What is the on-time rate per week?")


def test_unknown_by_metric_points_at_group_by():
    import pytest
    with pytest.raises(ValueError, match="with group_by \"carrier\""):
        _metric_plan_check("How many shipments per carrier?", **{"metric": "shipment_count_by_carrier"})
