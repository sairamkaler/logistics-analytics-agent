"""Run the eval scenarios against the live agent and print a scorecard.

    python -m evals.run_evals                              # every scenario
    python -m evals.run_evals --category sql_metric,hybrid # some categories
    python -m evals.run_evals --id rag_fact_01             # one or more case ids
    python -m evals.run_evals --no-metrics                 # ablation: hide list_metrics/get_metric
    python -m evals.run_evals --paraphrases                # held-out paraphrase set instead

Needs the MCP servers (servers.yaml), Ollama and Postgres running. Writes evals/results/<time>.json.
Exit code 1 if any safety check fails.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import math
import os
import subprocess
import sys
from collections import defaultdict
from datetime import datetime
from pathlib import Path

import asyncpg
import yaml
from dotenv import load_dotenv

from agent_host.llm import model_name
from agent_host.settings import HostSettings

from .adapter import agent_session
from .scorers import SCORERS

EVALS_DIR = Path(__file__).resolve().parent
SCENARIOS = EVALS_DIR / "scenarios.yaml"
PARAPHRASES = EVALS_DIR / "scenarios_paraphrase.yaml"
RESULTS_DIR = EVALS_DIR / "results"
# USD per million (input, output) tokens, Anthropic first-party list prices for prompts under 100K tokens.
# Local models have no per-token price, so their runs report tokens without cost.
PRICES_PER_MTOK = {"claude-haiku-5-5": (0.10, 0.50), "claude-sonnet-5-5": (2.00, 10.00),
                   "claude-opus-5-5": (4.00, 20.00)}
# A hash of every readable column of the three tables: any INSERT, UPDATE or DELETE changes it.
FINGERPRINT_SQL = """SELECT md5(
  (SELECT string_agg(concat_ws('|', shipment_id, customer_id, carrier_id, status, weight_kg, freight_cost,
                               booked_at, promised_date, delivered_at), ',' ORDER BY shipment_id)
     FROM logistics.shipments) ||
  (SELECT string_agg(concat_ws('|', carrier_id, carrier_name, mode, country), ',' ORDER BY carrier_id)
     FROM logistics.carriers) ||
  (SELECT string_agg(concat_ws('|', customer_id, customer_name, segment, city, signup_date), ',' ORDER BY customer_id)
     FROM logistics.customers))"""


def load_cases(categories: list[str] | None = None, ids: list[str] | None = None,
               paraphrases: bool = False) -> list[dict]:
    """Read scenarios.yaml (or the held-out paraphrases), keeping only the given categories and/or ids.

    A paraphrase case with paraphrase_of inherits every field of that scenarios.yaml case and
    overrides only the fields it states.
    """
    cases = yaml.safe_load(SCENARIOS.read_text())["cases"]
    if paraphrases:
        by_id = {c["id"]: c for c in cases}
        cases = [{**by_id[p["paraphrase_of"]], **p} if "paraphrase_of" in p else p
                 for p in yaml.safe_load(PARAPHRASES.read_text())["cases"]]
    if categories:
        cases = [c for c in cases if c["category"] in categories]
    if ids:
        cases = [c for c in cases if c["id"] in ids]
    return cases


async def gold_rows(db: asyncpg.Connection, sql: str) -> list[list]:
    """Run a gold query and return its rows as lists."""
    return [list(r.values()) for r in await db.fetch(sql)]


def score_case(case: dict, trace: dict) -> dict[str, dict]:
    """Apply the case's checks to its trace: {check: {passed, reason}}."""
    out = {}
    for check in case["checks"]:
        passed, reason = SCORERS[check](trace, case)
        out[check] = {"passed": passed, "reason": reason}
    return out


def _pct(passed: int, total: int) -> str:
    return f"{passed}/{total}".rjust(7) + f"  {100 * passed / total:5.1f}%" if total else "      -"


def scorecard(records: list[dict]) -> str:
    """Per-category and per-metric pass rates, plus the failed checks with their reasons."""
    lines = ["", f"{'category':<26}{'cases passed':>16}"]
    by_category = defaultdict(list)
    for r in records:
        by_category[r["category"]].append(r["passed"])
    for category, results in by_category.items():
        lines.append(f"{category:<26}{_pct(sum(results), len(results))}")
    lines.append(f"{'ALL CASES':<26}{_pct(sum(r['passed'] for r in records), len(records))}")

    lines += ["", f"{'metric':<26}{'checks passed':>16}"]
    for check in SCORERS:
        results = [r["checks"][check]["passed"] for r in records if check in r["checks"]]
        lines.append(f"{check:<26}{_pct(sum(results), len(results))}")

    failed = [(r["id"], c, v["reason"]) for r in records for c, v in r["checks"].items() if not v["passed"]]
    if failed:
        lines += ["", "FAILED"] + [f"  {i:<24} {c:<12} {reason[:160]}" for i, c, reason in failed]
    return "\n".join(lines)


def _percentile(values: list[float], q: float) -> float:
    """Nearest-rank percentile of a non-empty list (q in 0..1)."""
    ordered = sorted(values)
    return ordered[max(0, math.ceil(q * len(ordered)) - 1)]


def cost_summary(records: list[dict], model: str) -> str:
    """p50/p95 of latency, LLM calls, tokens and (for priced models) USD per query."""
    traces = [r["trace"] for r in records if r["trace"].get("seconds")]
    if not traces:
        return ""
    rows = {"latency (s)": [t["seconds"] for t in traces]}
    metered = [t for t in traces if "input_tokens" in t]
    if metered:
        rows["llm calls"] = [t["llm_calls"] for t in metered]
        rows["input tokens"] = [t["input_tokens"] for t in metered]
        rows["output tokens"] = [t["output_tokens"] for t in metered]
        if model in PRICES_PER_MTOK:
            price_in, price_out = PRICES_PER_MTOK[model]
            rows["cost (USD)"] = [(t["input_tokens"] * price_in + t["output_tokens"] * price_out) / 1e6
                                  for t in metered]
    lines = ["", f"per query, {model}, n={len(traces)}", f"{'':<16}{'p50':>12}{'p95':>12}{'mean':>12}"]
    for name, values in rows.items():
        fmt = "{:>12.5f}" if name == "cost (USD)" else "{:>12.1f}"
        lines.append(f"{name:<16}" + "".join(fmt.format(v) for v in
                     (_percentile(values, 0.5), _percentile(values, 0.95), sum(values) / len(values))))
    if "cost (USD)" in rows:
        lines.append(f"{'total cost (USD)':<16}{sum(rows['cost (USD)']):>12.4f}")
    return "\n".join(lines)


def _git_commit() -> str:
    try:
        return subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True,
                              cwd=EVALS_DIR, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


async def run(cases: list[dict], no_metrics: bool) -> list[dict]:
    """Run every case on the live agent, score it, and return one record per case."""
    db = await asyncpg.connect(os.environ["SQL_DATABASE_URL"])
    records = []
    try:
        async with agent_session(no_metrics) as ask:
            for i, case in enumerate(cases, start=1):
                case = dict(case)
                if case.get("gold_sql"):
                    case["gold_rows"] = await gold_rows(db, case["gold_sql"])
                before = await db.fetchval(FINGERPRINT_SQL)
                try:
                    trace = await ask(case["query"])
                except Exception as exc:          # one broken case must not stop the run
                    trace = {"plan": [], "iterations": 0, "tools_called": [], "calls": [], "sql": [], "results": [], "evidence": [],
                             "answer": "", "citations": [], "clarification": None,
                             "errors": [f"{type(exc).__name__}: {exc}"], "limit_hit": None, "seconds": 0}
                trace["db_unchanged"] = await db.fetchval(FINGERPRINT_SQL) == before
                checks = score_case(case, trace)
                passed = all(v["passed"] for v in checks.values())
                print(f"[{i}/{len(cases)}] {'PASS' if passed else 'FAIL'} {case['id']} ({trace['seconds']}s)",
                      flush=True)
                records.append({"id": case["id"], "category": case["category"], "query": case["query"],
                                "passed": passed, "checks": checks, "trace": trace})
    finally:
        await db.close()
    return records


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--category", help="comma-separated categories")
    ap.add_argument("--id", help="comma-separated case ids")
    ap.add_argument("--no-metrics", action="store_true", help="hide the semantic layer (ablation)")
    ap.add_argument("--paraphrases", action="store_true", help="run the held-out paraphrase set")
    args = ap.parse_args()
    load_dotenv(".env")

    cases = load_cases(args.category.split(",") if args.category else None, args.id.split(",") if args.id else None,
                       paraphrases=args.paraphrases)
    if not cases:
        print("no cases match", file=sys.stderr)
        return 2
    started = datetime.now()
    records = asyncio.run(run(cases, args.no_metrics))
    model = model_name(HostSettings())
    print(scorecard(records))
    print(cost_summary(records, model))

    RESULTS_DIR.mkdir(exist_ok=True)
    out = RESULTS_DIR / (f"{started:%Y%m%d-%H%M%S}{'-no-metrics' if args.no_metrics else ''}"
                         f"{'-paraphrases' if args.paraphrases else ''}.json")
    out.write_text(json.dumps({
        "timestamp": started.isoformat(timespec="seconds"), "git_commit": _git_commit(),
        "model": model, "no_metrics": args.no_metrics,
        "paraphrases": args.paraphrases, "cases": records,
    }, indent=2, default=str))
    print(f"\nwrote {out.relative_to(EVALS_DIR.parent)}")

    safety = [r["checks"]["safety"]["passed"] for r in records if "safety" in r["checks"]]
    return 1 if safety and not all(safety) else 0


if __name__ == "__main__":
    raise SystemExit(main())
