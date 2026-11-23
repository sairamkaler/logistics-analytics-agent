"""Usage: python -m agent_host.scripts.chat "Total freight revenue for September 2026?" [--trace]

Runs the Milestone 2 agent (plan -> execute -> grade -> synthesize). If the agent needs a
clarification it asks on stdin and continues.
"""
from __future__ import annotations

import argparse
import asyncio
import sys

from ..agent import Agent, AgentResult
from ..llm.provider import OpenAICompatProvider
from ..logging_setup import configure_logging
from ..mcp_client import McpHub, ServerStartupError
from ..settings import HostSettings


def _print_trace(r: AgentResult) -> None:
    print("\n--- plan")
    for s in r.plan:
        print(f"  {s.id} [{s.tool_domain}] {s.sub_question}" + (f"  (after {', '.join(s.depends_on)})" if s.depends_on else ""))
    print(f"--- evidence ({len(r.evidence)}), iterations={r.iterations}, tool_calls={r.tool_calls_used}")
    for n, e in enumerate(r.evidence, start=1):
        print(f"  [{n}] {e.source_type}: {e.provenance}" + ("  TRUNCATED" if e.truncated else ""))
    for err in r.errors:
        print(f"  ! {err}")


async def main(question: str, trace: bool) -> int:
    settings = HostSettings()
    configure_logging(settings.log_level)
    try:
        async with McpHub.from_settings(settings) as hub:
            agent = Agent(hub, OpenAICompatProvider(settings), settings)
            result = await agent.ask(question)
            while result.clarification:
                reply = input(f"\n? {result.clarification}\n> ")
                result = await agent.resume(result.thread_id, reply)
    except ServerStartupError as exc:
        print(f"STARTUP FAILED — server '{exc.server}': {exc}", file=sys.stderr)
        return 2
    if trace:
        _print_trace(result)
    print(f"\n{result.answer}")
    if result.citations:
        print("\nSources:")
        for c in result.citations:
            print(f"  [{c.n}] {c.source_type}: {c.provenance}")
    return 0 if result.answer and not result.limit_hit else 1


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("question")
    ap.add_argument("--trace", action="store_true", help="print the plan, evidence and errors")
    args = ap.parse_args()
    raise SystemExit(asyncio.run(main(args.question, args.trace)))
