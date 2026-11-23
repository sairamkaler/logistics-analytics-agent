"""Tool calls: show tools to the LLM, check its choice, and run the calls (error isolation)."""
from __future__ import annotations

import asyncio

from ..mcp_client import CallResult, McpHub, ToolInfo
from .schemas import PlannedCall, RoutingDecision


def _param_type(prop: dict) -> str:
    """JSON type of a parameter; an optional one (`anyOf: [X, null]`) shows as X."""
    if "type" in prop:
        return prop["type"]
    types = [s["type"] for s in prop.get("anyOf", []) if s.get("type") not in (None, "null")]
    return " | ".join(types) or "any"


def render_tools(tools: list[ToolInfo], hints: dict[str, str]) -> str:
    """Render the tools for the LLM, grouped by server.

    Args:
        tools: Tools to show, in the order to list them.
        hints: Per-server guidance text, keyed by server name.

    Returns:
        One "## server" section per server: its guidance, then one line per tool with its
        parameters (required ones marked *) and an indented line per parameter description.
    """
    lines: list[str] = []
    for server in dict.fromkeys(t.server for t in tools):
        lines.append(f"## server: {server}")
        if hint := " ".join(hints.get(server, "").split()):
            lines.append(f"Guidance: {hint}")
        for t in (t for t in tools if t.server == server):
            desc = " ".join(t.description.split())
            props = t.input_schema.get("properties", {})
            required = set(t.input_schema.get("required", []))
            params = ", ".join(f"{k}{'*' if k in required else ''}: {_param_type(v)}"
                               for k, v in props.items()) or "none"
            lines.append(f"- {t.qualified_name}({params}) — {desc}")
            for k, v in props.items():
                if note := " ".join(str(v.get("description", "")).split()):
                    lines.append(f"    {k}: {note}")
    lines.append("(* = required)")
    return "\n".join(lines)


def validate_decision(decision: RoutingDecision, tools: list[ToolInfo]) -> None:
    """Check that the LLM chose known tools and gave every required argument.

    Args:
        decision: The LLM's tool-call decision.
        tools: Tools the LLM was offered.

    Raises:
        ValueError: If there are no calls, a tool is unknown, or a required argument is
            missing (triggers one repair retry).
    """
    by_name = {t.qualified_name: t for t in tools}
    if not decision.calls:
        raise ValueError("calls is empty; pick at least one tool from the list")
    for call in decision.calls:
        tool = by_name.get(call.tool)
        if tool is None:
            raise ValueError(f"unknown tool '{call.tool}'. Valid tools: {', '.join(sorted(by_name))}")
        missing = [r for r in tool.input_schema.get("required", []) if r not in call.arguments]
        if missing:
            raise ValueError(f"{call.tool} is missing required arguments: {', '.join(missing)}")


async def run_tools(hub: McpHub, calls: list[PlannedCall]) -> list[CallResult]:
    """Run the calls concurrently.

    hub.call never raises, so one failing call never aborts the others.

    Args:
        hub: MCP hub that runs each call.
        calls: Calls with qualified tool names ("server.tool").

    Returns:
        One result per call, in the order of `calls`.
    """
    waiting = []
    for call in calls:
        server, _, tool_name = call.tool.partition(".")        # "rag.search" -> "rag", "search"
        waiting.append(hub.call(server, tool_name, call.arguments))
    return list(await asyncio.gather(*waiting))
