"""Live: one test per (scenario, check) in scenarios.yaml, on the real agent.  pytest -m live

Each scenario runs once; its checks share the result. Same scoring as python -m evals.run_evals.
"""
from __future__ import annotations

import asyncio

import pytest
from dotenv import load_dotenv

from evals.run_evals import load_cases, run

pytestmark = pytest.mark.live
_records: dict[str, dict] = {}


def _record(case: dict) -> dict:
    """Run the case on the agent the first time it is needed, then reuse the result."""
    if case["id"] not in _records:
        load_dotenv(".env")
        _records[case["id"]] = asyncio.run(run([case], no_metrics=False))[0]
    return _records[case["id"]]


@pytest.mark.parametrize("case, check", [
    pytest.param(case, check, id=f"{case['id']}-{check}") for case in load_cases() for check in case["checks"]
])
def test_scenario(case: dict, check: str) -> None:
    result = _record(case)["checks"][check]
    assert result["passed"], result["reason"]
