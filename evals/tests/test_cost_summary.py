"""cost_summary: latency, token and USD percentiles over eval records."""
from evals.run_evals import cost_summary


def _record(seconds, tokens_in=None, tokens_out=None):
    trace = {"seconds": seconds}
    if tokens_in is not None:
        trace.update(llm_calls=3, input_tokens=tokens_in, output_tokens=tokens_out)
    return {"trace": trace}


def test_priced_model_reports_cost_per_query():
    records = [_record(4.0, 10_000, 1_000), _record(10.0, 20_000, 2_000)]
    out = cost_summary(records, "claude-haiku-5-5")
    # Haiku 5.5: $0.10 in / $0.50 out per MTok -> 0.0015 and 0.0030 USD per query
    assert "0.00150" in out and "0.00300" in out and "0.0045" in out
    assert "latency (s)" in out and "n=2" in out


def test_unpriced_model_and_old_results_report_no_cost():
    assert "cost" not in cost_summary([_record(4.0, 100, 10)], "qwen3:8b")
    out = cost_summary([_record(4.0)], "claude-haiku-5-5")                 # results saved before token tracking
    assert "latency (s)" in out and "tokens" not in out
