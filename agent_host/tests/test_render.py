from agent_host.agent.render import one_line


def test_one_line_cap_includes_ellipsis():
    capped = one_line("x" * 200, limit=10)
    assert len(capped) == 10
    assert capped == "x" * 9 + "…"


def test_one_line_short_text_is_unchanged():
    assert one_line("a\n b\tc", limit=10) == "a b c"
    assert one_line("x" * 10, limit=10) == "x" * 10
