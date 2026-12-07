"""AnthropicProvider with a fake Messages client: no network, no API key, no cost."""
from __future__ import annotations

from types import SimpleNamespace

import pytest

from agent_host.llm import make_llm, model_name
from agent_host.llm.anthropic_provider import AnthropicProvider
from agent_host.llm.provider import LLMError, OpenAICompatProvider
from agent_host.settings import HostSettings


def _reply(*texts: str, stop_reason: str = "end_turn", stop_details=None) -> SimpleNamespace:
    blocks = [SimpleNamespace(type="thinking", thinking="")] + [SimpleNamespace(type="text", text=t) for t in texts]
    return SimpleNamespace(content=blocks, stop_reason=stop_reason, stop_details=stop_details,
                           usage=SimpleNamespace(input_tokens=10, output_tokens=5), _request_id="req_test")


def _provider(reply: SimpleNamespace) -> tuple[AnthropicProvider, list[dict]]:
    sent: list[dict] = []

    async def create(**kwargs):
        sent.append(kwargs)
        return reply

    provider = AnthropicProvider(HostSettings(llm_provider="anthropic", anthropic_api_key="sk-test"))
    provider._client = SimpleNamespace(messages=SimpleNamespace(create=create))
    return provider, sent


async def test_plain_completion_sends_model_effort_and_no_sampling_params():
    provider, sent = _provider(_reply("Hello", " there"))
    assert await provider.complete("sys", "hi") == "Hello there"            # thinking blocks are skipped
    request = sent[0]
    assert request["model"] == "claude-haiku-5-5" and request["system"] == "sys"
    assert request["output_config"] == {"effort": "medium"}
    assert request["messages"] == [{"role": "user", "content": "hi"}]
    assert "temperature" not in request                                     # Haiku 5.5 rejects sampling params


async def test_json_schema_is_stated_in_the_system_prompt():
    provider, sent = _provider(_reply('{"a": 1}'))
    await provider.complete("sys", "hi", json_schema={"type": "object"})
    assert sent[0]["system"].startswith("sys\n\nReply with only one JSON object")
    assert '{"type": "object"}' in sent[0]["system"]


@pytest.mark.parametrize("reply, message", [
    (_reply("", stop_reason="refusal", stop_details=SimpleNamespace(category="cyber")), "category=cyber"),
    (_reply('{"a": ', stop_reason="max_tokens"), "max_tokens"),
    (_reply(""), "no text"),
])
async def test_unusable_replies_raise_llm_error(reply, message):
    provider, _ = _provider(reply)
    with pytest.raises(LLMError, match=message):
        await provider.complete("sys", "hi")


def test_provider_switch_and_key_from_plain_env_var(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-from-env")
    s = HostSettings(llm_provider="anthropic")
    assert s.anthropic_api_key.get_secret_value() == "sk-from-env"
    assert isinstance(make_llm(s), AnthropicProvider) and model_name(s) == "claude-haiku-5-5"
    local = HostSettings(llm_provider="local")
    assert isinstance(make_llm(local), OpenAICompatProvider) and model_name(local) == local.llm_model


async def test_usage_accumulates_across_calls_including_refusals():
    provider, _ = _provider(_reply("ok"))
    await provider.complete("sys", "hi")
    await provider.complete("sys", "hi")
    provider._client.messages.create = _provider(_reply("", stop_reason="refusal"))[0]._client.messages.create
    with pytest.raises(LLMError):
        await provider.complete("sys", "hi")                                # a refused reply is still billed
    assert provider.usage == {"llm_calls": 3, "input_tokens": 30, "output_tokens": 15}
