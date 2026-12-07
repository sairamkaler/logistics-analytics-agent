"""LLM access through the Anthropic API (Claude). Same interface as OpenAICompatProvider: ping() and complete()."""
from __future__ import annotations

import json
import logging
import time
from typing import Any

import anthropic

from ..settings import HostSettings
from .provider import LLMError

log = logging.getLogger("agent_host.llm")


class AnthropicProvider:
    """Call Claude through the Messages API.

    Creating it only builds the client; nothing contacts the API until `ping` or `complete` is called.
    The API key comes from settings (HOST_ANTHROPIC_API_KEY or ANTHROPIC_API_KEY, also read from .env);
    without one, the SDK's own lookup applies (ANTHROPIC_API_KEY in the process env, or `ant auth login`).
    """

    def __init__(self, settings: HostSettings) -> None:
        """Store the settings and build the async client."""
        self._s = settings
        self.usage = {"llm_calls": 0, "input_tokens": 0, "output_tokens": 0}   # running totals; callers may reset
        key = settings.anthropic_api_key.get_secret_value() if settings.anthropic_api_key else None
        self._client = anthropic.AsyncAnthropic(api_key=key, timeout=settings.llm_timeout_seconds)

    async def ping(self) -> str | None:
        """Check that the key works and the model exists (used by /readyz).

        Returns:
            None if the model can be retrieved, else a short reason (at most 200 characters).
        """
        try:
            await self._client.models.retrieve(self._s.anthropic_model)
            return None
        except anthropic.APIError as exc:
            return f"{type(exc).__name__}: {exc}"[:200]

    async def complete(self, system: str, user: str, *, json_schema: dict[str, Any] | None = None) -> str:
        """Send one Messages request and return the reply text.

        Args:
            system: The system prompt.
            user: The user message.
            json_schema: If given, the reply must be JSON matching this schema. It is stated in the system
                prompt, not enforced by the API: the agent's schemas have free-form dict fields (filters,
                tool arguments) that strict JSON outputs cannot express. complete_structured validates the
                reply and retries once with the error.

        Returns:
            The reply text, stripped.

        Raises:
            LLMError: The request failed, was refused, hit max_tokens, or had no text.
        """
        if json_schema is not None:
            system = (f"{system}\n\nReply with only one JSON object that matches this JSON Schema, "
                      f"with no other text:\n{json.dumps(json_schema)}")

        started = time.perf_counter()
        try:
            response = await self._client.messages.create(
                model=self._s.anthropic_model,
                max_tokens=self._s.anthropic_max_tokens,
                system=system,
                messages=[{"role": "user", "content": user}],
                output_config={"effort": self._s.anthropic_effort},
            )
        except anthropic.AuthenticationError as exc:
            raise LLMError(f"Anthropic API key rejected: set ANTHROPIC_API_KEY ({exc.message})") from exc
        except anthropic.NotFoundError as exc:
            raise LLMError(f"Anthropic model '{self._s.anthropic_model}' not found: {exc.message}") from exc
        except anthropic.APIStatusError as exc:
            raise LLMError(f"Anthropic call failed ({exc.status_code}): {exc.message} "
                           f"(request id {exc.request_id})") from exc
        except anthropic.APIConnectionError as exc:      # includes APITimeoutError
            raise LLMError(f"Anthropic call failed: {type(exc).__name__}: {exc}") from exc

        log.info("llm call", extra={
            "model": self._s.anthropic_model,
            "latency_ms": round((time.perf_counter() - started) * 1000, 1),
            "input_tokens": response.usage.input_tokens,
            "output_tokens": response.usage.output_tokens,
            "request_id": response._request_id})
        self.usage["llm_calls"] += 1          # counted before the checks below: refused/truncated replies are billed too
        self.usage["input_tokens"] += response.usage.input_tokens
        self.usage["output_tokens"] += response.usage.output_tokens

        if response.stop_reason == "refusal":
            category = response.stop_details.category if response.stop_details else None
            raise LLMError(f"Claude declined the request (refusal, category={category})")
        if response.stop_reason == "max_tokens":
            raise LLMError(f"Claude reply hit max_tokens ({self._s.anthropic_max_tokens}); "
                           "raise HOST_ANTHROPIC_MAX_TOKENS")

        text = "".join(block.text for block in response.content if block.type == "text").strip()
        if not text:
            raise LLMError("Claude reply had no text")
        return text
