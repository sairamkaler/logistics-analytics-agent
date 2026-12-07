"""LLM access through one class, OpenAICompatProvider. Any OpenAI-compatible endpoint works (Ollama, vLLM...)."""
from __future__ import annotations

import json
import logging
import re
import time
from typing import Any, Callable, TypeVar

import httpx
from pydantic import BaseModel, ValidationError

from ..settings import HostSettings

log = logging.getLogger("agent_host.llm")

T = TypeVar("T", bound=BaseModel)


class LLMError(Exception):
    """Raised when the LLM call fails or its reply cannot be used."""

    pass


class OpenAICompatProvider:
    """Call an OpenAI-compatible chat-completions endpoint.

    Creating it only stores settings; nothing contacts the server until `ping` or `complete` is called.
    """

    def __init__(self, settings: HostSettings) -> None:
        """Store the settings; no connection is made."""
        self._s = settings
        self.usage = {"llm_calls": 0, "input_tokens": 0, "output_tokens": 0}   # running totals; callers may reset

    def _url(self, path: str) -> str:
        """Join `path` onto the configured base URL."""
        return f"{self._s.llm_base_url.rstrip('/')}/{path}"

    def _headers(self) -> dict[str, str]:
        """Return the bearer auth header."""
        return {"Authorization": f"Bearer {self._s.llm_api_key}"}

    def _body(self, system: str, user: str) -> dict[str, Any]:
        """Build the chat-completions request body for one system and one user message."""
        body: dict[str, Any] = {
            "model": self._s.llm_model,
            "temperature": self._s.llm_temperature,
            "max_tokens": self._s.llm_max_tokens,
            "messages": [{"role": "system", "content": system},
                         {"role": "user", "content": user}],
        }
        if self._s.llm_reasoning_effort:
            body["reasoning_effort"] = self._s.llm_reasoning_effort
        return body

    async def ping(self) -> str | None:
        """Check that the endpoint answers (used by /readyz).

        Returns:
            None if GET /models succeeds, else a short reason (at most 200 characters).
        """
        try:
            async with httpx.AsyncClient(timeout=3.0) as http:
                (await http.get(self._url("models"), headers=self._headers())).raise_for_status()
            return None
        except httpx.HTTPError as exc:
            return f"{type(exc).__name__}: {exc}"[:200]

    async def complete(self, system: str, user: str, *, json_schema: dict[str, Any] | None = None) -> str:
        """Send one chat-completions request and return the reply text.

        Args:
            system: The system prompt.
            user: The user message.
            json_schema: If given, the server is asked to reply with JSON matching this schema.

        Returns:
            The reply text, stripped, with any <think>...</think> blocks removed.

        Raises:
            LLMError: The request failed or the response had no usable content.
        """
        body = self._body(system, user)
        
        if json_schema is not None:
            body["response_format"] = {"type": "json_schema",
                                       "json_schema": {"name": "output", "schema": json_schema}}
        started = time.perf_counter()
        try:
            async with httpx.AsyncClient(timeout=self._s.llm_timeout_seconds) as http:
                resp = await http.post(
                    self._url("chat/completions"), 
                    json=body, 
                    headers=self._headers())
            resp.raise_for_status()
            payload = resp.json()
            content = payload["choices"][0]["message"]["content"] or ""
        except (httpx.HTTPError, KeyError, IndexError, ValueError) as exc:
            raise LLMError(
                f"LLM call failed ({self._s.llm_base_url}): {type(exc).__name__}: {exc}"
                ) from exc
        
        usage = payload.get("usage") or {}
        self.usage["llm_calls"] += 1
        self.usage["input_tokens"] += usage.get("prompt_tokens") or 0
        self.usage["output_tokens"] += usage.get("completion_tokens") or 0
        log.info("llm call", extra={
            "model": self._s.llm_model,
            "latency_ms": round((time.perf_counter() - started) * 1000, 1),
            "input_tokens": usage.get("prompt_tokens"), "output_tokens": usage.get("completion_tokens")})
        
        return re.sub(r"<think>.*?</think>", "", content, flags=re.DOTALL).strip()


def _extract_json(text: str) -> Any:
    """Parse JSON from `text`, dropping a wrapping ```json fence; fall back to the first '{' to the last '}'."""
    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text.strip())
    try:
        return json.loads(text)
    except ValueError:
        start, end = text.find("{"), text.rfind("}")
        if start == -1 or end <= start:
            raise
        return json.loads(text[start:end + 1])


async def complete_structured(
    llm: OpenAICompatProvider, system: str, user: str, model: type[T],
    validate: Callable[[T], None] | None = None,
) -> T:
    """Ask the LLM for JSON matching `model`, with one repair retry on failure.

    The retry repeats the request with the invalid reply and the error appended.

    Args:
        llm: The provider to call.
        system: The system prompt.
        user: The user message.
        model: The pydantic model the reply must validate against.
        validate: Optional extra check on the parsed model; raise ValueError to reject it.

    Returns:
        The parsed and validated model instance.

    Raises:
        LLMError: Both attempts failed, or the LLM call itself failed.
    """
    schema = model.model_json_schema()
    log.info("structured output request", extra={"schema": schema})

    prompt = user
    last_error = ""
    for attempt in (1, 2):
        raw = await llm.complete(system, prompt, json_schema=schema)
        log.info("structured output", extra={"attempt": attempt, "raw": raw})
        try:
            parsed = model.model_validate(_extract_json(raw))
            log.info("structured output parsed", extra={"attempt": attempt, "parsed": parsed})
            if validate:
                validate(parsed)
            return parsed
        except (ValueError, ValidationError) as exc:
            last_error = str(exc)
            log.warning("structured output invalid", extra={"attempt": attempt, "error": last_error[:500]})
            prompt = (f"{user}\n\nYour previous reply was invalid.\nReply: {raw[:1500]}\n"
                      f"Problem: {last_error[:800]}\nReturn corrected JSON only.")
    raise LLMError(f"model did not return valid output after repair retry: {last_error[:500]}")
