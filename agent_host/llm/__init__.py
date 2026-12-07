"""Pick the LLM provider from settings: HOST_LLM_PROVIDER=local (default) or anthropic."""
from __future__ import annotations

from typing import Any

from ..settings import HostSettings


def make_llm(settings: HostSettings) -> Any:
    """Return the configured provider; both kinds offer ping() and complete()."""
    if settings.llm_provider == "anthropic":
        from .anthropic_provider import AnthropicProvider   # imported here so local-only setups need no SDK
        return AnthropicProvider(settings)
    from .provider import OpenAICompatProvider
    return OpenAICompatProvider(settings)


def model_name(settings: HostSettings) -> str:
    """Return the model id the configured provider calls."""
    return settings.anthropic_model if settings.llm_provider == "anthropic" else settings.llm_model
