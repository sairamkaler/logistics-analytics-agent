"""Host settings. Override with HOST_* env vars or a .env file."""
from __future__ import annotations

from pathlib import Path
from typing import Literal

from pydantic import AliasChoices, Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

PACKAGE_DIR = Path(__file__).resolve().parent


class HostSettings(BaseSettings):
    """Configuration for the agent host, read from HOST_* env vars and .env.

    Attributes:
        servers_file: YAML file listing the MCP servers to connect to.
        log_level: Root log level name passed to logging setup.
        retry_backoff_seconds: Base delay between connection retries.
        max_message_chars: Longest user message the API accepts.
        llm_provider: Which LLM to call: "local" (OpenAI-compatible endpoint) or "anthropic" (Claude).
        llm_base_url: OpenAI-compatible endpoint of the local LLM.
    """

    model_config = SettingsConfigDict(env_prefix="HOST_", env_file=".env", extra="ignore")

    servers_file: Path = PACKAGE_DIR / "config" / "servers.yaml"
    log_level: str = "INFO"

    allow_degraded: bool = False          # True: start with the servers that connect, mark the rest unavailable
    max_retries: int = 2                 # extra attempts on connection/timeout/5xx only
    retry_backoff_seconds: float = 0.5

    # Agent limits (Milestone 2). On any limit the agent answers from the evidence it has and says so.
    max_iterations: int = 3               # plan -> execute -> grade rounds
    max_tool_calls: int = 8               # MCP tool calls per question, across all steps
    max_step_rounds: int = 3              # LLM-picked call rounds inside one plan step (e.g. list_metrics -> get_metric)
    request_timeout_seconds: float = 120.0   # a local 8B model needs 5-15 s per LLM call
    synth_grace_seconds: float = 60.0     # after a request timeout: time left to write the answer from partial evidence
    sql_max_retries: int = 2              # SQL path: corrected re-attempts after a fixable tool error
    catalog_ttl_seconds: float = 300.0    # cache of list_metrics / describe_tables (static per deploy)

    api_host: str = "127.0.0.1"          # the API has no auth yet: keep it on localhost
    api_port: int = 8080
    max_message_chars: int = 4000

    llm_provider: Literal["local", "anthropic"] = "local"

    # Local LLM behind an OpenAI-compatible endpoint (Ollama by default; vLLM etc. via config).
    llm_base_url: str = "http://127.0.0.1:11434/v1"
    llm_model: str = "qwen3:8b"
    llm_api_key: str = "ollama"
    llm_timeout_seconds: float = 120.0
    llm_temperature: float = 0.0
    llm_max_tokens: int = 800             # caps runaway generations
    llm_reasoning_effort: str = "none"    # Qwen3 thinking off; set empty to omit (non-Ollama endpoints)

    # Claude through the Anthropic API (HOST_LLM_PROVIDER=anthropic). llm_timeout_seconds applies too.
    anthropic_api_key: SecretStr | None = Field(
        default=None, validation_alias=AliasChoices("HOST_ANTHROPIC_API_KEY", "ANTHROPIC_API_KEY"))
    anthropic_model: str = "claude-haiku-5-5"
    anthropic_max_tokens: int = 16000     # thinking counts toward it, so far above llm_max_tokens
    anthropic_effort: Literal["low", "medium", "high", "xhigh", "max"] = "medium"   # Haiku 5.5's default
