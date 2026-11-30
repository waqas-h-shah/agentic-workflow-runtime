"""Environment-backed runtime settings."""

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Configuration loaded from the process environment and an optional ``.env`` file."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    database_path: str = "runtime.db"
    openai_api_key: str | None = None
    openai_base_url: str = "https://api.openai.com/v1"
    openai_model: str = "gpt-4o-mini"
    openai_timeout_s: float = 60.0
    max_steps: int = 25
    max_tokens: int = 100_000
    max_replans: int = 2
    max_tool_calls: int = 100
    max_parallel: int = 8
    http_allow_network: bool = False
    tool_allowlist: str = ""
    log_level: str = "INFO"
    retry_base_delay_s: float = 0.2
    retry_max_delay_s: float = 30.0
    retry_jitter: float = 0.0
    llm_max_retries: int = Field(default=2, ge=0, le=5)

    def allowlist(self) -> set[str] | None:
        names = {item.strip() for item in self.tool_allowlist.split(",") if item.strip()}
        if not names:
            return None
        return names
