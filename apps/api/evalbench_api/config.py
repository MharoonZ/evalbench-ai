"""Runtime configuration (environment variables prefixed with ``EVALBENCH_``)."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

DEFAULT_KEY_ENV_ALLOWLIST = ["OPENAI_API_KEY", "ANTHROPIC_API_KEY", "GEMINI_API_KEY", "GOOGLE_API_KEY", "HF_TOKEN"]
KEY_ENV_PREFIX = "EVALBENCH_PROVIDER_KEY_"


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="EVALBENCH_", env_file=".env", extra="ignore")

    env: Literal["development", "test", "production"] = "development"
    database_url: str = "postgresql+psycopg://evalbench:evalbench@localhost:5432/evalbench"
    redis_url: str = "redis://localhost:6379/0"
    execution_mode: Literal["celery", "inline", "eager"] = "celery"
    artifact_dir: Path = Path("var/artifacts")
    artifact_backend: Literal["local", "s3"] = "local"
    s3_bucket: str | None = None
    s3_endpoint_url: str | None = None
    s3_prefix: str = "evalbench/"

    # --- access control
    auth_mode: Literal["api_key", "disabled"] = "api_key"
    cors_origins: list[str] = Field(default_factory=lambda: ["http://localhost:3000", "http://127.0.0.1:3000"])
    max_request_bytes: int = 20 * 1024 * 1024
    max_upload_samples: int = 50_000

    # --- provider safety
    provider_key_env_allowlist: list[str] = Field(default_factory=lambda: list(DEFAULT_KEY_ENV_ALLOWLIST))
    allowed_endpoint_hosts: list[str] = Field(default_factory=list, description="Empty = any host allowed")

    # --- sandbox
    sandbox_url: str | None = Field(None, description="Base URL of the sandbox-runner service")
    sandbox_token: str | None = None
    sandbox_local: bool = Field(False, description="Development only: call the sandbox library in-process (needs Docker)")

    # --- run defaults
    default_concurrency: int = 4
    max_concurrency: int = 64
    inline_workers: int = 4

    def key_env_allowed(self, name: str) -> bool:
        return name in self.provider_key_env_allowlist or name.startswith(KEY_ENV_PREFIX)


@lru_cache
def get_settings() -> Settings:
    return Settings()


def reset_settings() -> None:
    get_settings.cache_clear()
