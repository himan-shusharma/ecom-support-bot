from __future__ import annotations

import os
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

_DATA_BACKENDS = {"memory", "postgres"}
_RETRIEVAL_MODES = {"weighted", "rrf"}


@dataclass(frozen=True)
class Settings:
    """Validated runtime configuration.

    Constructed once per process by get_settings(). Tests construct it directly
    or clear the cache, so no test ever depends on the machine's ambient state.
    """

    data_backend: str = "memory"
    database_url: str | None = None
    voyage_api_key: str | None = None
    anthropic_api_key: str | None = None
    enable_reranking: bool = False
    retrieval_candidate_depth: int = 20
    retrieval_final_depth: int = 3
    retrieval_mode: str = "weighted"
    trace_enabled: bool = True
    langfuse_public_key: str | None = None
    langfuse_secret_key: str | None = None
    langfuse_host: str = "https://cloud.langfuse.com"
    cors_allow_origins: str = "http://localhost:8000,http://127.0.0.1:8000"
    api_key: str | None = None
    rate_limit_requests: int = 60
    rate_limit_window_seconds: int = 60
    eval_enabled: bool = True
    ticket_log_path: str | None = None

    def __post_init__(self) -> None:
        if self.data_backend not in _DATA_BACKENDS:
            raise ValueError(
                f"SUPPORTBOT_DATA_BACKEND must be one of {sorted(_DATA_BACKENDS)}, "
                f"got {self.data_backend!r}"
            )
        if self.data_backend == "postgres" and not self.database_url:
            raise ValueError("SUPPORTBOT_DATA_BACKEND=postgres requires DATABASE_URL")
        if self.retrieval_mode not in _RETRIEVAL_MODES:
            raise ValueError(
                f"SUPPORTBOT_RETRIEVAL_MODE must be one of {sorted(_RETRIEVAL_MODES)}, "
                f"got {self.retrieval_mode!r}"
            )
        if self.retrieval_candidate_depth < 1 or self.retrieval_final_depth < 1:
            raise ValueError("retrieval depths must be positive")
        if self.retrieval_final_depth > self.retrieval_candidate_depth:
            raise ValueError("retrieval_final_depth must not exceed retrieval_candidate_depth")
        if self.rate_limit_requests < 1 or self.rate_limit_window_seconds < 1:
            raise ValueError("rate limits must be positive")

    @property
    def allowed_origins(self) -> list[str]:
        return [origin.strip() for origin in self.cors_allow_origins.split(",") if origin.strip()]

    @classmethod
    def from_env(cls, env: dict[str, str]) -> Settings:
        def value(name: str, default: str = "") -> str:
            return env.get(name, default).strip()

        def optional(name: str) -> str | None:
            raw = value(name)
            return raw or None

        def flag(name: str, default: bool) -> bool:
            return value(name, str(default)).lower() in {"1", "true", "yes", "on"}

        def integer(name: str, default: int) -> int:
            raw = value(name)
            if not raw:
                return default
            try:
                return int(raw)
            except ValueError as exc:
                raise ValueError(f"{name} must be an integer, got {raw!r}") from exc

        return cls(
            data_backend=value("SUPPORTBOT_DATA_BACKEND", "memory").lower(),
            database_url=optional("DATABASE_URL"),
            voyage_api_key=optional("VOYAGE_API_KEY"),
            anthropic_api_key=optional("ANTHROPIC_API_KEY"),
            enable_reranking=flag("SUPPORTBOT_ENABLE_RERANKING", False),
            retrieval_candidate_depth=integer("SUPPORTBOT_RETRIEVAL_CANDIDATE_DEPTH", 20),
            retrieval_final_depth=integer("SUPPORTBOT_RETRIEVAL_FINAL_DEPTH", 3),
            retrieval_mode=value("SUPPORTBOT_RETRIEVAL_MODE", "weighted").lower(),
            trace_enabled=flag("SUPPORTBOT_TRACE_ENABLED", True),
            langfuse_public_key=optional("LANGFUSE_PUBLIC_KEY"),
            langfuse_secret_key=optional("LANGFUSE_SECRET_KEY"),
            langfuse_host=value("LANGFUSE_HOST", "https://cloud.langfuse.com"),
            cors_allow_origins=value(
                "SUPPORTBOT_CORS_ORIGINS", "http://localhost:8000,http://127.0.0.1:8000"
            ),
            api_key=optional("SUPPORTBOT_API_KEY"),
            rate_limit_requests=integer("SUPPORTBOT_RATE_LIMIT_REQUESTS", 60),
            rate_limit_window_seconds=integer("SUPPORTBOT_RATE_LIMIT_WINDOW_SECONDS", 60),
            eval_enabled=flag("SUPPORTBOT_EVAL_ENABLED", True),
            ticket_log_path=optional("SUPPORTBOT_TICKET_LOG"),
        )


def load_env_file(path: str = ".env") -> None:
    """Load a .env file into os.environ. Call this from entrypoints only.

    Configuration itself never reads .env: tests and libraries must not pick up
    whatever credentials happen to be on the machine.
    """
    env_path = Path(path)
    if not env_path.exists():
        return
    for line in env_path.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, raw = line.split("=", 1)
        os.environ.setdefault(key.strip(), raw.strip())


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings.from_env(dict(os.environ))


def reset_settings() -> None:
    """Drop the cached settings. Tests use it between cases."""
    get_settings.cache_clear()
