"""Central configuration: every environment variable is read here and nowhere else.

Why one file: secrets stay in the environment (never in code), and a missing or
misnamed variable fails fast with a clear message instead of a confusing crash
deep inside an API call.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

from dotenv import load_dotenv

# Project root = the folder that contains this file.
ROOT_DIR = Path(__file__).resolve().parent

# Load .env into the process environment. Real environment variables (e.g. on
# Render) win over the file, because override=False.
load_dotenv(ROOT_DIR / ".env", override=False)

# Only these two models are allowed by the Alumnx proxy.
CHAT_MODEL = "gemini-3.1-flash-lite"
EMBED_MODEL = "gemini-embedding-001"
EMBED_DIM = 768  # must match the pgvector column size

# The key may be named either way; the long name is the canonical one.
_KEY_NAMES = ("GEMINI_FDE_TALENT_HUNT_KEY", "GEMINI_API_KEY")


class ConfigError(RuntimeError):
    """Raised when a required setting is missing. Message names the variable, never the value."""


def _first_set(*names: str) -> str | None:
    """Return the first non-empty environment variable among `names`, else None."""
    for name in names:
        value = os.environ.get(name, "").strip().strip('"').strip("'")
        if value:
            return value
    return None


@dataclass(frozen=True)
class Settings:
    # repr=False so the key can never leak into a log line or traceback via print(settings).
    gemini_api_key: str = field(repr=False)
    gemini_base_url: str
    database_url: str | None = field(default=None, repr=False)
    jobs_mcp_url: str | None = field(default=None, repr=False)
    budget_cap_inr: float = 45.0  # stop calling Gemini before the Rs 50 credit runs out
    daily_message_limit: int = 40  # per user per 24h: stops one visitor draining the shared credit
    resume_daily_limit: int = 5    # resume analyses per user per 24h (each costs ~Rs 0.15)
    cookie_secure: bool = False    # True on the deployed https site, so the login cookie is https-only
    # Admin dashboard login (separate from the chat login). If any of the three is missing the dashboard is off.
    admin_username: str | None = None
    admin_password: str | None = field(default=None, repr=False)
    session_secret: str | None = field(default=None, repr=False)   # signs the admin cookie; >= 32 random chars
    # ADMIN_PUBLIC=1 opens the dashboard to anyone, with no admin login (asked for by the hackathon organisers).
    # The login code stays in place: set ADMIN_PUBLIC=0 to require the admin password again.
    admin_public: bool = False
    chat_model: str = CHAT_MODEL
    embed_model: str = EMBED_MODEL
    embed_dim: int = EMBED_DIM

    @property
    def admin_enabled(self) -> bool:
        return self.admin_public or bool(self.admin_username and self.admin_password and self.session_secret)

    def require_database_url(self) -> str:
        """Return the DB URL or explain exactly what is missing (only some scripts need the DB)."""
        if not self.database_url:
            raise ConfigError("DATABASE_URL is not set in .env (Supabase session-pooler connection string).")
        return self.database_url


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Build and cache the settings once per process."""
    api_key = _first_set(*_KEY_NAMES)
    if not api_key:
        raise ConfigError(f"Gemini key not set. Add one of {_KEY_NAMES} to .env.")

    base_url = _first_set("GEMINI_BASE_URL")
    if not base_url:
        raise ConfigError("GEMINI_BASE_URL is not set in .env (the Alumnx proxy URL, not Google).")

    try:
        cap = float(_first_set("BUDGET_CAP_INR") or 45)
    except ValueError as exc:
        raise ConfigError("BUDGET_CAP_INR must be a number, e.g. 45") from exc

    try:
        daily_limit = int(_first_set("DAILY_MESSAGE_LIMIT") or 40)
    except ValueError as exc:
        raise ConfigError("DAILY_MESSAGE_LIMIT must be a whole number, e.g. 40") from exc

    try:
        resume_limit = int(_first_set("RESUME_DAILY_LIMIT") or 5)
    except ValueError as exc:
        raise ConfigError("RESUME_DAILY_LIMIT must be a whole number, e.g. 5") from exc

    return Settings(
        gemini_api_key=api_key,
        gemini_base_url=base_url.rstrip("/"),
        database_url=_first_set("DATABASE_URL"),
        jobs_mcp_url=_first_set("JOBS_MCP_URL"),
        budget_cap_inr=cap,
        daily_message_limit=daily_limit,
        resume_daily_limit=resume_limit,
        cookie_secure=(_first_set("COOKIE_SECURE") or "").lower() in {"1", "true", "yes"},
        admin_username=_first_set("ADMIN_USERNAME"),
        admin_password=_first_set("ADMIN_PASSWORD"),
        session_secret=_first_set("SESSION_SECRET"),
        admin_public=(_first_set("ADMIN_PUBLIC") or "").lower() in {"1", "true", "yes"},
    )
