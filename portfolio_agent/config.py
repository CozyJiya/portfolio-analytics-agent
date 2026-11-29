"""Central configuration, read from environment variables (optionally a .env file)."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

try:  # python-dotenv is optional at runtime
    from dotenv import load_dotenv

    load_dotenv()
except ImportError:  # pragma: no cover
    pass

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def _env_int(name: str, default: int) -> int:
    try:
        return int(os.getenv(name, default))
    except ValueError:
        return default


def _env_float(name: str, default: float) -> float:
    try:
        return float(os.getenv(name, default))
    except ValueError:
        return default


@dataclass(frozen=True)
class Settings:
    # Data
    data_dir: Path = field(default_factory=lambda: Path(os.getenv("PA_DATA_DIR", PROJECT_ROOT / "data")))
    schema_path: Path = field(
        default_factory=lambda: Path(os.getenv("PA_SCHEMA_PATH", PROJECT_ROOT / "database_schema.sql"))
    )
    ground_truth_path: Path = field(
        default_factory=lambda: Path(os.getenv("PA_GROUND_TRUTH", PROJECT_ROOT / "ground_truth_dataset.json"))
    )

    # LLM
    gemini_api_key: str | None = field(
        default_factory=lambda: os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
    )
    gemini_model: str = field(default_factory=lambda: os.getenv("GEMINI_MODEL", "gemini-3.8-flash"))
    llm_max_retries: int = field(default_factory=lambda: _env_int("PA_LLM_MAX_RETRIES", 4))

    # Agent
    max_agent_steps: int = field(default_factory=lambda: _env_int("PA_MAX_AGENT_STEPS", 8))
    max_question_chars: int = field(default_factory=lambda: _env_int("PA_MAX_QUESTION_CHARS", 1000))

    # SQL execution guard-rails
    sql_max_rows: int = field(default_factory=lambda: _env_int("PA_SQL_MAX_ROWS", 500))
    sql_timeout_s: float = field(default_factory=lambda: _env_float("PA_SQL_TIMEOUT_S", 5.0))
    sql_max_vm_steps: int = field(default_factory=lambda: _env_int("PA_SQL_MAX_VM_STEPS", 5_000_000))
    rows_shown_to_llm: int = field(default_factory=lambda: _env_int("PA_ROWS_SHOWN_TO_LLM", 50))


def get_settings() -> Settings:
    return Settings()
