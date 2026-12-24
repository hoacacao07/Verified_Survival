"""Settings and data access. Secrets come only from environment variables (SPEC rule 7)."""

from __future__ import annotations

import json
import os
from functools import lru_cache
from pathlib import Path

import pandas as pd

from ingestion.prepare_data import (
    ALLOWED_COLUMNS,
    CATEGORICAL,
    FEATURES,
    FORBIDDEN_COMBINATIONS,
    GROUP_ONLY,
    LIMITS,
    TIME_COLUMN,
)

ROOT = Path(__file__).resolve().parents[1]
ARTIFACTS = Path(os.environ.get("ARTIFACTS_DIR", ROOT / "artifacts"))
VERSION = "0.1.0"

__all__ = ["ALLOWED_COLUMNS", "CATEGORICAL", "FEATURES", "FORBIDDEN_COMBINATIONS", "GROUP_ONLY",
           "LIMITS", "TIME_COLUMN", "ARTIFACTS", "VERSION", "Settings", "settings"]

DEFAULT_COHORT = "nhanes3_dev"
LOCKED_COHORTS = {"nhanes3_holdout", "nhanes4"}
CODEBOOK_PATH = ROOT / "data" / "codebook.json"


class Settings:
    """Read on access so tests can change the environment."""

    @property
    def port(self) -> int:
        return int(os.environ.get("PORT", "7860"))

    @property
    def llm_provider(self) -> str:
        return os.environ.get("LLM_PROVIDER", "gemini")

    @property
    def llm_model(self) -> str | None:
        return os.environ.get("LLM_MODEL") or None  # no default in code, SPEC 9.2

    @property
    def llm_api_key(self) -> str | None:
        return os.environ.get("LLM_API_KEY") or None

    @property
    def llm_enabled(self) -> bool:
        return bool(self.llm_api_key and self.llm_model)

    @property
    def trace_path(self) -> Path:
        return Path(os.environ.get("TRACE_PATH", ROOT / "traces" / "trace.jsonl"))

    @property
    def enabled_cohorts(self) -> list[str]:
        """The locked cohorts may be served only after the holdout lock file exists."""
        raw = os.environ.get("ENABLED_COHORTS", DEFAULT_COHORT)
        names = [c.strip() for c in raw.split(",") if c.strip()]
        if not (ARTIFACTS / "holdout.lock").exists():
            names = [c for c in names if c not in LOCKED_COHORTS]
        return names or [DEFAULT_COHORT]


settings = Settings()


@lru_cache(maxsize=4)
def load_cohort(name: str = DEFAULT_COHORT) -> pd.DataFrame:
    if name not in settings.enabled_cohorts:
        raise PermissionError(f"cohort {name} is not enabled")
    return pd.read_parquet(ARTIFACTS / f"{name}.parquet")


@lru_cache(maxsize=1)
def schema_meta() -> dict:
    path = ARTIFACTS / "schema_meta.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


@lru_cache(maxsize=1)
def codebook() -> list[dict]:
    return json.loads(CODEBOOK_PATH.read_text(encoding="utf-8"))


def unit_of(column: str) -> str:
    for e in codebook():
        if e["name"] == column:
            return e["unit"]
    return ""
