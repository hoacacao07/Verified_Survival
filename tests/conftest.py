import json
import os
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from ingestion.load_raw import COMPLETE_CASE_COLUMNS, FILES, RAW_DIR  # noqa: E402

REAL_DATA_PRESENT = all((RAW_DIR / name).exists() for name in FILES)
REAL_ARTIFACTS = ROOT / "artifacts"


def pytest_collection_modifyitems(config, items):
    if REAL_DATA_PRESENT:
        return
    skip = pytest.mark.skip(reason="real NHANES files absent from data/raw/")
    for item in items:
        if "realdata" in item.keywords:
            item.add_marker(skip)


def make_synthetic(n: int = 200, seed: int = 0) -> pd.DataFrame:
    """A clean synthetic complete-case table with ucod_leading, following SPEC 2.2."""
    rng = np.random.default_rng(seed)
    df = pd.DataFrame({"sampleID": [f"1991_{i}" for i in range(n)]})
    for c in COMPLETE_CASE_COLUMNS[1:]:
        df[c] = rng.normal(50, 10, n).round(2)
    df["year"], df["wave"], df["eligstat"] = 1991, 0, 1
    df["gender"] = rng.integers(1, 3, n)
    df["age"] = rng.integers(20, 90, n)
    df["edu"] = rng.integers(1, 5, n)
    df["race"] = rng.integers(1, 4, n)
    df["bmi"] = rng.uniform(17, 40, n).round(1)
    df["time"] = rng.integers(1, 241, n)
    df["permth_int"] = df["time"] + rng.integers(0, 10, n)
    cause = rng.choice([np.nan, np.nan, 1, 2, 3, 4, 5, 8, 10], n)
    df["ucod_leading"] = cause
    df["status"] = pd.Series(cause).isin([1, 2, 3, 5, 6, 7, 9]).astype(int)
    return df


@pytest.fixture
def synthetic():
    return make_synthetic()


def _build_synthetic_artifacts() -> Path:
    """Synthetic artifacts so API and agent tests never need the real data."""
    from ingestion.load_raw import derive_columns
    from ingestion.prepare_data import build_schema_meta

    d = Path(tempfile.mkdtemp(prefix="verisurv_art_"))
    rng = np.random.default_rng(7)
    df = derive_columns(make_synthetic(800, 1))
    hazard = np.exp(0.04 * (df.age - 50) + 0.3 * df.male)
    t = rng.exponential(200 / hazard)
    df["followup_months"] = np.minimum(t, 240).clip(0.5)
    df["event_allcause"] = (t < 240).astype(int)
    df["event_bioage"] = ((t < 240) & (rng.random(len(df)) < 0.6)).astype(int)
    df["row_order"] = np.arange(len(df))
    df.to_parquet(d / "nhanes3_dev.parquet", index=False)
    codebook = json.loads((ROOT / "data" / "codebook.json").read_text(encoding="utf-8"))
    (d / "schema_meta.json").write_text(json.dumps(build_schema_meta(df, codebook)),
                                        encoding="utf-8")
    (d / "feature_selection.json").write_text(json.dumps({"consensus": ["rdw"], "votes": {}}))
    return d


if "ARTIFACTS_DIR" not in os.environ:
    os.environ["ARTIFACTS_DIR"] = str(_build_synthetic_artifacts())
os.environ.pop("LLM_API_KEY", None)
os.environ.pop("LLM_MODEL", None)
os.environ["TRACE_PATH"] = str(Path(tempfile.mkdtemp(prefix="verisurv_tr_")) / "trace.jsonl")
