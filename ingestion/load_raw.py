"""Load the NHANES files after verifying their SHA-256 checksums (SPEC section 2.1).

The complete-case files are the analysis cohorts. The full files are used only to add
`ucod_leading`, joined one to one on `sampleID`.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"

FILES: dict[str, dict] = {
    "NHANES3.xlsx": {
        "rows": 18825,
        "cols": 89,
        "sha256": "65e406536dac81352f8a71f810908ad7451b386954acaa14d9c8358c50c074e7",
    },
    "NHANES4.xlsx": {
        "rows": 55081,
        "cols": 89,
        "sha256": "722cce494f45421b1ac5d3783f18a2440963e5ad760d05c6e5ec9782a2109645",
    },
    "NHANES3_age_complete_cases.xls": {
        "rows": 13472,
        "cols": 50,
        "sha256": "d3d72c1c9974960555b8db7332b6a46fbe5ef31234d332b66bcd8159c7dbe72f",
    },
    "NHANES4_age_complete_cases.xls": {
        "rows": 25250,
        "cols": 50,
        "sha256": "82bb1706d394600439a98ed30cd6b971d396ce98c67876533d010727e5a0a62e",
    },
}

COHORTS: dict[str, dict[str, str]] = {
    "nhanes3": {"complete": "NHANES3_age_complete_cases.xls", "full": "NHANES3.xlsx"},
    "nhanes4": {"complete": "NHANES4_age_complete_cases.xls", "full": "NHANES4.xlsx"},
}

COMPLETE_CASE_COLUMNS: list[str] = [
    "sampleID", "year", "wave", "gender", "age", "education", "edu", "ethnicity", "race",
    "pregnant", "bmi", "height", "waist", "weight", "albumin", "albumin_gL", "alp", "lnalp",
    "bun", "lnbun", "creat", "creat_umol", "lncreat", "lncreat_umol", "glucose",
    "glucose_mmol", "ttbl", "uap", "lnuap", "lymph", "mcv", "monopa", "rbc", "rdw", "wbc",
    "crp", "lncrp", "dbp", "sbp", "meanbp", "pulse", "phpfast", "hba1c", "lnhba1c", "hdl",
    "totchol", "eligstat", "status", "permth_int", "time",
]

DERIVED_COLUMNS: list[str] = [
    "male", "event_allcause", "event_bioage", "followup_months", "age_group", "bmi_class",
]

# ucod_leading codes whose deaths count in the original `status` (SPEC section 2.2).
SELECTED_CAUSES = {1, 2, 3, 5, 6, 7, 9}
UNSELECTED_CAUSES = {4, 8, 10}


class ChecksumError(RuntimeError):
    pass


def sha256_of(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while block := fh.read(chunk):
            h.update(block)
    return h.hexdigest()


def verify_checksum(name: str, raw_dir: Path = RAW_DIR) -> str:
    """Return the file's hash, or raise ChecksumError if it differs from SPEC 2.1."""
    path = raw_dir / name
    actual = sha256_of(path)
    expected = FILES[name]["sha256"]
    if actual != expected:
        raise ChecksumError(f"{name}: SHA-256 {actual} does not match expected {expected}")
    return actual


def read_file(name: str, raw_dir: Path = RAW_DIR, verify: bool = True, **kwargs) -> pd.DataFrame:
    if verify:
        verify_checksum(name, raw_dir)
    df = pd.read_excel(raw_dir / name, engine="calamine", **kwargs)
    df["sampleID"] = df["sampleID"].astype(str)
    return df


def load_cohort(cohort: str, raw_dir: Path = RAW_DIR, verify: bool = True) -> pd.DataFrame:
    """Complete-case cohort with `ucod_leading` joined one to one from the full file."""
    spec = COHORTS[cohort]
    cc = read_file(spec["complete"], raw_dir, verify)
    full = read_file(spec["full"], raw_dir, verify, usecols=["sampleID", "ucod_leading"])
    if full["sampleID"].duplicated().any():
        raise ValueError(f"{spec['full']}: duplicate sampleID, cannot join one to one")
    out = cc.merge(full, on="sampleID", how="left", validate="one_to_one")
    if len(out) != len(cc):
        raise ValueError(f"{cohort}: join changed the row count")
    return out


def derive_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Add the derived columns of SPEC sections 2.4 and 2.6. Returns a copy."""
    df = df.copy()
    died = (df.status == 1) | df.ucod_leading.notna()
    within = (df.wave > 0) | (df.time < 240) | (df.permth_int <= 240) | (df.status == 1)
    df["event_allcause"] = (died & within).astype(int)
    df["event_bioage"] = df.status.astype(int)
    df["followup_months"] = df.time.clip(lower=0.5).astype(float)
    df["male"] = (df.gender == 1).astype(int)
    df["age_group"] = pd.cut(
        df.age, bins=[-np.inf, 40, 60, np.inf], right=False, labels=["20-39", "40-59", "60+"]
    ).astype(str)
    df["bmi_class"] = pd.cut(
        df.bmi, bins=[-np.inf, 25, 30, np.inf], right=False, labels=["<25", "25-<30", "30+"]
    ).astype(str)
    return df
