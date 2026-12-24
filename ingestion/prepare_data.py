"""Prepare analysis cohorts (SPEC section 4.2).

1. Load each complete-case cohort, join `ucod_leading`, derive columns, write parquet.
2. Split NHANES III by a hash of `sampleID` into dev and holdout.
3. NHANES IV is the external validation cohort, locked together with the holdout.
4. Write `schema_meta.json` with statistics computed on dev only.

The holdout and NHANES IV are written to disk and never summarised here.
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ingestion.load_raw import ROOT, derive_columns, load_cohort  # noqa: E402

ARTIFACTS = ROOT / "artifacts"
CODEBOOK_PATH = ROOT / "data" / "codebook.json"

SPLIT_SEED = 20261223
HOLDOUT_FRAC = 0.20

FEATURES = [
    "age", "male", "edu", "race", "bmi", "waist", "sbp", "dbp", "pulse", "albumin", "alp",
    "bun", "creat", "glucose", "ttbl", "uap", "crp", "hdl", "totchol", "hba1c", "lymph",
    "monopa", "rdw", "mcv", "rbc", "wbc",
]
CATEGORICAL = ["male", "edu", "race", "age_group", "bmi_class"]
GROUP_ONLY = ["age_group", "bmi_class"]
ALLOWED_COLUMNS = FEATURES + GROUP_ONLY
OUTCOMES = ["event_allcause", "event_bioage"]
TIME_COLUMN = "followup_months"
KEEP_COLUMNS = (["row_order", "sampleID", "year", "wave", "pregnant", "phpfast", "status", "time",
                 "permth_int", "ucod_leading", TIME_COLUMN] + OUTCOMES + ALLOWED_COLUMNS)

CATEGORY_LABELS = {
    "male": {0: "female", 1: "male"},
    "edu": {1: "less than high school", 2: "high school", 3: "some college", 4: "college"},
    "race": {1: "White", 2: "Black", 3: "other including Hispanic"},
    "age_group": {"20-39": "20 to 39", "40-59": "40 to 59", "60+": "60 and over"},
    "bmi_class": {"<25": "under 25", "25-<30": "25 to under 30", "30+": "30 and over"},
}

# SPEC 2.5: column sets that may not all appear in one model. meanbp, weight and height
# are not in ALLOWED_COLUMNS, so sbp + dbp + pulse is the only reachable combination.
FORBIDDEN_COMBINATIONS = [
    {"columns": ["sbp", "dbp", "pulse"], "max_allowed": 2,
     "reason": "pulse equals sbp - dbp, so the three are linearly dependent"},
]

LIMITS = {
    "min_group_size": 20,
    "small_group_size": 50,
    "max_covariates": 15,
    "n_groups": [2, 4],
    "horizon_months": [12, 239],
    "max_at_months": 5,
    "bioage_blocked_from_year": 2007,
}


def is_holdout(sample_id: str, seed: int = SPLIT_SEED, frac: float = HOLDOUT_FRAC) -> bool:
    h = hashlib.sha256(f"{seed}:{sample_id}".encode()).hexdigest()[:8]
    return int(h, 16) / 2**32 < frac


def split_ids(ids: list[str]) -> tuple[list[str], list[str]]:
    """Return (dev, holdout), each sorted. Independent of input order."""
    ids = sorted(set(map(str, ids)))
    holdout = [i for i in ids if is_holdout(i)]
    hold = set(holdout)
    return [i for i in ids if i not in hold], holdout


def holdout_hash(holdout_ids: list[str]) -> str:
    return hashlib.sha256("\n".join(sorted(holdout_ids)).encode()).hexdigest()


def _f(x) -> float | None:
    x = float(x)
    return x if np.isfinite(x) else None


def build_schema_meta(dev: pd.DataFrame, codebook: list[dict]) -> dict:
    """Column metadata. Every statistic comes from the dev split only."""
    cb = {e["name"]: e for e in codebook}
    columns = {}
    for c in ALLOWED_COLUMNS:
        entry = {
            "label": cb[c]["label"],
            "description": cb[c]["description"],
            "unit": cb[c]["unit"],
            "kind": "categorical" if c in CATEGORICAL else "numeric",
            "dtype": str(dev[c].dtype),
            "aliases": cb[c]["aliases"],
            "notes": cb[c]["notes"],
            "use": "group" if c in GROUP_ONLY else "feature_and_group",
        }
        if c in CATEGORICAL:
            levels = sorted(dev[c].unique().tolist(), key=str)
            entry["levels"] = [
                {"value": v.item() if hasattr(v, "item") else v,
                 "label": CATEGORY_LABELS[c].get(v, str(v))} for v in levels]
        else:
            q = dev[c].quantile([0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99])
            entry.update(min=_f(dev[c].min()), max=_f(dev[c].max()),
                         quantiles={f"q{int(round(k * 100)):02d}": _f(v) for k, v in q.items()})
        columns[c] = entry
    return {
        "ALLOWED_COLUMNS": ALLOWED_COLUMNS,
        "FEATURES": FEATURES,
        "GROUP_COLUMNS": CATEGORICAL,
        "OUTCOMES": {
            "event_allcause": {"label": "All-cause death", "default": True},
            "event_bioage": {"label": "Original BioAge status (selected causes only)",
                             "default": False},
        },
        "TIME_COLUMN": TIME_COLUMN,
        "FORBIDDEN_COMBINATIONS": FORBIDDEN_COMBINATIONS,
        "LIMITS": LIMITS,
        "COHORTS": {"served": ["nhanes3_dev"], "locked": ["nhanes3_holdout", "nhanes4"]},
        "stats_source": "nhanes3_dev",
        "columns": columns,
    }


def main() -> int:
    ARTIFACTS.mkdir(exist_ok=True)
    codebook = json.loads(CODEBOOK_PATH.read_text(encoding="utf-8"))

    n3 = derive_columns(load_cohort("nhanes3")).rename_axis("row_order").reset_index()
    n3 = n3[KEEP_COLUMNS]
    dev_ids, hold_ids = split_ids(n3["sampleID"].tolist())
    hold = set(hold_ids)
    in_hold = n3["sampleID"].isin(hold)
    dev = n3[~in_hold].reset_index(drop=True)
    holdout = n3[in_hold].reset_index(drop=True)
    dev.to_parquet(ARTIFACTS / "nhanes3_dev.parquet", index=False)
    holdout.to_parquet(ARTIFACTS / "nhanes3_holdout.parquet", index=False)

    n4 = derive_columns(load_cohort("nhanes4")).rename_axis("row_order").reset_index()
    n4 = n4[KEEP_COLUMNS]
    n4.to_parquet(ARTIFACTS / "nhanes4.parquet", index=False)

    split = {"seed": SPLIT_SEED, "frac": HOLDOUT_FRAC,
             "rule": "sha256(f'{seed}:{id}')[:8] / 2**32 < frac",
             "holdout_sha256": holdout_hash(hold_ids), "dev": dev_ids, "holdout": hold_ids}
    (ARTIFACTS / "split_ids.json").write_text(json.dumps(split, indent=1), encoding="utf-8")

    meta = build_schema_meta(dev, codebook)
    (ARTIFACTS / "schema_meta.json").write_text(json.dumps(meta, indent=1, ensure_ascii=False),
                                                encoding="utf-8")

    # Acceptance check against SPEC 4.2. Holdout counts are totals only, as the spec lists.
    print("split               n   event_allcause  event_bioage")
    for name, d in [("nhanes3_dev", dev), ("nhanes3_holdout", holdout)]:
        print(f"{name:16} {len(d):6} {int(d.event_allcause.sum()):14} "
              f"{int(d.event_bioage.sum()):13}")
    print(f"overlap: {len(set(dev_ids) & hold)}")
    print(f"holdout sha256: {split['holdout_sha256']}")
    total = sum((ARTIFACTS / f).stat().st_size for f in
                ["nhanes3_dev.parquet", "nhanes3_holdout.parquet", "nhanes4.parquet"])
    print(f"parquet total: {total / 1e6:.2f} MB; schema_meta columns: {len(meta['columns'])}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
