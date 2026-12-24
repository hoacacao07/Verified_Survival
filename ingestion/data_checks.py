"""Data checks (SPEC section 4.1).

Writes `artifacts/data_report.json` and prints a short summary. Each check returns
`{code, level, message, details}` with level one of ok, info, warning, error.

The table checks are pure functions on a DataFrame, so tests can run them on synthetic
data. `check_section2_facts` compares the real files with the numbers in SPEC section 2.
"""

from __future__ import annotations

import json
import re
import sys
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ingestion.load_raw import (  # noqa: E402
    COHORTS,
    COMPLETE_CASE_COLUMNS,
    DERIVED_COLUMNS,
    FILES,
    RAW_DIR,
    ROOT,
    SELECTED_CAUSES,
    UNSELECTED_CAUSES,
    ChecksumError,
    derive_columns,
    read_file,
    sha256_of,
)

ARTIFACTS = ROOT / "artifacts"
CODEBOOK_PATH = ROOT / "data" / "codebook.json"

ID_COLUMN = "sampleID"
OUTCOME_COLUMNS = ["status", "time", "permth_int", "ucod_leading",
                   "event_allcause", "event_bioage", "followup_months"]
SURVEY_DESIGN_PATTERN = re.compile(r"^wt|wtmec|wtint|sdmv|psu|strat", re.IGNORECASE)
CORR_THRESHOLD = 0.95

# Pairs above 0.95 that SPEC section 2.5 already names as duplicates or transforms.
KNOWN_REDUNDANT = {
    frozenset(p) for p in [
        ("albumin", "albumin_gL"), ("alp", "lnalp"), ("bun", "lnbun"),
        ("creat", "creat_umol"), ("creat", "lncreat"), ("creat", "lncreat_umol"),
        ("creat_umol", "lncreat"), ("creat_umol", "lncreat_umol"), ("lncreat", "lncreat_umol"),
        ("glucose", "glucose_mmol"), ("uap", "lnuap"), ("crp", "lncrp"),
        ("hba1c", "lnhba1c"), ("education", "edu"), ("ethnicity", "race"),
        ("gender", "male"), ("bmi", "weight"), ("sbp", "meanbp"), ("dbp", "meanbp"),
        ("sbp", "pulse"), ("bmi", "bmi_class"), ("age", "age_group"),
        ("year", "wave"),  # design columns, one survey year per wave in NHANES IV
    ]
}

# SPEC section 2 numbers, measured on the real files.
SECTION2_EXPECTED = {
    "nhanes3": {"n": 13472, "event_allcause": 4077, "event_bioage": 2667, "time_zero": 4,
                "missing_cause_status1": 42, "selected_after_240_status0": 451,
                "waves": [0]},
    "nhanes4": {"n": 25250, "event_allcause": 3476, "event_bioage": 1920, "time_zero": 4,
                "missing_cause_status1": 8, "selected_after_240_status0": 0,
                "waves": [1, 2, 3, 4, 5, 6], "years": [1999, 2001, 2003, 2005, 2007, 2009]},
}


def check(code: str, level: str, message: str, details: dict | None = None) -> dict:
    return {"code": code, "level": level, "message": message, "details": details or {}}


def _jsonable(obj):
    if isinstance(obj, dict):
        return {str(k): _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple, set)):
        return [_jsonable(v) for v in obj]
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        return None if not np.isfinite(obj) else float(obj)
    if isinstance(obj, float) and not np.isfinite(obj):
        return None
    if isinstance(obj, np.bool_):
        return bool(obj)
    return obj


# ---------------------------------------------------------------- table checks


def check_checksum(name: str, raw_dir: Path = RAW_DIR) -> dict:
    path = raw_dir / name
    if not path.exists():
        return check("checksum", "error", f"{name} is missing from {raw_dir}", {"file": name})
    actual = sha256_of(path)
    expected = FILES[name]["sha256"]
    if actual == expected:
        return check("checksum", "ok", f"{name} SHA-256 matches", {"file": name})
    return check("checksum", "error", f"{name} SHA-256 differs",
                 {"file": name, "expected": expected, "actual": actual})


def check_expected_columns(df: pd.DataFrame, expected: list[str]) -> dict:
    missing = [c for c in expected if c not in df.columns]
    extra = [c for c in df.columns if c not in expected]
    if missing:
        return check("expected_columns", "error", f"{len(missing)} expected columns missing",
                     {"missing": missing, "extra": extra})
    level = "info" if extra else "ok"
    return check("expected_columns", level, f"All {len(expected)} expected columns present",
                 {"missing": [], "extra": extra})


def check_dtypes(df: pd.DataFrame) -> dict:
    bad = [c for c in df.columns if c != ID_COLUMN and df[c].dtype == object]
    if bad:
        return check("dtype", "error", f"{len(bad)} non-numeric columns besides {ID_COLUMN}",
                     {"non_numeric": bad})
    return check("dtype", "ok", f"All columns except {ID_COLUMN} are numeric",
                 {"dtypes": {c: str(t) for c, t in df.dtypes.items()}})


def check_missing(df: pd.DataFrame, allowed_missing: tuple[str, ...] = ("ucod_leading",)) -> dict:
    share = df.isna().mean()
    nonzero = {c: round(float(v), 6) for c, v in share.items() if v > 0}
    unexpected = {c: v for c, v in nonzero.items() if c not in allowed_missing}
    if unexpected:
        return check("missing_share", "error",
                     f"{len(unexpected)} columns have missing values in a complete-case table",
                     {"missing_share": nonzero})
    return check("missing_share", "ok", "No missing values outside the allowed columns",
                 {"missing_share": nonzero})


def check_duplicate_ids(df: pd.DataFrame) -> dict:
    if ID_COLUMN not in df.columns:
        return check("duplicate_ids", "error", f"{ID_COLUMN} column absent")
    dups = df.loc[df[ID_COLUMN].duplicated(keep=False), ID_COLUMN]
    if len(dups):
        return check("duplicate_ids", "error", f"{dups.nunique()} duplicated {ID_COLUMN} values",
                     {"examples": dups.unique()[:10].tolist()})
    return check("duplicate_ids", "ok", f"No duplicate {ID_COLUMN}")


def check_has_survival_columns(df: pd.DataFrame) -> dict:
    present = all(c in df.columns for c in ("time", "status"))
    return check("has_survival_columns", "ok" if present else "error",
                 "time and status present" if present else "time or status missing",
                 {"value": present})


def check_has_survey_weights(df: pd.DataFrame) -> dict:
    hits = [c for c in df.columns if SURVEY_DESIGN_PATTERN.search(str(c))]
    found = bool(hits)
    msg = (f"Survey design columns found: {hits}" if found
           else "No survey weights, PSU or strata. Analyses are unweighted")
    return check("has_survey_weights", "info", msg, {"value": found, "columns": hits})


def check_time(df: pd.DataFrame) -> dict:
    if "time" not in df.columns:
        return check("time_values", "error", "time column absent")
    neg = int((df.time < 0).sum())
    zero = int((df.time == 0).sum())
    details = {"negative": neg, "zero": zero, "min": df.time.min(), "max": df.time.max()}
    if neg:
        return check("time_values", "error", f"{neg} rows with negative time", details)
    if zero:
        return check("time_values", "warning",
                     f"{zero} rows with time=0, set to 0.5 months in followup_months", details)
    return check("time_values", "ok", "All times positive", details)


def check_constant_columns(df: pd.DataFrame) -> dict:
    const = [c for c in df.columns if df[c].nunique(dropna=False) <= 1]
    level = "info" if const else "ok"
    return check("constant_columns", level,
                 f"Constant columns: {const}" if const else "No constant columns",
                 {"columns": const})


def _numeric_candidates(df: pd.DataFrame, exclude: set[str]) -> list[str]:
    return [c for c in df.columns if c not in exclude and c != ID_COLUMN
            and pd.api.types.is_numeric_dtype(df[c]) and df[c].nunique() > 1]


def check_outcome_leakage(df: pd.DataFrame, threshold: float = CORR_THRESHOLD) -> dict:
    outcomes = [c for c in OUTCOME_COLUMNS if c in df.columns and df[c].nunique() > 1]
    cands = _numeric_candidates(df, set(OUTCOME_COLUMNS))
    if not outcomes or not cands:
        return check("outcome_leakage", "ok", "Nothing to compare", {"pairs": []})
    rho = df[cands + outcomes].corr(method="spearman").loc[cands, outcomes]
    pairs = [{"column": c, "outcome": o, "spearman": round(float(rho.loc[c, o]), 4)}
             for c in cands for o in outcomes if abs(rho.loc[c, o]) > threshold]
    if pairs:
        return check("outcome_leakage", "error",
                     f"{len(pairs)} columns have |Spearman| > {threshold} with an outcome",
                     {"pairs": pairs})
    max_abs = float(rho.abs().max().max())
    return check("outcome_leakage", "ok",
                 f"No column has |Spearman| > {threshold} with an outcome",
                 {"pairs": [], "max_abs_spearman": round(max_abs, 4)})


def check_redundant_pairs(df: pd.DataFrame, threshold: float = CORR_THRESHOLD) -> dict:
    cands = _numeric_candidates(df, set(OUTCOME_COLUMNS))
    rho = df[cands].corr(method="spearman")
    known, unknown = [], []
    for i, a in enumerate(cands):
        for b in cands[i + 1:]:
            r = rho.loc[a, b]
            if abs(r) > threshold:
                item = {"a": a, "b": b, "spearman": round(float(r), 4)}
                (known if frozenset((a, b)) in KNOWN_REDUNDANT else unknown).append(item)
    if unknown:
        return check("redundant_pairs", "warning",
                     f"{len(unknown)} redundant pairs not listed in SPEC 2.5",
                     {"known": known, "unknown": unknown})
    return check("redundant_pairs", "info",
                 f"{len(known)} redundant pairs, all listed in SPEC 2.5",
                 {"known": known, "unknown": []})


def check_cause_rule(df: pd.DataFrame) -> dict:
    """SPEC 2.2: status=1 only for selected causes; codes 4, 8, 10 always have status=0."""
    need = {"status", "ucod_leading", "wave", "permth_int"}
    if not need <= set(df.columns):
        missing = sorted(need - set(df.columns))
        return check("cause_status_rule", "error", f"Columns missing: {missing}")
    u = df.ucod_leading
    unselected_status1 = int((u.isin(UNSELECTED_CAUSES) & (df.status == 1)).sum())
    sel0 = u.isin(SELECTED_CAUSES) & (df.status == 0)
    after_cap = sel0 & (df.wave == 0) & (df.permth_int > 240)
    unexplained = int((sel0 & ~after_cap).sum())
    missing_status1 = int((u.isna() & (df.status == 1)).sum())
    details = {
        "unselected_cause_with_status1": unselected_status1,
        "selected_cause_status0_after_month240": int(after_cap.sum()),
        "selected_cause_status0_unexplained": unexplained,
        "missing_cause_with_status1": missing_status1,
        "status1_with_cause": {int(k): int(v) for k, v in
                               u[df.status == 1].value_counts().sort_index().items()},
        "status0_with_cause": {int(k): int(v) for k, v in
                               u[df.status == 0].value_counts().sort_index().items()},
    }
    if unselected_status1 or unexplained:
        return check("cause_status_rule", "error",
                     f"{unselected_status1 + unexplained} rows break the 4/8/10 rule", details)
    return check("cause_status_rule", "ok", "Zero exceptions to the 4/8/10 rule", details)


def check_cause_codes_by_year(df: pd.DataFrame) -> dict:
    if not {"year", "ucod_leading"} <= set(df.columns):
        return check("cause_codes_by_year", "error", "year or ucod_leading missing")
    by_year = {int(y): sorted(int(c) for c in g.dropna().unique())
               for y, g in df.groupby("year")["ucod_leading"]}
    restricted = [y for y, codes in by_year.items() if codes and set(codes) <= {1, 2, 10}]
    if restricted:
        return check("cause_codes_by_year", "warning",
                     f"Only codes 1, 2, 10 from survey year {min(restricted)}. "
                     "event_bioage is not comparable from then on",
                     {"codes_by_year": by_year, "restricted_years": restricted})
    return check("cause_codes_by_year", "ok", "All survey years carry the full cause list",
                 {"codes_by_year": by_year, "restricted_years": []})


def run_table_checks(df: pd.DataFrame, expected_columns: list[str]) -> list[dict]:
    """Run the SPEC 4.1 table checks. `df` may already carry ucod_leading and derived columns."""
    results = [
        check_expected_columns(df, expected_columns),
        check_dtypes(df),
        check_missing(df),
        check_duplicate_ids(df),
        check_has_survival_columns(df),
        check_has_survey_weights(df),
        check_time(df),
        check_constant_columns(df),
    ]
    if results[1]["level"] == "error":
        return results
    results += [check_outcome_leakage(df), check_redundant_pairs(df)]
    if "ucod_leading" in df.columns:
        results += [check_cause_rule(df), check_cause_codes_by_year(df)]
    return results


# ---------------------------------------------------------- real-data checks


def check_shape(df: pd.DataFrame, name: str) -> dict:
    exp = (FILES[name]["rows"], FILES[name]["cols"])
    ok = df.shape == exp
    return check("shape", "ok" if ok else "error",
                 f"{name} has {df.shape[0]} rows and {df.shape[1]} columns"
                 + ("" if ok else f", expected {exp[0]} and {exp[1]}"),
                 {"file": name, "actual": list(df.shape), "expected": list(exp)})


def check_subset_of_full(cc: pd.DataFrame, full: pd.DataFrame) -> dict:
    """Every complete-case row exists in the full file with identical values."""
    m = cc.merge(full, on=ID_COLUMN, how="left", suffixes=("", "__full"), indicator=True)
    absent = int((m["_merge"] != "both").sum())
    diffs = {}
    for c in cc.columns:
        if c == ID_COLUMN or f"{c}__full" not in m:
            continue
        a, b = m[c].to_numpy(dtype=float), m[f"{c}__full"].to_numpy(dtype=float)
        bad = ~np.isclose(a, b, rtol=1e-6, atol=1e-9, equal_nan=True)
        if bad.any():
            diffs[c] = {"rows": int(bad.sum()), "max_abs_diff": float(np.nanmax(np.abs(a - b)))}
    ok = absent == 0 and not diffs
    return check("subset_of_full", "ok" if ok else "error",
                 "Every complete-case row matches the full file" if ok
                 else f"{absent} rows absent from full file, {len(diffs)} columns differ",
                 {"absent": absent, "differing_columns": diffs})


def check_section2_facts(cohort: str, df: pd.DataFrame) -> dict:
    """Compare derived counts with SPEC 2.1 to 2.4. `df` has ucod_leading and derived columns."""
    exp = SECTION2_EXPECTED[cohort]
    actual = {
        "n": len(df),
        "event_allcause": int(df.event_allcause.sum()),
        "event_bioage": int(df.event_bioage.sum()),
        "time_zero": int((df.time == 0).sum()),
        "missing_cause_status1": int((df.ucod_leading.isna() & (df.status == 1)).sum()),
        "selected_after_240_status0": int((df.ucod_leading.isin(SELECTED_CAUSES)
                                           & (df.status == 0) & (df.wave == 0)
                                           & (df.permth_int > 240)).sum()),
        "waves": sorted(int(w) for w in df.wave.unique()),
    }
    if "years" in exp:
        actual["years"] = sorted(int(y) for y in df.year.unique())
    if cohort == "nhanes3":
        # SPEC 2.4: nobody censored before month 240 under event_allcause.
        actual["censored_before_240_allcause"] = int(
            ((df.event_allcause == 0) & (df.time < 240)).sum())
        exp = {**exp, "censored_before_240_allcause": 0}
    mismatches = {k: {"expected": exp[k], "actual": actual[k]}
                  for k in exp if actual.get(k) != exp[k]}
    return check("section2_facts", "error" if mismatches else "ok",
                 f"{len(mismatches)} differences from SPEC section 2" if mismatches
                 else "All SPEC section 2 counts reproduced",
                 {"actual": actual, "mismatches": mismatches})


def check_codebook(codebook: list[dict], expected_names: list[str]) -> dict:
    names = [e["name"] for e in codebook]
    missing = sorted(set(expected_names) - set(names))
    extra = sorted(set(names) - set(expected_names))
    dup = sorted({n for n in names if names.count(n) > 1})
    roles = {"id", "design", "feature", "redundant", "outcome", "derived"}
    bad_roles = [e["name"] for e in codebook if e.get("role") not in roles]
    required = {"name", "label", "description", "unit", "dtype", "role", "aliases", "notes"}
    incomplete = [e.get("name") for e in codebook if not required <= set(e)]
    ok = not (missing or extra or dup or bad_roles or incomplete)
    return check("codebook_coverage", "ok" if ok else "error",
                 f"Codebook has {len(names)} entries for {len(expected_names)} columns",
                 {"entries": len(names), "expected": len(expected_names), "missing": missing,
                  "extra": extra, "duplicates": dup, "bad_roles": bad_roles,
                  "incomplete": incomplete})


# ------------------------------------------------------------------- main


def build_report(raw_dir: Path = RAW_DIR) -> dict:
    report: dict = {"generated_at": datetime.now(UTC).isoformat(timespec="seconds"),
                    "files": [check_checksum(n, raw_dir) for n in FILES],
                    "cohorts": {}}
    if any(c["level"] == "error" for c in report["files"]):
        report["flags"] = {}
        return report
    codebook = json.loads(CODEBOOK_PATH.read_text(encoding="utf-8"))
    expected_names = COMPLETE_CASE_COLUMNS + ["ucod_leading"] + DERIVED_COLUMNS
    report["codebook"] = check_codebook(codebook, expected_names)

    for cohort, spec in COHORTS.items():
        cc = read_file(spec["complete"], raw_dir, verify=False)
        full = read_file(spec["full"], raw_dir, verify=False)
        checks = [check_shape(cc, spec["complete"]), check_shape(full, spec["full"]),
                  check_subset_of_full(cc, full)]
        df = cc.merge(full[[ID_COLUMN, "ucod_leading"]], on=ID_COLUMN, how="left",
                      validate="one_to_one")
        checks += run_table_checks(df, COMPLETE_CASE_COLUMNS + ["ucod_leading"])
        checks.append(check_section2_facts(cohort, derive_columns(df)))
        report["cohorts"][cohort] = checks

    def flag(code):
        vals = [c["details"]["value"] for cs in report["cohorts"].values()
                for c in cs if c["code"] == code]
        return all(vals) if code == "has_survival_columns" else any(vals)

    report["flags"] = {"has_survival_columns": flag("has_survival_columns"),
                       "has_survey_weights": flag("has_survey_weights")}
    return _jsonable(report)


def summarize(report: dict) -> str:
    lines = ["VeriSurv data report", "=" * 20]
    for c in report["files"]:
        lines.append(f"[{c['level']:7}] {c['code']:22} {c['message']}")
    if "codebook" in report:
        c = report["codebook"]
        lines.append(f"[{c['level']:7}] {c['code']:22} {c['message']}")
    for cohort, checks in report["cohorts"].items():
        lines.append(f"-- {cohort}")
        for c in checks:
            lines.append(f"[{c['level']:7}] {c['code']:22} {c['message']}")
    lines.append(f"flags: {report.get('flags')}")
    n_err = sum(c["level"] == "error" for c in _all_checks(report))
    lines.append(f"errors: {n_err}")
    return "\n".join(lines)


def _all_checks(report: dict) -> list[dict]:
    out = list(report["files"])
    if "codebook" in report:
        out.append(report["codebook"])
    for cs in report["cohorts"].values():
        out += cs
    return out


def main() -> int:
    try:
        report = build_report()
    except ChecksumError as exc:
        print(f"checksum error: {exc}", file=sys.stderr)
        return 1
    ARTIFACTS.mkdir(exist_ok=True)
    (ARTIFACTS / "data_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(summarize(report))
    return 1 if any(c["level"] == "error" for c in _all_checks(report)) else 0


if __name__ == "__main__":
    sys.exit(main())
