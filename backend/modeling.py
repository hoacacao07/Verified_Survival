"""Analyses (SPEC section 6). Every function returns an AnalysisResult and never raises on an
expected statistical problem: it returns blocked=True with a reason instead.
"""

from __future__ import annotations

import math
import warnings

import numpy as np
import pandas as pd

from backend.config import (
    ALLOWED_COLUMNS,
    CATEGORICAL,
    FORBIDDEN_COMBINATIONS,
    LIMITS,
    TIME_COLUMN,
    unit_of,
)
from backend.schemas import AnalysisResult, Warning_
from backend.warnings_catalog import blocked, warn
from ingestion.prepare_data import CATEGORY_LABELS

SEED = 20261223
MIN_GROUP = LIMITS["min_group_size"]
SMALL_GROUP = LIMITS["small_group_size"]
MAX_CURVE_POINTS = 300
EPV_MIN = 10
VIF_MAX = 10.0
PH_ALPHA = 0.05


# ------------------------------------------------------------------ helpers


def sanitize(obj, path: str = "", bad: list[str] | None = None):
    """Turn numpy scalars into Python types and NaN or infinity into None, recording paths."""
    if bad is None:
        bad = []
    if isinstance(obj, dict):
        return {str(k): sanitize(v, f"{path}.{k}" if path else str(k), bad) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [sanitize(v, f"{path}[{i}]", bad) for i, v in enumerate(obj)]
    if isinstance(obj, (bool, np.bool_)):
        return bool(obj)
    if isinstance(obj, (int, np.integer)):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        f = float(obj)
        if not math.isfinite(f):
            bad.append(path)
            return None
        return f
    return obj


def _finish(metrics: dict, sample_meta: dict, warns: list[Warning_],
            plot_payload: dict | None) -> AnalysisResult:
    bad: list[str] = []
    metrics = sanitize(metrics, "metrics", bad)
    sample_meta = sanitize(sample_meta, "sample_meta", bad)
    plot_payload = sanitize(plot_payload, "plot", []) if plot_payload is not None else None
    allw = [warn("UNWEIGHTED"), *warns]
    if bad:
        allw.append(warn("NON_FINITE", fields=", ".join(bad[:5])))
    return AnalysisResult(metrics=metrics, sample_meta=sample_meta, warnings=allw,
                          plot_payload=plot_payload)


def _validate_columns(columns: list[str]) -> str | None:
    unknown = [c for c in columns if c not in ALLOWED_COLUMNS]
    if unknown:
        return f"Unknown: {', '.join(unknown)}. Allowed: {', '.join(ALLOWED_COLUMNS)}."
    return None


def _forbidden(columns: list[str]) -> str | None:
    s = set(columns)
    for rule in FORBIDDEN_COMBINATIONS:
        hit = [c for c in rule["columns"] if c in s]
        if len(hit) > rule["max_allowed"]:
            return f"{' + '.join(hit)}: {rule['reason']}."
    return None


def _common_checks(df: pd.DataFrame, columns: list[str], outcome: str) -> AnalysisResult | None:
    if (msg := _validate_columns(columns)) is not None:
        return blocked("UNKNOWN_COLUMN", msg)
    if (msg := _forbidden(columns)) is not None:
        return blocked("FORBIDDEN_COMBINATION", msg)
    missing = [c for c in [*columns, outcome, TIME_COLUMN] if c not in df.columns]
    if missing:
        return blocked("UNKNOWN_COLUMN", f"Missing from data: {', '.join(missing)}.")
    if (df[TIME_COLUMN] < 0).any():
        return blocked("INVALID_TIME")
    if outcome == "event_bioage" and "year" in df and (df["year"] >= 2007).any():
        return blocked("OUTCOME_NOT_COMPARABLE",
                       "Survey years 2007 and later record only cause codes 1, 2 and 10.")
    if len(df) < MIN_GROUP:
        return blocked("GROUP_TOO_SMALL", f"The sample has {len(df)} people.",
                       {"n": len(df), "outcome": outcome})
    if int(df[outcome].sum()) == 0:
        return blocked("NO_EVENTS", sample_meta={"n": len(df), "outcome": outcome})
    return None


def _ordered(df: pd.DataFrame) -> pd.DataFrame:
    """Deterministic row order. lifelines ranks tied event times by input order (DECISIONS D012)."""
    if "row_order" in df.columns:
        return df.sort_values("row_order", kind="mergesort").reset_index(drop=True)
    return df.reset_index(drop=True)


def _design(df: pd.DataFrame, covariates: list[str]) -> tuple[pd.DataFrame, dict[str, str]]:
    """Numeric columns as is, categorical columns one-hot with the first level dropped."""
    parts, units = [], {}
    for c in covariates:
        if c in CATEGORICAL and c != "male":
            levels = sorted(df[c].unique(), key=str)
            ref = levels[0]
            for lv in levels[1:]:
                name = f"{c}={lv}"
                parts.append((df[c] == lv).astype(float).rename(name))
                units[name] = f"{c} {lv} vs {ref}"
        else:
            parts.append(df[c].astype(float).rename(c))
            units[c] = ("male vs female" if c == "male" else f"per 1 {unit_of(c)}".strip())
    return pd.concat(parts, axis=1), units


def vif(X: pd.DataFrame) -> dict[str, float]:
    cols = [c for c in X.columns if X[c].std() > 0]
    if len(cols) < 2:
        return {c: 1.0 for c in cols}
    corr = np.corrcoef(X[cols].to_numpy(), rowvar=False)
    try:
        inv = np.linalg.inv(corr)
        return {c: float(inv[i, i]) for i, c in enumerate(cols)}
    except np.linalg.LinAlgError:
        return {c: math.inf for c in cols}


def _collinear_warning(X: pd.DataFrame) -> tuple[list[Warning_], dict]:
    v = vif(X)
    high = [k for k, val in v.items() if not math.isfinite(val) or val > VIF_MAX]
    return ([warn("COLLINEAR", terms=", ".join(high))] if high else []), v


# --------------------------------------------------------------- baseline


def run_mortality_baseline(df: pd.DataFrame, covariates: list[str], horizon_months: int = 120,
                           outcome: str = "event_allcause",
                           cohort: str = "nhanes3_dev") -> AnalysisResult:
    from sklearn.compose import ColumnTransformer
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import brier_score_loss, roc_auc_score
    from sklearn.model_selection import StratifiedKFold
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import OneHotEncoder, StandardScaler

    covariates = list(dict.fromkeys(covariates))
    if not covariates:
        return blocked("MISSING_ARGUMENT", "covariates is empty.")
    if (b := _common_checks(df, covariates, outcome)) is not None:
        return b
    if not 12 <= horizon_months <= 239:
        return blocked("INVALID_TIME", "horizon_months must be between 12 and 239.")
    if "wave" in df and (df["wave"] != 0).any():
        return blocked("UNSUPPORTED_COHORT", "Its death-by-horizon label is censored elsewhere.")

    df = _ordered(df)
    y = ((df[outcome] == 1) & (df[TIME_COLUMN] <= horizon_months)).astype(int).to_numpy()
    n, events = len(df), int(y.sum())
    meta = {"cohort": cohort, "n": n, "events": events, "outcome": outcome,
            "horizon_months": horizon_months, "variables": covariates}
    if events == 0:
        return blocked("NO_EVENTS", f"No deaths by month {horizon_months}.", meta)
    if min(events, n - events) < 5:
        return blocked("GROUP_TOO_SMALL", "Fewer than 5 people in one outcome class.", meta)

    cat = [c for c in covariates if c in CATEGORICAL]
    num = [c for c in covariates if c not in CATEGORICAL]
    X = df[covariates].copy()
    for c in cat:
        X[c] = X[c].astype(str)
    pipe = Pipeline([
        ("prep", ColumnTransformer(
            [("num", StandardScaler(), num),
             ("cat", OneHotEncoder(drop="first", handle_unknown="ignore"), cat)])),
        ("lr", LogisticRegression(max_iter=2000)),
    ])

    warns: list[Warning_] = []
    oof = np.zeros(n)
    aucs = []
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        for tr, te in StratifiedKFold(5, shuffle=True, random_state=SEED).split(X, y):
            pipe.fit(X.iloc[tr], y[tr])
            p = pipe.predict_proba(X.iloc[te])[:, 1]
            oof[te] = p
            aucs.append(roc_auc_score(y[te], p))
        pipe.fit(X, y)
    if any("converge" in str(w.message).lower() for w in caught):
        warns.append(warn("NOT_CONVERGED"))

    names = list(pipe.named_steps["prep"].get_feature_names_out())
    coefs = pipe.named_steps["lr"].coef_[0]
    odds = []
    for name, b in zip(names, coefs, strict=True):
        kind, col = name.split("__", 1)
        if kind == "num":
            odds.append({"term": col, "odds_ratio": math.exp(b), "unit": "per 1 SD",
                         "sd": float(df[col].std(ddof=0))})
        else:
            var, lv = col.rsplit("_", 1)
            ref = sorted(df[var].astype(str).unique())[0]
            odds.append({"term": f"{var}={lv}", "odds_ratio": math.exp(b),
                         "unit": f"{var} {lv} vs {ref}"})

    n_terms = len(names)
    epv = min(events, n - events) / n_terms
    if epv < EPV_MIN:
        warns.append(warn("LOW_EPV"))
    Xd, _ = _design(df, covariates)
    cw, vifs = _collinear_warning(Xd)
    warns += cw
    if outcome == "event_bioage":
        warns.append(warn("COMPETING_RISKS_BASELINE"))

    calib = (pd.DataFrame({"p": oof, "y": y})
             .assign(bin=lambda d: pd.qcut(d.p.rank(method="first"), 10, labels=False) + 1)
             .groupby("bin").agg(n=("y", "size"), mean_predicted=("p", "mean"),
                                 observed_rate=("y", "mean")).reset_index())
    metrics = {
        "auc_mean": float(np.mean(aucs)), "auc_sd": float(np.std(aucs, ddof=1)),
        "auc_folds": [float(a) for a in aucs],
        "brier": float(brier_score_loss(y, oof)), "prevalence": events / n,
        "odds_ratios": odds, "n_terms": n_terms, "events_per_term": epv,
        "vif": vifs, "calibration": calib.to_dict(orient="records"),
        "validation": "five-fold stratified cross-validation, out-of-fold predictions",
    }
    plot = {"type": "calibration",
            "points": calib[["mean_predicted", "observed_rate", "n"]].to_dict(orient="records")}
    return _finish(metrics, meta, warns, plot)


# --------------------------------------------------------------- survival


def _make_groups(df: pd.DataFrame, group: str, n_groups: int) -> pd.Series:
    if group in CATEGORICAL:
        labels = CATEGORY_LABELS.get(group, {})
        return df[group].map(lambda v: str(labels.get(v, v)))
    q = pd.qcut(df[group], n_groups, duplicates="drop")
    labels = {iv: f"Q{i + 1} ({iv.left:g} to {iv.right:g})"
              for i, iv in enumerate(q.cat.categories)}
    return q.map(labels).astype(str)


def _thin(t: np.ndarray, s: np.ndarray, lo: np.ndarray, hi: np.ndarray) -> dict:
    if len(t) > MAX_CURVE_POINTS:
        idx = np.unique(np.linspace(0, len(t) - 1, MAX_CURVE_POINTS).round().astype(int))
        t, s, lo, hi = t[idx], s[idx], lo[idx], hi[idx]
    return {"time": t.tolist(), "survival": s.tolist(), "ci_low": lo.tolist(),
            "ci_high": hi.tolist()}


def _km_block(T: pd.Series, E: pd.Series, at_months: list[int], label: str):
    from lifelines import KaplanMeierFitter

    kmf = KaplanMeierFitter().fit(T, E, label=label)
    sf = kmf.survival_function_[label]
    ci = kmf.confidence_interval_survival_function_
    lo_col, hi_col = ci.columns[0], ci.columns[1]
    tmax = float(T.max())
    at = {}
    beyond = []
    for m in at_months:
        if m > tmax:
            at[str(m)] = {"survival": None, "ci_low": None, "ci_high": None,
                          "at_risk": int((T >= m).sum())}
            beyond.append(m)
            continue
        row = sf.index[sf.index <= m].max()
        at[str(m)] = {"survival": float(sf.loc[row]), "ci_low": float(ci.loc[row, lo_col]),
                      "ci_high": float(ci.loc[row, hi_col]), "at_risk": int((T >= m).sum())}
    median = kmf.median_survival_time_
    curve = _thin(sf.index.to_numpy(float), sf.to_numpy(float),
                  ci[lo_col].to_numpy(float), ci[hi_col].to_numpy(float))
    return {"at_months": at,
            "median_months": float(median) if np.isfinite(median) else None,
            "median_reached": bool(np.isfinite(median))}, curve, beyond


def _cox(df: pd.DataFrame, covariates: list[str], group: str | None, outcome: str):
    from lifelines import CoxPHFitter
    from lifelines.exceptions import ConvergenceError
    from lifelines.statistics import proportional_hazard_test

    terms = list(covariates)
    if group and group not in terms:
        terms.append(group)
    X, units = _design(df, terms)
    if group and group not in covariates and group not in CATEGORICAL:
        # numeric grouping variable enters Cox continuously only if asked as a covariate
        X = X.drop(columns=[group])
        units.pop(group, None)
        gd = pd.get_dummies(_make_groups(df, group, df.attrs.get("n_groups", 3)),
                            prefix=group, prefix_sep="=", drop_first=True, dtype=float)
        for c in gd.columns:
            units[c] = f"{c} vs lowest group"
        X = pd.concat([X, gd], axis=1)
    data = pd.concat([X, df[[TIME_COLUMN, outcome]]], axis=1)
    warns: list[Warning_] = []
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        try:
            cph = CoxPHFitter().fit(data, TIME_COLUMN, outcome)
        except (ConvergenceError, np.linalg.LinAlgError):
            return None, [warn("NOT_CONVERGED")], X
        ph = proportional_hazard_test(cph, data, time_transform="rank")
    if any("converge" in str(w.message).lower() for w in caught):
        warns.append(warn("NOT_CONVERGED"))
    ci = np.exp(cph.confidence_intervals_)
    ph_p = dict(zip(ph.name, ph.p_value, strict=True))
    rows = [{"term": t, "hr": float(cph.hazard_ratios_[t]),
             "hr_ci_low": float(ci.loc[t].iloc[0]), "hr_ci_high": float(ci.loc[t].iloc[1]),
             "p_value": float(cph.summary.loc[t, "p"]), "unit": units.get(t, ""),
             "schoenfeld_p": float(ph_p[t])} for t in cph.params_.index]
    violated = [r["term"] for r in rows if r["schoenfeld_p"] < PH_ALPHA]
    if violated:
        warns.append(warn("PH_VIOLATION", terms=", ".join(violated)))
    out = {"terms": rows, "c_index_apparent": float(cph.concordance_index_),
           "c_index_note": "apparent (in-sample) concordance", "ties": "efron",
           "n_terms": len(rows), "ph_test": "Schoenfeld, rank time transform",
           "ph_violations": violated}
    return out, warns, X


def run_survival_analysis(df: pd.DataFrame, group: str | None = None,
                          covariates: list[str] | None = None,
                          outcome: str = "event_allcause", n_groups: int = 3,
                          at_months: list[int] | None = None,
                          cohort: str = "nhanes3_dev") -> AnalysisResult:
    from lifelines.statistics import logrank_test, multivariate_logrank_test

    covariates = list(dict.fromkeys(covariates or []))
    at_months = list(dict.fromkeys(at_months if at_months is not None else [60, 120, 180]))
    if not group and not covariates:
        return blocked("MISSING_ARGUMENT")
    cols = covariates + ([group] if group else [])
    if (b := _common_checks(df, cols, outcome)) is not None:
        return b
    if any(m < 0 for m in at_months):
        return blocked("INVALID_TIME", "at_months must not be negative.")

    df = _ordered(df)
    df.attrs["n_groups"] = n_groups
    T, E = df[TIME_COLUMN], df[outcome]
    warns: list[Warning_] = []
    meta = {"cohort": cohort, "n": len(df), "events": int(E.sum()), "outcome": outcome,
            "variables": cols, "group": group, "at_months": at_months}
    metrics: dict = {}
    plot: dict = {"type": "km", "curves": {}, "at_risk_table": {}}

    if group:
        g = _make_groups(df, group, n_groups)
        sizes = {k: {"n": int((g == k).sum()), "events": int(E[g == k].sum())}
                 for k in sorted(g.unique(), key=str)}
        meta["group_sizes"] = sizes
        if len(sizes) < 2:
            return blocked("GROUP_TOO_SMALL", f"{group} has only one group.", meta)
        tiny = [k for k, v in sizes.items() if v["n"] < MIN_GROUP]
        if tiny:
            return blocked("GROUP_TOO_SMALL", f"Groups under 20: {', '.join(tiny)}.", meta)
        none = [k for k, v in sizes.items() if v["events"] == 0]
        if none:
            return blocked("NO_EVENTS", f"No events in: {', '.join(none)}.", meta)
        small = [k for k, v in sizes.items() if v["n"] < SMALL_GROUP]
        if small:
            warns.append(warn("SMALL_GROUP", groups=", ".join(small)))
        km, beyond_all = {}, set()
        for k in sizes:
            m = g == k
            km[k], plot["curves"][k], beyond = _km_block(T[m], E[m], at_months, k)
            beyond_all |= set(beyond)
        metrics["km"] = km
        if len(sizes) == 2:
            a, b = list(sizes)
            lr = logrank_test(T[g == a], T[g == b], E[g == a], E[g == b])
        else:
            lr = multivariate_logrank_test(T, g, E)
        metrics["logrank"] = {"statistic": float(lr.test_statistic),
                              "df": int(lr.degrees_of_freedom), "p_value": float(lr.p_value),
                              "groups": list(sizes)}
    else:
        km_all, plot["curves"]["all"], beyond = _km_block(T, E, at_months, "all")
        metrics["km"] = {"all": km_all}
        beyond_all = set(beyond)
    if beyond_all:
        warns.append(warn("BEYOND_FOLLOWUP", months=", ".join(map(str, sorted(beyond_all)))))

    ticks = [t for t in range(0, int(T.max()) + 1, 60)]
    groups_for_table = (_make_groups(df, group, n_groups) if group
                        else pd.Series("all", index=df.index))
    for k in plot["curves"]:
        m = groups_for_table == k
        plot["at_risk_table"][k] = {str(t): int((T[m] >= t).sum()) for t in ticks}

    if covariates or group:
        cox, cw, X = _cox(df, covariates, group, outcome)
        warns += cw
        if cox is not None:
            metrics["cox"] = cox
            epv = meta["events"] / max(cox["n_terms"], 1)
            metrics["cox"]["events_per_term"] = epv
            if epv < EPV_MIN:
                warns.append(warn("LOW_EPV"))
            vw, vifs = _collinear_warning(X)
            metrics["cox"]["vif"] = vifs
            warns += vw
    if outcome == "event_bioage":
        warns.append(warn("COMPETING_RISKS"))
    return _finish(metrics, meta, warns, plot)


# ------------------------------------------------------------ entry point

_CACHE: dict[str, AnalysisResult] = {}
_CACHE_MAX = 256


def run_analysis(args, cohort: str = "nhanes3_dev") -> AnalysisResult:
    """Run one validated BaselineArgs or SurvivalArgs. Shared by /analyze and the agent.

    Results are cached by a hash of the request and cohort.
    """
    import hashlib

    from backend.config import load_cohort

    key = hashlib.sha256(f"{cohort}|{args.model_dump_json()}".encode()).hexdigest()
    if key in _CACHE:
        return _CACHE[key]
    df = load_cohort(cohort)
    if args.tool == "run_mortality_baseline":
        result = run_mortality_baseline(df, args.covariates, args.horizon_months, args.outcome,
                                        cohort=cohort)
    else:
        result = run_survival_analysis(df, args.group, args.covariates, args.outcome,
                                       args.n_groups, args.at_months, cohort=cohort)
    if len(_CACHE) >= _CACHE_MAX:
        _CACHE.pop(next(iter(_CACHE)))
    _CACHE[key] = result
    return result
