"""One-time holdout and external evaluation (SPEC 6.5).

This is the only file allowed to open nhanes3_holdout and nhanes4 (SPEC rule 4).

It refuses to run if `artifacts/holdout.lock` exists, or if DECISIONS.md has no line of the form

    HOLDOUT_FORMULA: age + male + rdw + ...

The lock is written before any holdout row is read, so a crash cannot allow a second look.
Whatever comes out is appended to results.md. The model does not change afterward.
"""

from __future__ import annotations

import json
import re
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

SEED = 20261223
N_BOOT = 500
HORIZON_HOLDOUT = 120
HORIZON_EXTERNAL = 60
AGE_CAP = 80
CRP_FLOOR = 0.21
TIME, EVENT = "followup_months", "event_allcause"
FORMULA_RE = re.compile(r"^HOLDOUT_FORMULA:\s*(.+)$", re.MULTILINE)


class Refused(RuntimeError):
    pass


def read_formula(decisions: Path) -> list[str]:
    from backend.config import ALLOWED_COLUMNS

    m = FORMULA_RE.search(decisions.read_text(encoding="utf-8")) if decisions.exists() else None
    if not m:
        raise Refused("DECISIONS.md has no 'HOLDOUT_FORMULA: ...' line. Write the model first.")
    terms = [t.strip() for t in m.group(1).split("+") if t.strip()]
    bad = [t for t in terms if t not in ALLOWED_COLUMNS]
    if not terms or bad:
        raise Refused(f"HOLDOUT_FORMULA has unknown terms: {bad}")
    return terms


def git_commit(root: Path) -> str:
    try:
        out = subprocess.run(["git", "rev-parse", "HEAD"], cwd=root, capture_output=True,
                             text=True, timeout=10)
        return out.stdout.strip() or "no-commit"
    except (OSError, subprocess.SubprocessError):
        return "unknown"


def write_lock(lock: Path, terms: list[str], root: Path) -> dict:
    if lock.exists():
        raise Refused(f"{lock} exists. The holdout has already been evaluated.")
    info = {"timestamp": datetime.now(UTC).isoformat(timespec="seconds"),
            "git_commit": git_commit(root), "formula": " + ".join(terms)}
    with open(lock, "x", encoding="utf-8") as fh:  # "x" fails if it appeared meanwhile
        json.dump(info, fh, indent=1)
    return info


def _design(df: pd.DataFrame, terms: list[str]) -> pd.DataFrame:
    from backend.modeling import _design as design
    return design(df, terms)[0]


def _align(X: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    return X.reindex(columns=cols, fill_value=0.0)


def fit_cox(dev: pd.DataFrame, terms: list[str]):
    from lifelines import CoxPHFitter
    X = _design(dev, terms)
    cph = CoxPHFitter().fit(pd.concat([X, dev[[TIME, EVENT]]], axis=1), TIME, EVENT)
    return cph, list(X.columns)


def fit_logistic(dev: pd.DataFrame, terms: list[str], horizon: int):
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    X = _design(dev, terms)
    y = ((dev[EVENT] == 1) & (dev[TIME] <= horizon)).astype(int)
    return make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)).fit(X, y), list(
        X.columns)


def _bootstrap(df: pd.DataFrame, stat, n_boot: int, seed: int) -> list[float | None]:
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(n_boot):
        s = df.iloc[rng.integers(0, len(df), len(df))].reset_index(drop=True)
        try:
            vals.append(stat(s))
        except ValueError:
            continue
    if not vals:
        return [None, None]
    return [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))]


def evaluate_holdout(dev: pd.DataFrame, holdout: pd.DataFrame, terms: list[str],
                     n_boot: int = N_BOOT) -> dict:
    from sklearn.metrics import brier_score_loss, roc_auc_score

    cph, cols = fit_cox(dev, terms)
    lr, lcols = fit_logistic(dev, terms, HORIZON_HOLDOUT)

    def cidx(d):
        from lifelines.utils import concordance_index
        risk = cph.predict_partial_hazard(_align(_design(d, terms), cols))
        return float(concordance_index(d[TIME], -np.asarray(risk), d[EVENT]))

    def label(d):
        return ((d[EVENT] == 1) & (d[TIME] <= HORIZON_HOLDOUT)).astype(int)

    def prob(d):
        return lr.predict_proba(_align(_design(d, terms), lcols))[:, 1]

    def auc(d):
        return float(roc_auc_score(label(d), prob(d)))

    def brier(d):
        return float(brier_score_loss(label(d), prob(d)))

    return {
        "n": len(holdout), "events": int(holdout[EVENT].sum()),
        "c_index": cidx(holdout), "c_index_ci": _bootstrap(holdout, cidx, n_boot, SEED),
        "auc_120": auc(holdout), "auc_120_ci": _bootstrap(holdout, auc, n_boot, SEED + 1),
        "brier_120": brier(holdout), "brier_120_ci": _bootstrap(holdout, brier, n_boot, SEED + 2),
        "n_boot": n_boot,
    }


def harmonize(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["age"] = df["age"].clip(upper=AGE_CAP)
    df["crp"] = df["crp"].clip(lower=CRP_FLOOR)
    return df


def evaluate_external(dev: pd.DataFrame, ext: pd.DataFrame, terms: list[str]) -> dict:
    from lifelines import KaplanMeierFitter

    dev, ext = harmonize(dev), harmonize(ext)
    cph, cols = fit_cox(dev, terms)
    Xe = _align(_design(ext, terms), cols)
    surv = cph.predict_survival_function(Xe, times=[HORIZON_EXTERNAL]).iloc[0].to_numpy()
    ext = ext.assign(pred_risk_60=1 - surv)

    def observed_risk(d):
        km = KaplanMeierFitter().fit(d[TIME], d[EVENT])
        return float(1 - km.survival_function_at_times(HORIZON_EXTERNAL).iloc[0])

    def cidx(d):
        from lifelines.utils import concordance_index
        return float(concordance_index(d[TIME], -d["pred_risk_60"], d[EVENT]))

    by_year = []
    for year, d in ext.groupby("year"):
        by_year.append({"year": int(year), "n": len(d), "events": int(d[EVENT].sum()),
                        "c_index": cidx(d), "mean_predicted_risk_60": float(d.pred_risk_60.mean()),
                        "observed_risk_60_km": observed_risk(d)})
    deciles = []
    ext["decile"] = pd.qcut(ext.pred_risk_60.rank(method="first"), 10, labels=False) + 1
    for k, d in ext.groupby("decile"):
        deciles.append({"decile": int(k), "n": len(d), "mean_predicted_risk_60":
                        float(d.pred_risk_60.mean()), "observed_risk_60_km": observed_risk(d)})
    return {"n": len(ext), "events": int(ext[EVENT].sum()), "c_index": cidx(ext),
            "calibration_deciles": deciles, "by_survey_year": by_year,
            "censored_before_60": int(((ext[EVENT] == 0) & (ext[TIME] < HORIZON_EXTERNAL)).sum()),
            "harmonization": f"age capped at {AGE_CAP}, crp floored at {CRP_FLOOR}"}


def results_markdown(lock: dict, hold: dict, ext: dict) -> str:
    def ci(v):
        return "n/a" if v[0] is None else f"{v[0]:.3f} to {v[1]:.3f}"
    lines = [
        f"\n## Holdout and external evaluation ({lock['timestamp']})\n",
        f"Formula: `{lock['formula']}`. Commit `{lock['git_commit']}`. Run once; the model does "
        "not change afterward.\n",
        "### NHANES III holdout\n",
        "| Metric | Value | 95% bootstrap CI |", "|---|---|---|",
        f"| C-index | {hold['c_index']:.3f} | {ci(hold['c_index_ci'])} |",
        f"| AUC, death by 120 months | {hold['auc_120']:.3f} | {ci(hold['auc_120_ci'])} |",
        f"| Brier, 120 months | {hold['brier_120']:.3f} | {ci(hold['brier_120_ci'])} |",
        f"\nn = {hold['n']}, events = {hold['events']}, {hold['n_boot']} bootstrap resamples.\n",
        "### NHANES IV external validation, all-cause death at 60 months\n",
        f"Overall C-index {ext['c_index']:.3f} (n = {ext['n']}, events = {ext['events']}). "
        f"{ext['harmonization']}. Censored before month 60: {ext['censored_before_60']}.\n",
        "| Survey year | n | Events | C-index | Mean predicted risk | Observed risk (KM) |",
        "|---|---|---|---|---|---|",
    ]
    for y in ext["by_survey_year"]:
        lines.append(f"| {y['year']} | {y['n']} | {y['events']} | {y['c_index']:.3f} | "
                     f"{y['mean_predicted_risk_60']:.3f} | {y['observed_risk_60_km']:.3f} |")
    lines.append("")
    return "\n".join(lines)


def run(artifacts: Path, decisions: Path, results: Path, root: Path = ROOT,
        n_boot: int = N_BOOT) -> dict:
    terms = read_formula(decisions)
    lock = write_lock(artifacts / "holdout.lock", terms, root)
    dev = pd.read_parquet(artifacts / "nhanes3_dev.parquet")
    holdout = pd.read_parquet(artifacts / "nhanes3_holdout.parquet")
    ext = pd.read_parquet(artifacts / "nhanes4.parquet")
    hold_res = evaluate_holdout(dev, holdout, terms, n_boot)
    ext_res = evaluate_external(dev, ext, terms)
    out = {"lock": lock, "holdout": hold_res, "external": ext_res}
    (artifacts / "holdout_results.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    with open(results, "a", encoding="utf-8") as fh:
        fh.write(results_markdown(lock, hold_res, ext_res))
    return out


def main() -> int:
    try:
        out = run(ROOT / "artifacts", ROOT / "DECISIONS.md", ROOT / "results.md")
    except Refused as exc:
        print(f"refused: {exc}", file=sys.stderr)
        return 2
    print(results_markdown(out["lock"], out["holdout"], out["external"]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
