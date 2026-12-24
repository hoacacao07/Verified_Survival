"""Four-way feature selection (SPEC 6.4). Run offline with `make select`.

Writes `artifacts/feature_selection.json` and `artifacts/feature_selection.png`. The list ranks
association with all-cause death in nhanes3_dev. It does not show cause.
"""

from __future__ import annotations

import json
import sys
import time
import warnings
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from backend.config import ARTIFACTS, TIME_COLUMN  # noqa: E402

SEED = 20261223
CANDIDATES = ["bmi", "waist", "albumin", "alp", "bun", "creat", "glucose", "ttbl", "uap", "lymph",
              "mcv", "monopa", "rbc", "rdw", "wbc", "crp", "dbp", "sbp", "hba1c", "hdl", "totchol"]
ALWAYS_KEPT = ["age", "male"]
OUTCOME = "event_allcause"
RF_HORIZON = 120
CORR_MAX = 0.8
Q_MAX = 0.05
MIN_VOTES = 3
PROTOTYPE_CONSENSUS = ["waist", "albumin", "alp", "creat", "glucose", "uap", "lymph", "mcv", "rdw",
                       "wbc", "crp", "dbp", "sbp", "hba1c", "totchol"]


def bh_qvalues(p: np.ndarray) -> np.ndarray:
    """Benjamini-Hochberg adjusted p-values."""
    p = np.asarray(p, float)
    n = len(p)
    order = np.argsort(p)
    ranked = p[order] * n / np.arange(1, n + 1)
    q = np.minimum.accumulate(ranked[::-1])[::-1]
    out = np.empty(n)
    out[order] = np.minimum(q, 1.0)
    return out


def univariate_cox(df: pd.DataFrame, candidates: list[str]) -> pd.DataFrame:
    from lifelines import CoxPHFitter

    rows = []
    for c in candidates:
        d = df[[TIME_COLUMN, OUTCOME, "age", c]]
        cph = CoxPHFitter().fit(d, TIME_COLUMN, OUTCOME)
        rows.append({"feature": c, "hr_per_sd": float(np.exp(cph.params_[c] * df[c].std())),
                     "p_value": float(cph.summary.loc[c, "p"])})
    out = pd.DataFrame(rows)
    out["q_value"] = bh_qvalues(out.p_value.to_numpy())
    out["vote"] = out.q_value <= Q_MAX
    return out.set_index("feature")


def l1_cox(df: pd.DataFrame, candidates: list[str]) -> dict:
    """Coxnet lasso, five-fold CV C-index, largest alpha within one SE of the best."""
    from sklearn.model_selection import KFold
    from sksurv.linear_model import CoxnetSurvivalAnalysis
    from sksurv.metrics import concordance_index_censored
    from sksurv.util import Surv

    cols = ALWAYS_KEPT + candidates
    X = df[cols].to_numpy(float)
    X = (X - X.mean(0)) / X.std(0)
    y = Surv.from_arrays(df[OUTCOME].astype(bool).to_numpy(), df[TIME_COLUMN].to_numpy(float))
    penalty = np.array([0.0] * len(ALWAYS_KEPT) + [1.0] * len(candidates))
    base = CoxnetSurvivalAnalysis(l1_ratio=1.0, alpha_min_ratio=0.001, n_alphas=60,
                                  penalty_factor=penalty).fit(X, y)
    alphas = base.alphas_
    scores = np.full((5, len(alphas)), np.nan)
    for k, (tr, te) in enumerate(KFold(5, shuffle=True, random_state=SEED).split(X)):
        m = CoxnetSurvivalAnalysis(l1_ratio=1.0, alphas=alphas, penalty_factor=penalty)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            m.fit(X[tr], y[tr])
        for j, a in enumerate(alphas):
            risk = m.predict(X[te], alpha=a)
            scores[k, j] = concordance_index_censored(y[te]["event"], y[te]["time"], risk)[0]
    mean, se = scores.mean(0), scores.std(0, ddof=1) / np.sqrt(scores.shape[0])
    best = int(np.nanargmax(mean))
    threshold = mean[best] - se[best]
    within = np.where(mean >= threshold)[0]
    chosen = int(within[np.argmax(alphas[within])])
    coefs = base.coef_[:, chosen]
    return {"alpha_best": float(alphas[best]), "alpha_1se": float(alphas[chosen]),
            "cv_c_index_best": float(mean[best]), "cv_c_index_1se": float(mean[chosen]),
            "coef": {c: float(coefs[i]) for i, c in enumerate(cols)},
            "vote": {c: bool(abs(coefs[i]) > 0) for i, c in enumerate(cols) if c in candidates}}


def random_forest(df: pd.DataFrame, candidates: list[str]) -> dict:
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.inspection import permutation_importance
    from sklearn.model_selection import train_test_split

    cols = ALWAYS_KEPT + candidates
    y = ((df[OUTCOME] == 1) & (df[TIME_COLUMN] <= RF_HORIZON)).astype(int).to_numpy()
    Xtr, Xva, ytr, yva = train_test_split(df[cols], y, test_size=0.25, stratify=y,
                                          random_state=SEED)
    rf = RandomForestClassifier(n_estimators=300, min_samples_leaf=20, max_features="sqrt",
                                n_jobs=2, random_state=SEED).fit(Xtr, ytr)
    pi = permutation_importance(rf, Xva, yva, scoring="roc_auc", n_repeats=10,
                                random_state=SEED, n_jobs=None)
    imp = {c: {"mean": float(pi.importances_mean[i]), "sd": float(pi.importances_std[i])}
           for i, c in enumerate(cols)}
    from sklearn.metrics import roc_auc_score
    return {"validation_auc": float(roc_auc_score(yva, rf.predict_proba(Xva)[:, 1])),
            "importance": imp,
            "vote": {c: imp[c]["mean"] - imp[c]["sd"] > 0 for c in candidates}}


def correlation_filter(df: pd.DataFrame, order: list[str]) -> dict:
    rho = df[order].corr(method="spearman").abs()
    kept, dropped = [], {}
    for c in order:
        clash = [k for k in kept if rho.loc[c, k] > CORR_MAX]
        if clash:
            dropped[c] = {"because_of": clash[0], "abs_spearman": float(rho.loc[c, clash[0]])}
        else:
            kept.append(c)
    return {"kept": kept, "dropped": dropped, "vote": {c: c in kept for c in order}}


def run_selection(df: pd.DataFrame, candidates: list[str] = CANDIDATES) -> dict:
    t0 = time.time()
    uni = univariate_cox(df, candidates)
    l1 = l1_cox(df, candidates)
    rf = random_forest(df, candidates)
    corr = correlation_filter(df, uni.sort_values("p_value").index.tolist())
    votes = {c: {"univariate_cox": bool(uni.loc[c, "vote"]), "l1_cox": l1["vote"][c],
                 "random_forest": bool(rf["vote"][c]), "correlation_filter": corr["vote"][c]}
             for c in candidates}
    for v in votes.values():
        v["total"] = sum(v.values())
    consensus = [c for c in candidates if votes[c]["total"] >= MIN_VOTES]
    return {
        "generated_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "cohort": "nhanes3_dev", "outcome": OUTCOME, "n": len(df),
        "events": int(df[OUTCOME].sum()),
        "always_kept": ALWAYS_KEPT, "candidates": candidates, "min_votes": MIN_VOTES,
        "consensus": consensus,
        "votes": votes,
        "univariate_cox": uni.reset_index().to_dict(orient="records"),
        "l1_cox": l1, "random_forest": rf, "correlation_filter": corr,
        "prototype_consensus": PROTOTYPE_CONSENSUS,
        "difference_from_prototype": sorted(set(consensus) ^ set(PROTOTYPE_CONSENSUS)),
        "runtime_seconds": round(time.time() - t0, 1),
        "note": "This list ranks association with all-cause death. It does not show cause. "
                "Smoking is not measured and is a likely confounder.",
    }


def plot_overlay(result: dict, path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    methods = ["univariate_cox", "l1_cox", "random_forest", "correlation_filter"]
    labels = ["Univariate Cox\n(BH q <= 0.05)", "L1 Cox\n(1-SE rule)",
              "Random forest\n(permutation)", "Correlation\nfilter (0.8)"]
    feats = sorted(result["candidates"], key=lambda c: (-result["votes"][c]["total"], c))
    hr = {r["feature"]: r["hr_per_sd"] for r in result["univariate_cox"]}
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(10, 7), gridspec_kw={"width_ratios": [3, 2]},
                                  sharey=True)
    for i, f in enumerate(feats):
        for j, m in enumerate(methods):
            on = result["votes"][f][m]
            ax.scatter(j, i, s=160, marker="o", color="#2563eb" if on else "white",
                       edgecolor="#2563eb", linewidth=1.2)
        ax.text(len(methods) - 0.4, i, str(result["votes"][f]["total"]), va="center",
                fontsize=9, fontweight="bold" if f in result["consensus"] else "normal")
    ax.set_xticks(range(len(methods)), labels, fontsize=8)
    ax.set_yticks(range(len(feats)), feats)
    ax.invert_yaxis()
    ax.set_xlim(-0.5, len(methods))
    ax.set_title("Votes per method (number = total, consensus >= 3 in bold)", fontsize=9)
    colors = ["#2563eb" if f in result["consensus"] else "#9ca3af" for f in feats]
    ax2.barh(range(len(feats)), [hr[f] - 1 for f in feats], left=1, color=colors)
    ax2.axvline(1, color="black", linewidth=0.8)
    ax2.set_xlim(min(0.6, min(hr.values()) - 0.05), max(1.6, max(hr.values()) + 0.05))
    ax2.set_title("Age-adjusted hazard ratio per SD", fontsize=9)
    fig.suptitle("Feature selection, NHANES III dev, all-cause death (association, not cause)",
                 fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def main() -> int:
    df = pd.read_parquet(ARTIFACTS / "nhanes3_dev.parquet")
    if "row_order" in df:
        df = df.sort_values("row_order", kind="mergesort").reset_index(drop=True)
    result = run_selection(df)
    (ARTIFACTS / "feature_selection.json").write_text(json.dumps(result, indent=1),
                                                      encoding="utf-8")
    plot_overlay(result, ARTIFACTS / "feature_selection.png")
    print(f"consensus ({len(result['consensus'])}): {' '.join(result['consensus'])}")
    print(f"difference from prototype: {result['difference_from_prototype']}")
    print(f"runtime: {result['runtime_seconds']} s")
    for c in result["candidates"]:
        v = result["votes"][c]
        print(f"  {c:8} uni={int(v['univariate_cox'])} l1={int(v['l1_cox'])} "
              f"rf={int(v['random_forest'])} corr={int(v['correlation_filter'])} -> {v['total']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
