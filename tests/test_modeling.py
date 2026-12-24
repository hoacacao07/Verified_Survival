import math

import numpy as np
import pandas as pd
import pytest

from backend.modeling import run_mortality_baseline, run_survival_analysis, sanitize
from backend.schemas import AnalysisResult
from ingestion.load_raw import derive_columns
from tests.conftest import make_synthetic


def cohort(n=600, seed=0):
    """Synthetic NHANES III-like cohort where older people die sooner."""
    rng = np.random.default_rng(seed)
    df = derive_columns(make_synthetic(n, seed))
    hazard = np.exp(0.04 * (df.age - 50) + 0.3 * df.male)
    t = rng.exponential(200 / hazard)
    df["followup_months"] = np.minimum(t, 240).clip(0.5)
    df["event_allcause"] = (t < 240).astype(int)
    df["event_bioage"] = ((t < 240) & (rng.random(n) < 0.6)).astype(int)
    df["row_order"] = np.arange(n)
    return df


def numpy_km(times, events):
    times, events = np.asarray(times, float), np.asarray(events, int)
    out, s = {}, 1.0
    for t in np.unique(times):
        at_risk = (times >= t).sum()
        d = ((times == t) & (events == 1)).sum()
        s *= 1 - d / at_risk
        out[float(t)] = s
    return out


def assert_envelope(r: AnalysisResult):
    def walk(x):
        if isinstance(x, dict):
            for v in x.values():
                walk(v)
        elif isinstance(x, list):
            for v in x:
                walk(v)
        elif isinstance(x, float):
            assert math.isfinite(x)
        else:
            assert x is None or isinstance(x, (int, str, bool))
    walk(r.metrics)
    walk(r.sample_meta)
    assert r.warnings[0].code == "UNWEIGHTED"


def km_frame(times, events):
    return pd.DataFrame({"followup_months": times, "event_allcause": events,
                         "male": [1] * len(times), "age": [50] * len(times)})


def test_km_hand_example():
    from backend.modeling import _km_block
    t, e = pd.Series([2, 3, 4, 5, 6], dtype=float), pd.Series([1, 0, 1, 0, 1])
    km, _, _ = _km_block(t, e, [2, 4, 6], "x")
    assert km["at_months"]["2"]["survival"] == pytest.approx(0.8)
    assert km["at_months"]["4"]["survival"] == pytest.approx(0.533333, abs=1e-6)
    assert km["at_months"]["6"]["survival"] == pytest.approx(0.0)


def test_lifelines_matches_numpy_km():
    from backend.modeling import _km_block
    df = cohort(300, seed=3)
    mine = numpy_km(df.followup_months, df.event_allcause)
    probe = [12, 60, 100, 150, 200]
    km, _, _ = _km_block(df.followup_months, df.event_allcause, probe, "x")
    for m in probe:
        expected = [v for t, v in mine.items() if t <= m][-1]
        assert km["at_months"][str(m)]["survival"] == pytest.approx(expected, abs=1e-9)


def test_survival_runs_and_envelope_is_clean():
    r = run_survival_analysis(cohort(), group="male", covariates=["age", "male", "crp"])
    assert not r.blocked
    assert_envelope(r)
    assert set(r.metrics) == {"km", "logrank", "cox"}
    assert r.metrics["cox"]["c_index_apparent"] > 0.5
    term = {t["term"]: t for t in r.metrics["cox"]["terms"]}
    assert term["age"]["hr"] > 1 and term["age"]["unit"] == "per 1 years"
    assert set(r.sample_meta["group_sizes"]) == {"female", "male"}
    curves = r.plot_payload["curves"]
    assert all(len(c["time"]) <= 300 for c in curves.values())


def test_numeric_group_is_cut_into_quantiles():
    r = run_survival_analysis(cohort(), group="crp", n_groups=4)
    assert not r.blocked
    assert len(r.sample_meta["group_sizes"]) == 4
    assert r.metrics["logrank"]["df"] == 3


def test_baseline_runs():
    r = run_mortality_baseline(cohort(), ["age", "male", "edu"], horizon_months=120)
    assert not r.blocked
    assert_envelope(r)
    assert 0.5 < r.metrics["auc_mean"] <= 1
    assert len(r.metrics["calibration"]) == 10
    assert any(o["term"].startswith("edu=") for o in r.metrics["odds_ratios"])


@pytest.mark.parametrize("n", [0, 3, 10])
def test_tiny_samples_are_blocked(n):
    df = cohort().head(n)
    r = run_survival_analysis(df, group="male")
    assert r.blocked and r.block_reason.startswith("GROUP_TOO_SMALL")


def test_empty_group_is_blocked():
    df = cohort()
    df["male"] = 1  # only one level left
    r = run_survival_analysis(df, group="male")
    assert r.blocked and r.block_reason.startswith("GROUP_TOO_SMALL")


def test_small_group_under_20_blocked_and_20_to_49_warned():
    df = cohort()
    women = df.index[df.male == 0]
    r = run_survival_analysis(df.drop(women[15:]), group="male")
    assert r.block_reason.startswith("GROUP_TOO_SMALL")
    r = run_survival_analysis(df.drop(women[30:]), group="male")
    assert not r.blocked
    assert any(w.code == "SMALL_GROUP" and w.must_mention for w in r.warnings)


def test_zero_events_blocked():
    df = cohort().assign(event_allcause=0)
    assert run_survival_analysis(df, group="male").block_reason.startswith("NO_EVENTS")
    assert run_mortality_baseline(df, ["age"]).block_reason.startswith("NO_EVENTS")


def test_zero_events_in_one_group_blocked():
    df = cohort()
    df.loc[df.male == 1, "event_allcause"] = 0
    assert run_survival_analysis(df, group="male").block_reason.startswith("NO_EVENTS")


def test_unknown_and_missing_columns_blocked():
    df = cohort()
    r = run_survival_analysis(df, covariates=["smoking"])
    assert r.block_reason.startswith("UNKNOWN_COLUMN") and "rdw" in r.block_reason
    r = run_survival_analysis(df.drop(columns=["crp"]), covariates=["crp"])
    assert r.block_reason.startswith("UNKNOWN_COLUMN")
    assert run_mortality_baseline(df, ["lnhba1c"]).block_reason.startswith("UNKNOWN_COLUMN")


def test_negative_time_blocked():
    df = cohort()
    df.loc[0, "followup_months"] = -1
    assert run_survival_analysis(df, group="male").block_reason.startswith("INVALID_TIME")


def test_forbidden_combination_blocked():
    r = run_survival_analysis(cohort(), covariates=["sbp", "dbp", "pulse"])
    assert r.block_reason.startswith("FORBIDDEN_COMBINATION")


def test_bioage_blocked_from_2007():
    df = cohort()
    df.loc[:10, "year"] = 2007
    r = run_survival_analysis(df, group="male", outcome="event_bioage")
    assert r.block_reason.startswith("OUTCOME_NOT_COMPARABLE")
    assert not run_survival_analysis(df, group="male").blocked  # all-cause is fine


def test_bioage_emits_competing_risks():
    r = run_survival_analysis(cohort(), group="male", outcome="event_bioage")
    assert any(w.code == "COMPETING_RISKS" and w.must_mention for w in r.warnings)


def test_missing_arguments_blocked():
    assert run_survival_analysis(cohort()).block_reason.startswith("MISSING_ARGUMENT")


def test_baseline_rejects_non_nhanes3():
    df = cohort().assign(wave=3)
    assert run_mortality_baseline(df, ["age"]).block_reason.startswith("UNSUPPORTED_COHORT")


def test_low_epv_and_collinear_warnings():
    df = cohort(300)
    df["waist"] = df["bmi"] * 2.5 + np.random.default_rng(0).normal(0, 0.01, len(df))
    r = run_survival_analysis(df, covariates=["age", "bmi", "waist"])
    codes = {w.code for w in r.warnings}
    assert "COLLINEAR" in codes
    few = cohort(300)
    few["event_allcause"] = 0
    few.loc[few.index[:25], "event_allcause"] = 1
    r = run_survival_analysis(few, covariates=["age", "male", "crp", "rdw", "wbc"])
    assert "LOW_EPV" in {w.code for w in r.warnings}


def test_sanitize_replaces_non_finite():
    bad = []
    out = sanitize({"a": float("nan"), "b": [np.float64(1.5), np.inf], "c": np.int64(3)}, "m", bad)
    assert out == {"a": None, "b": [1.5, None], "c": 3}
    assert bad == ["m.a", "m.b[1]"]


def test_row_order_makes_results_deterministic():
    df = cohort()
    a = run_survival_analysis(df, covariates=["age", "male"])
    b = run_survival_analysis(df.sample(frac=1, random_state=1), covariates=["age", "male"])
    assert a.metrics["cox"] == b.metrics["cox"]


# ---------------------------------------------------------------- SPEC 6.3


@pytest.fixture(scope="module")
def dev():
    from tests.conftest import REAL_ARTIFACTS
    path = REAL_ARTIFACTS / "nhanes3_dev.parquet"
    if not path.exists():
        pytest.skip("nhanes3_dev.parquet absent")
    return pd.read_parquet(path)


REF = {
    "event_allcause": {"km_male": [0.9188, 0.8256, 0.6538], "km_female": [0.9525, 0.8759, 0.7380],
                       "logrank": 96.8545, "hr_age": 1.0849, "hr_male": (1.5418, 1.4387, 1.6523),
                       "c": 0.8326, "ph": (0.0006, 0.4898)},
    "event_bioage": {"km_male": [0.9435, 0.8768, 0.7594], "km_female": [0.9668, 0.9126, 0.8238],
                     "logrank": 66.8332, "hr_age": 1.0913, "hr_male": (1.5730, 1.4432, 1.7144),
                     "c": 0.8547, "ph": (0.3842, 0.5606)},
}


@pytest.mark.realdata
@pytest.mark.parametrize("outcome", list(REF))
def test_reference_values(dev, outcome):
    ref, tol = REF[outcome], 0.001
    r = run_survival_analysis(dev, group="male", covariates=["age", "male"], outcome=outcome,
                              at_months=[60, 120, 239])
    km = r.metrics["km"]
    for label, key in [("male", "km_male"), ("female", "km_female")]:
        got = [km[label]["at_months"][m]["survival"] for m in ["60", "120", "239"]]
        assert got == pytest.approx(ref[key], abs=tol)
    assert r.metrics["logrank"]["statistic"] == pytest.approx(ref["logrank"], abs=tol)
    terms = {t["term"]: t for t in r.metrics["cox"]["terms"]}
    assert terms["age"]["hr"] == pytest.approx(ref["hr_age"], abs=tol)
    m = terms["male"]
    assert (m["hr"], m["hr_ci_low"], m["hr_ci_high"]) == pytest.approx(ref["hr_male"], abs=tol)
    assert r.metrics["cox"]["c_index_apparent"] == pytest.approx(ref["c"], abs=tol)
    ph = (terms["age"]["schoenfeld_p"], terms["male"]["schoenfeld_p"])
    assert ph == pytest.approx(ref["ph"], abs=tol)
    ph_warn = [w for w in r.warnings if w.code == "PH_VIOLATION"]
    if outcome == "event_allcause":
        assert len(ph_warn) == 1
        assert "age" in ph_warn[0].message and "male" not in ph_warn[0].message
        assert "ten thousand" in ph_warn[0].message


@pytest.mark.realdata
@pytest.mark.parametrize("horizon,auc,deaths", [(120, 0.8586, 1588), (239, 0.8810, None)])
def test_reference_logistic_auc(dev, horizon, auc, deaths):
    r = run_mortality_baseline(dev, ["age", "male"], horizon_months=horizon)
    assert r.metrics["auc_mean"] == pytest.approx(auc, abs=0.002)
    if deaths:
        assert r.sample_meta["events"] == deaths
