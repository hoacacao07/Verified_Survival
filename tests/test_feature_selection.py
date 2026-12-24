import numpy as np
import pandas as pd
import pytest

from backend import feature_selection as fs


def test_bh_qvalues_known_example():
    p = np.array([0.01, 0.04, 0.03, 0.005])
    q = fs.bh_qvalues(p)
    assert q == pytest.approx([0.02, 0.04, 0.04, 0.02])
    assert (q >= p).all()


def test_correlation_filter_walks_in_order():
    rng = np.random.default_rng(0)
    a = rng.normal(size=500)
    df = pd.DataFrame({"a": a, "b": a + rng.normal(0, 0.01, 500), "c": rng.normal(size=500)})
    out = fs.correlation_filter(df, ["b", "a", "c"])
    assert out["kept"] == ["b", "c"]
    assert out["dropped"]["a"]["because_of"] == "b"
    assert out["vote"] == {"b": True, "a": False, "c": True}


def test_run_selection_on_synthetic():
    pytest.importorskip("sksurv")
    from tests.test_modeling import cohort
    df = cohort(800, seed=2)
    rng = np.random.default_rng(5)
    # make rdw genuinely predictive
    df["rdw"] = rng.normal(13, 1, len(df))
    df["followup_months"] = np.minimum(
        rng.exponential(200 / np.exp(0.05 * (df.age - 50) + 0.8 * (df.rdw - 13))), 240).clip(0.5)
    df["event_allcause"] = (df.followup_months < 240).astype(int)
    cands = ["rdw", "crp", "wbc", "sbp"]
    out = fs.run_selection(df, cands)
    assert set(out["votes"]) == set(cands)
    assert all(0 <= v["total"] <= 4 for v in out["votes"].values())
    assert "rdw" in out["consensus"]
    assert "does not show cause" in out["note"]


@pytest.mark.realdata
def test_stored_feature_selection():
    import json

    from tests.conftest import REAL_ARTIFACTS
    path = REAL_ARTIFACTS / "feature_selection.json"
    if not path.exists():
        pytest.skip("run make select first")
    out = json.loads(path.read_text())
    assert out["consensus"]
    assert (REAL_ARTIFACTS / "feature_selection.png").exists()
