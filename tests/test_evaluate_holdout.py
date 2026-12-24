"""Holdout script tests. Synthetic data in a temporary folder only; never the real holdout."""

import json

import numpy as np
import pytest

from evaluation import evaluate_holdout as eh
from tests.test_modeling import cohort


@pytest.fixture
def workspace(tmp_path):
    art = tmp_path / "artifacts"
    art.mkdir()
    cohort(500, 1).to_parquet(art / "nhanes3_dev.parquet")
    cohort(200, 2).to_parquet(art / "nhanes3_holdout.parquet")
    ext = cohort(400, 3)
    ext["year"] = np.where(np.arange(400) < 200, 1999, 2001)
    ext.to_parquet(art / "nhanes4.parquet")
    decisions = tmp_path / "DECISIONS.md"
    results = tmp_path / "results.md"
    results.write_text("# Results\n")
    return art, decisions, results, tmp_path


def test_refuses_without_formula(workspace):
    art, decisions, results, root = workspace
    decisions.write_text("# Decisions\nnothing yet\n")
    with pytest.raises(eh.Refused, match="HOLDOUT_FORMULA"):
        eh.run(art, decisions, results, root, n_boot=5)
    assert not (art / "holdout.lock").exists()


def test_refuses_unknown_term(workspace):
    art, decisions, results, root = workspace
    decisions.write_text("HOLDOUT_FORMULA: age + smoking\n")
    with pytest.raises(eh.Refused, match="smoking"):
        eh.run(art, decisions, results, root, n_boot=5)


def test_runs_once_then_refuses(workspace):
    art, decisions, results, root = workspace
    decisions.write_text("HOLDOUT_FORMULA: age + male + crp\n")
    out = eh.run(art, decisions, results, root, n_boot=20)
    lock = json.loads((art / "holdout.lock").read_text())
    assert lock["formula"] == "age + male + crp" and "timestamp" in lock and "git_commit" in lock
    assert 0.5 < out["holdout"]["c_index"] <= 1
    assert len(out["holdout"]["auc_120_ci"]) == 2
    assert [y["year"] for y in out["external"]["by_survey_year"]] == [1999, 2001]
    assert "Holdout and external evaluation" in results.read_text()
    with pytest.raises(eh.Refused, match="already"):
        eh.run(art, decisions, results, root, n_boot=5)


def test_harmonize_caps_age_and_floors_crp():
    df = cohort(50)
    df.loc[0, ["age", "crp"]] = [90, 0.01]
    h = eh.harmonize(df)
    assert h.loc[0, "age"] == 80 and h.loc[0, "crp"] == 0.21


def test_only_evaluate_holdout_opens_locked_cohorts():
    """SPEC rule 4: no other source file names the holdout or NHANES IV parquet."""
    from pathlib import Path
    root = Path(eh.__file__).resolve().parents[1]
    allowed = {"evaluation/evaluate_holdout.py", "ingestion/prepare_data.py"}
    offenders = []
    for p in list(root.glob("backend/*.py")) + list(root.glob("app/*.py")) + \
            list(root.glob("ingestion/*.py")) + list(root.glob("evals/*.py")):
        rel = p.relative_to(root).as_posix()
        text = p.read_text(encoding="utf-8")
        if rel not in allowed and ("nhanes3_holdout.parquet" in text
                                   or "nhanes4.parquet" in text):
            offenders.append(rel)
    assert offenders == []
