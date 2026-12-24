import json

import numpy as np
import pytest

from ingestion import data_checks as dc
from ingestion.load_raw import (
    COMPLETE_CASE_COLUMNS,
    DERIVED_COLUMNS,
    derive_columns,
)

EXPECTED = COMPLETE_CASE_COLUMNS + ["ucod_leading"]


def levels(results):
    return {r["code"]: r["level"] for r in results}


def test_check_envelope_shape(synthetic):
    for r in dc.run_table_checks(synthetic, EXPECTED):
        assert set(r) == {"code", "level", "message", "details"}
        assert r["level"] in {"ok", "info", "warning", "error"}


def test_clean_table_has_no_errors(synthetic):
    results = dc.run_table_checks(synthetic, EXPECTED)
    errors = [r for r in results if r["level"] == "error"]
    assert errors == []
    lv = {r["code"]: r for r in results}
    assert lv["has_survival_columns"]["details"]["value"] is True
    assert lv["has_survey_weights"]["details"]["value"] is False


def test_missing_column_flagged(synthetic):
    lv = levels(dc.run_table_checks(synthetic.drop(columns=["rdw"]), EXPECTED))
    assert lv["expected_columns"] == "error"


def test_duplicate_id_flagged(synthetic):
    df = synthetic.copy()
    df.loc[1, "sampleID"] = df.loc[0, "sampleID"]
    assert levels(dc.run_table_checks(df, EXPECTED))["duplicate_ids"] == "error"


def test_negative_and_zero_time(synthetic):
    df = synthetic.copy()
    df.loc[0, "time"] = 0
    assert dc.check_time(df)["level"] == "warning"
    df.loc[1, "time"] = -3
    assert dc.check_time(df)["level"] == "error"


def test_missing_values_flagged(synthetic):
    df = synthetic.copy()
    df.loc[0, "crp"] = np.nan
    assert dc.check_missing(df)["level"] == "error"


def test_survey_weight_column_detected_but_body_weight_is_not(synthetic):
    assert dc.check_has_survey_weights(synthetic)["details"]["value"] is False
    df = synthetic.assign(WTMEC2YR=1.0, SDMVPSU=1)
    det = dc.check_has_survey_weights(df)["details"]
    assert det["value"] is True and set(det["columns"]) == {"WTMEC2YR", "SDMVPSU"}


def test_constant_column_reported(synthetic):
    assert "eligstat" in dc.check_constant_columns(synthetic)["details"]["columns"]


def test_outcome_leakage_detected(synthetic):
    df = synthetic.assign(leak=synthetic["time"] * 2 + 1)
    r = dc.check_outcome_leakage(df)
    assert r["level"] == "error"
    assert any(p["column"] == "leak" for p in r["details"]["pairs"])


def test_redundant_pairs(synthetic):
    df = synthetic.copy()
    df["lncrp"] = np.log(df["crp"].abs() + 1)
    df["mystery"] = df["rdw"] * 3
    r = dc.check_redundant_pairs(df)
    assert r["level"] == "warning"
    assert {"a": "rdw", "b": "mystery"}.items() <= r["details"]["unknown"][0].items()
    assert any({p["a"], p["b"]} == {"crp", "lncrp"} for p in r["details"]["known"])


def test_cause_rule_clean_and_broken(synthetic):
    assert dc.check_cause_rule(synthetic)["level"] == "ok"
    df = synthetic.copy()
    i = df.index[df.ucod_leading == 10][0]
    df.loc[i, "status"] = 1
    r = dc.check_cause_rule(df)
    assert r["level"] == "error"
    assert r["details"]["unselected_cause_with_status1"] == 1


def test_cause_rule_allows_selected_death_after_month_240(synthetic):
    df = synthetic.copy()
    i = df.index[df.ucod_leading == 1][0]
    df.loc[i, ["status", "time", "permth_int"]] = [0, 240, 280]
    r = dc.check_cause_rule(df)
    assert r["level"] == "ok"
    assert r["details"]["selected_cause_status0_after_month240"] == 1


def test_cause_codes_by_year_flags_restricted_years(synthetic):
    df = synthetic.copy()
    df["year"] = np.where(df.index < 100, 2005, 2007)
    df.loc[df.index >= 100, "ucod_leading"] = df.loc[df.index >= 100, "ucod_leading"].where(
        df.ucod_leading.isin([1, 2, 10]) | df.ucod_leading.isna(), 10)
    r = dc.check_cause_codes_by_year(df)
    assert r["level"] == "warning"
    assert r["details"]["restricted_years"] == [2007]


def test_derive_columns_rules(synthetic):
    df = synthetic.copy()
    # A death from cause 10 at month 31 has status 0 but counts as all-cause death.
    df.loc[0, ["ucod_leading", "status", "time", "permth_int"]] = [10, 0, 31, 33]
    # A selected-cause death after month 240 in NHANES III is not an event by month 240.
    df.loc[1, ["ucod_leading", "status", "time", "permth_int"]] = [1, 0, 240, 290]
    df.loc[2, ["time"]] = 0
    out = derive_columns(df)
    assert out.loc[0, "event_allcause"] == 1 and out.loc[0, "event_bioage"] == 0
    assert out.loc[1, "event_allcause"] == 0
    assert out.loc[2, "followup_months"] == 0.5
    assert set(out["male"]) <= {0, 1}
    assert set(out["age_group"]) <= {"20-39", "40-59", "60+"}
    assert set(out["bmi_class"]) <= {"<25", "25-<30", "30+"}
    assert set(DERIVED_COLUMNS) <= set(out.columns)


def test_codebook_covers_every_column():
    codebook = json.loads(dc.CODEBOOK_PATH.read_text(encoding="utf-8"))
    r = dc.check_codebook(codebook, EXPECTED + DERIVED_COLUMNS)
    assert r["level"] == "ok", r["details"]
    assert len(codebook) == len(COMPLETE_CASE_COLUMNS) + 1 + len(DERIVED_COLUMNS)
    by_name = {e["name"]: e for e in codebook}
    assert "not heart rate" in by_name["pulse"]["description"].lower()
    for banned in ["lnhba1c", "lnalp", "lnbun", "lncreat_umol", "albumin_gL", "creat_umol",
                   "glucose_mmol", "lncreat", "lnuap", "lncrp", "meanbp"]:
        assert by_name[banned]["role"] == "redundant"
    for outcome in ["eligstat", "status", "time", "permth_int", "ucod_leading"]:
        assert by_name[outcome]["role"] == "outcome"


def test_codebook_check_detects_gaps():
    r = dc.check_codebook([{"name": "age", "role": "feature"}], ["age", "rdw"])
    assert r["level"] == "error"
    assert r["details"]["missing"] == ["rdw"]
    assert r["details"]["incomplete"] == ["age"]


@pytest.mark.realdata
def test_real_data_report_matches_spec():
    report = dc.build_report()
    assert report["flags"] == {"has_survival_columns": True, "has_survey_weights": False}
    errors = [c for c in dc._all_checks(report) if c["level"] == "error"]
    assert errors == [], errors
    facts = {k: next(c for c in cs if c["code"] == "section2_facts")
             for k, cs in report["cohorts"].items()}
    assert facts["nhanes3"]["details"]["actual"]["event_allcause"] == 4077
    assert facts["nhanes4"]["details"]["actual"]["event_bioage"] == 1920
