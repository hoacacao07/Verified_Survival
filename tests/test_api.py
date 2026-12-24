import pytest
from fastapi.testclient import TestClient

from backend.main import app

client = TestClient(app)


def test_health():
    r = client.get("/health")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok" and body["data_loaded"] is True
    assert body["llm_enabled"] is False


def test_schema():
    body = client.get("/schema").json()
    assert "rdw" in body["allowed_columns"]
    assert body["columns"]["pulse"]["unit"] == "mmHg"
    assert body["cohorts"] == ["nhanes3_dev"]
    assert any("heart rate" in n for n in body["notes"])


def test_analyze_survival_ok():
    r = client.post("/analyze", json={"tool": "run_survival_analysis", "group": "male",
                                      "covariates": ["age", "male"]})
    assert r.status_code == 200
    body = r.json()
    assert body["blocked"] is False
    assert {"km", "logrank", "cox"} <= set(body["metrics"])


def test_analyze_baseline_ok():
    r = client.post("/analyze", json={"tool": "run_mortality_baseline",
                                      "covariates": ["age", "male"], "horizon_months": 120})
    assert r.status_code == 200 and "auc_mean" in r.json()["metrics"]


def test_blocked_returns_200():
    r = client.post("/analyze", json={"tool": "run_survival_analysis",
                                      "covariates": ["sbp", "dbp", "pulse"]})
    assert r.status_code == 200
    assert r.json()["blocked"] is True
    r = client.post("/analyze", json={"tool": "run_survival_analysis", "covariates": ["smoking"]})
    assert r.json()["block_reason"].startswith("UNKNOWN_COLUMN")


@pytest.mark.parametrize("body", [
    {"tool": "run_survival_analysis", "group": "male", "extra": 1},
    {"tool": "run_mortality_baseline", "covariates": []},
    {"tool": "run_mortality_baseline", "covariates": ["age"], "horizon_months": 300},
    {"tool": "run_survival_analysis", "n_groups": 7, "group": "crp"},
    {"tool": "exec_python", "code": "print(1)"},
    {"tool": "run_survival_analysis", "group": "male", "outcome": "status"},
])
def test_malformed_requests_422(body):
    assert client.post("/analyze", json=body).status_code == 422


def test_locked_cohort_refused():
    r = client.post("/analyze?cohort=nhanes3_holdout",
                    json={"tool": "run_survival_analysis", "group": "male"})
    assert r.status_code == 403


def test_features():
    assert client.get("/features").json()["consensus"] == ["rdw"]


def test_ask_without_key_is_503():
    r = client.post("/ask", json={"question": "Compare survival by sex"})
    assert r.status_code == 503
    assert "Classic" in r.json()["detail"]


def test_shiny_app_is_mounted_after_api():
    r = client.get("/")
    assert r.status_code == 200
    assert "VeriSurv" in r.text and "Not medical advice" in r.text
    assert client.get("/health").headers["content-type"].startswith("application/json")


def test_no_stack_trace_on_internal_error(monkeypatch):
    import backend.modeling as m

    def boom(*a, **k):
        raise RuntimeError("secret internal detail")
    monkeypatch.setattr(m, "run_analysis", boom)
    c = TestClient(app, raise_server_exceptions=False)
    r = c.post("/analyze", json={"tool": "run_survival_analysis", "group": "male"})
    assert r.status_code == 500
    assert "secret" not in r.text and "Traceback" not in r.text
