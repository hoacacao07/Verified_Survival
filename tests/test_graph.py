"""M7: the LangGraph wiring. Four end states, and Classic keeps working with a wrong key."""

import pytest
from fastapi.testclient import TestClient

from backend import graph
from backend.guardrails import RateLimiter
from backend.llm_adapters import FakeAdapter, LLMError
from tests.test_agent import SURVIVAL_PLAN, grounded_answer


@pytest.fixture(autouse=True)
def fresh_rate_limiter(monkeypatch):
    monkeypatch.setattr("backend.guardrails.rate_limiter", RateLimiter())


def test_graph_is_langgraph_with_spec_nodes():
    g = graph.build_graph()
    nodes = set(g.get_graph().nodes)
    assert {"retrieve_schema", "plan_analysis", "run_engine", "narrate_answer", "verify_output",
            "safe_fallback"} <= nodes


def path(script, question="Compare survival by sex"):
    fake = FakeAdapter(list(script))
    resp, state = graph.answer_with_state(question, adapter=fake)
    return resp, state, fake


def test_path_ok():
    resp, state, _ = path([SURVIVAL_PLAN, grounded_answer])
    assert resp.status == "ok"
    assert list(state["latency_ms"])[:3] == ["retrieve_schema", "plan_analysis", "run_engine"]


def test_path_refused():
    resp, state, _ = path([{"plan": {"tool": "run_survival_analysis", "group": "heart_rate"}}])
    assert resp.status == "refused" and resp.reason_code == "UNKNOWN_COLUMN"
    assert "run_engine" not in state["latency_ms"]


def test_path_blocked():
    resp, state, _ = path([{"plan": {"tool": "run_survival_analysis",
                                     "covariates": ["sbp", "dbp", "pulse"]}}])
    assert resp.status == "blocked"
    assert not any(k.startswith("narrate") for k in state["latency_ms"])


def test_path_fallback_after_one_retry():
    bad = {"answer": "HR was 7.77.", "mentioned_codes": []}
    resp, state, fake = path([SURVIVAL_PLAN, bad, bad])
    assert resp.status == "fallback_used"
    assert state["attempts"] == 2 and len(fake.calls) == 3
    assert [bool(f) for f in state["all_failures"]] == [True, True]


class WrongKeyAdapter:
    model = "configured-model"

    def generate(self, system, user, schema):
        raise LLMError("Gemini API error 400: API key not valid")


def test_classic_works_with_wrong_key(monkeypatch):
    from backend.main import app

    monkeypatch.setenv("LLM_API_KEY", "definitely-wrong")
    monkeypatch.setenv("LLM_MODEL", "configured-model")
    monkeypatch.setattr("backend.graph.get_adapter", lambda: WrongKeyAdapter())
    c = TestClient(app)
    assert c.get("/health").json()["llm_enabled"] is True
    r = c.post("/analyze", json={"tool": "run_survival_analysis", "group": "male"})
    assert r.status_code == 200 and not r.json()["blocked"]
    assert c.get("/").status_code == 200
    ask = c.post("/ask", json={"question": "Compare survival by sex"})
    assert ask.status_code == 200
    assert ask.json()["status"] == "refused"
    assert "Traceback" not in ask.text


def test_gemini_adapter_maps_api_errors(monkeypatch):
    pytest.importorskip("google.genai")
    from google.genai import errors

    from backend.llm_adapters import GeminiAdapter
    from backend.schemas import ToolPlan

    adapter = GeminiAdapter(api_key="definitely-wrong", model="configured-model")
    calls = []

    def fail(**kw):
        calls.append(kw)
        raise errors.APIError(400, {"error": {"message": "API key not valid",
                                              "status": "INVALID_ARGUMENT"}})
    monkeypatch.setattr(adapter._client.models, "generate_content", fail)
    with pytest.raises(LLMError):
        adapter.generate("sys", "user", ToolPlan)
    assert len(calls) == 1  # a 400 is not retried

    calls.clear()

    def busy(**kw):
        calls.append(kw)
        raise errors.APIError(503, {"error": {"message": "overloaded", "status": "UNAVAILABLE"}})
    monkeypatch.setattr(adapter._client.models, "generate_content", busy)
    monkeypatch.setattr("backend.llm_adapters.time.sleep", lambda s: None)
    with pytest.raises(LLMError):
        adapter.generate("sys", "user", ToolPlan)
    assert len(calls) == 2  # one retry on 5xx
    assert calls[0]["config"].temperature == 0.0


def test_gemini_adapter_requires_model():
    from backend.llm_adapters import GeminiAdapter
    with pytest.raises(LLMError):
        GeminiAdapter(api_key="k", model="")
