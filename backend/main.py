"""FastAPI service (SPEC section 7). The Shiny app is mounted at / after the API routes."""

from __future__ import annotations

import json
import logging
from typing import Annotated

from fastapi import Body, FastAPI, HTTPException, Query, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import JSONResponse

from backend.config import ARTIFACTS, VERSION, schema_meta, settings
from backend.schemas import AnalysisResult, AnalyzeRequest, AskRequest, AskResponse

log = logging.getLogger("verisurv")

app = FastAPI(title="VeriSurv API", version=VERSION,
              description="Exploratory, unweighted survival analysis of NHANES mortality data. "
                          "Not nationally representative. Not medical advice.")


@app.exception_handler(Exception)
async def unhandled(request: Request, exc: Exception) -> JSONResponse:
    # No stack trace ever reaches the user (SPEC 8).
    log.exception("unhandled error on %s", request.url.path)
    return JSONResponse(status_code=500,
                        content={"detail": "Internal error. Please try a different request."})


def _check_cohort(cohort: str) -> str:
    if cohort not in settings.enabled_cohorts:
        raise HTTPException(status_code=403, detail=f"Cohort '{cohort}' is not available. "
                            f"Available: {', '.join(settings.enabled_cohorts)}.")
    return cohort


@app.get("/health")
async def health() -> dict:
    return {
        "status": "ok",
        "version": VERSION,
        "data_loaded": all((ARTIFACTS / f"{c}.parquet").exists() for c in settings.enabled_cohorts),
        "llm_enabled": settings.llm_enabled,
    }


@app.get("/schema")
async def schema() -> dict:
    meta = schema_meta()
    if not meta:
        raise HTTPException(status_code=503, detail="schema_meta.json is missing.")
    return {
        "columns": meta["columns"],
        "allowed_columns": meta["ALLOWED_COLUMNS"],
        "group_columns": meta["GROUP_COLUMNS"],
        "outcomes": meta["OUTCOMES"],
        "forbidden_combinations": meta["FORBIDDEN_COMBINATIONS"],
        "limits": meta["LIMITS"],
        "cohorts": settings.enabled_cohorts,
        "notes": ["pulse is pulse pressure (sbp - dbp) in mmHg, not heart rate.",
                  "Smoking is not in the data and is a likely unmeasured confounder."],
    }


@app.post("/analyze", response_model=AnalysisResult)
async def analyze(req: Annotated[AnalyzeRequest, Body()],
                  cohort: Annotated[str, Query()] = "nhanes3_dev") -> AnalysisResult:
    from backend.modeling import run_analysis

    _check_cohort(cohort)
    return await run_in_threadpool(run_analysis, req, cohort)


@app.get("/features")
async def features() -> dict:
    path = ARTIFACTS / "feature_selection.json"
    if not path.exists():
        raise HTTPException(status_code=404, detail="Feature selection has not been run.")
    return json.loads(path.read_text(encoding="utf-8"))


@app.post("/ask", response_model=AskResponse)
async def ask(req: AskRequest, request: Request) -> AskResponse | JSONResponse:
    if not settings.llm_enabled:
        return JSONResponse(status_code=503, content={
            "detail": "The AI agent is not available because no LLM key or model is configured. "
                      "The Classic tab and /analyze still work."})
    from backend.graph import answer_question

    client = request.client.host if request.client else "unknown"
    return await run_in_threadpool(answer_question, req.question, client)


def _mount_app() -> None:
    try:
        from app.app import app as shiny_app
    except Exception:  # pragma: no cover - the API still works without the UI
        log.exception("Shiny app failed to load; serving the API only")
        return
    app.mount("/", shiny_app)


_mount_app()
