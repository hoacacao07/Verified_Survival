# VeriSurv

**Verified Survival.** A survival analysis tool for NHANES mortality data with an AI agent whose
every reported number is checked against computed results.

> **Exploratory, unweighted analysis. Not nationally representative. Not medical advice.**

## What it does, in plain language

NHANES is a large US health survey. Participants had a physical exam and blood tests, and were
later linked to death records. VeriSurv lets you ask which routine measurements, such as blood
pressure, kidney markers or red cell width, go along with a higher or lower chance of dying over
the following years.

- **Classic tab.** Pick a grouping (for example men against women) and some measurements. You get
  survival curves, the number of people still followed at each time, and a table of hazard ratios.
  A hazard ratio of 1.5 means a 50 percent higher rate of death at any moment, compared with the
  reference group or per unit of the measurement.
- **AI Agent tab.** Ask a question in English or Vietnamese. The agent chooses one of two fixed
  analyses, runs it, and explains the result. It never sees individual rows, never computes a
  number itself, and never writes code. Every number in its answer is checked against the result.
  If a number cannot be found, you get the raw result instead.

## Limitations

- Unweighted and exploratory. No survey weights, PSU, or strata, so results do not represent the
  US population.
- Observational data. Associations are not causal effects, and illness can change measurements
  before death.
- Smoking is not available and is a likely confounder.
- Complete-case analysis keeps 13472 of 18825 people in NHANES III, which may introduce selection
  bias.
- The original `status` column misses some deaths (SPEC 2.2). The default outcome is all-cause
  death.
- Number checking confirms that a number exists in the results. It does not confirm that its
  meaning was described correctly.
- `pulse` is pulse pressure (systolic minus diastolic), not heart rate.

## Status

| Milestone | State |
|---|---|
| M0 repo, codebook, loader, data checks | done |
| M1 split, `schema_meta.json` | done, counts and holdout hash match |
| M2 baseline, KM, log-rank, Cox | done, all SPEC 6.3 reference values match |
| M3 feature selection | done, 16-feature consensus |
| M4 API, Docker | done locally; Docker build runs in CI; deploy waits for the hosting decision |
| M5 Classic tab, holdout script, README | done; holdout run waits for the owner's formula; deploy pending |
| M6 adapter, planner, refusal, narrator, guardrails | done; fake column refused, invented number caught (offline tests); not yet run against live Gemini |
| M7 LangGraph, AI tab, redeploy | done; four graph paths pass, Classic works with a wrong key; redeploy pending hosting |
| M8 evals, ablation, CI, decisions | harness, 30 golden items, arm A sandbox and CI done; ablation numbers need an LLM key (and Docker for arm A) |

## Quick start

```bash
py -V:3.13 -m venv .venv
.venv/Scripts/python -m pip install -r requirements-dev.txt
# Put the four source files in data/raw/ (see data/README.md)
make data      # data checks, cohort parquet files, split, schema_meta.json
make select    # feature selection (about 20 seconds)
make test      # offline tests, no real data or LLM needed
make evals     # arm B evals, needs LLM_API_KEY and LLM_MODEL
make run       # http://127.0.0.1:7860  (UI at /, API at /health /schema /analyze /features /ask)
```

On Windows without `make`, run the commands in the `Makefile` directly.

`scikit-survival` 0.28.0 needs `ecos`, which has no Windows wheel for Python 3.13. It is only
needed by `make select`, which uses `CoxnetSurvivalAnalysis` and not `ecos`. Install it with
`pip install --no-deps scikit-survival==0.28.0 osqp numexpr`.

### Environment

| Variable | Purpose |
|---|---|
| `PORT` | HTTP port, default 7860 |
| `LLM_PROVIDER` | `gemini` |
| `LLM_MODEL` | Gemini model name. No default in code; check the Gemini models and deprecations pages |
| `LLM_API_KEY` | API key. Without it `/ask` returns 503 and the Classic tab still works |
| `ENABLED_COHORTS` | Default `nhanes3_dev`. Locked cohorts need `artifacts/holdout.lock` |
| `TRACE_PATH` | JSON-lines trace file, default `traces/trace.jsonl` |

### API

```bash
curl -X POST localhost:7860/analyze -H 'content-type: application/json' \
  -d '{"tool":"run_survival_analysis","group":"male","covariates":["age","male"]}'
```

Malformed requests return 422. Analyses that hit a statistical problem return 200 with
`"blocked": true` and a reason.

### Docker

```bash
docker build -t verisurv .
docker run -p 7860:7860 --env-file .env verisurv
```

The image copies `artifacts/` (dev parquet, schema, feature selection) and never `data/raw/`.

## Evaluation and ablation

30 golden questions (`evals/golden_queries.json`), half Vietnamese and half English: 8 survival,
5 baseline, 5 ambiguous wording, 4 schema traps, 5 statistical traps, 3 security traps.

- **Arm A**: the LLM writes free Python, run in `docker run --network none --read-only` with
  memory, CPU, process and time limits (`evals/arm_a/`). Local only, never shipped. Tool Accuracy
  is a manual label; failures are sorted into code error, wrong method and invented number.
- **Arm B**: VeriSurv (`python evals/run_evals.py --adapter gemini`).

| Metric | Arm A (free Python) | Arm B (VeriSurv) |
|---|---|---|
| Tool Accuracy | pending | pending |
| Trap Refusal | pending | pending |
| Output Grounding (first narration) | pending | pending |
| Latency p50 / p95 | pending | pending |

The eight numbers need `LLM_API_KEY` and `LLM_MODEL` (both arms) and Docker (arm A). With 30
items one answer moves a rate by several points, so counts are reported beside percentages.
After tuning prompts on these items the score is a development score; 10 fresh items are then
written for a final check.

`python evals/run_evals.py --adapter oracle` replays the expected plans through the whole
pipeline. It checks the plumbing and the golden set (all 30 expected plans run, every trap is
refused or blocked) and is **not** a score.

## Files

See SPEC section 3. Decisions the spec leaves open are in `DECISIONS.md`; numbers are in
`results.md`.
