# VeriSurv SPEC

**VeriSurv** (Verified Survival) is a survival analysis tool for NHANES mortality data with an AI agent whose every reported number is checked against computed results.

| Field | Value |
|---|---|
| Repo and package | `verisurv` |
| Research question | Which routine clinical measurements are associated with long-term mortality in NHANES, and can an LLM agent run and explain those analyses without inventing numbers? |
| Owner | Minh Hoa Vu, Dr. Shaw's group, Moffitt |
| Spec version | 1.0, 2026-12-23 |
| Status | Ready to build M0 to M8. M9 is gated, see section 12 |

## 0. Rules for the coding agent

1. Build one milestone at a time in the order of section 13. Stop after each milestone, run its acceptance check, and show the output.
2. Never invent a data fact. Section 2 was measured on the real files. If the data disagrees with section 2, stop and report the difference.
3. The LLM never sees raw rows, never computes a number, and never produces code that gets executed in the app. `exec` and `eval` are banned in `backend/` and `app/`.
4. Never open the holdout or the NHANES IV cohort outside `evaluation/evaluate_holdout.py`. No exploration, no plots, no tests on their values.
5. Every analysis function returns the envelope in section 5. Expected statistical problems return `blocked=True` with a reason. They do not raise.
6. All tests run offline with a fake LLM and synthetic data. Tests needing the real files are marked `@pytest.mark.realdata` and skip when files are absent.
7. Secrets come only from environment variables. No raw data in git.
8. Append one entry to `DECISIONS.md` for every choice this spec leaves open.
9. If a reference value in section 6 is missed, fix the code. Do not edit the reference value.

## 1. Scope

**In scope for M0 to M8.** Data checks, a fixed split, a logistic baseline, Kaplan-Meier, log-rank, Cox, four-way feature selection, a FastAPI service, a Shiny for Python app, a LangGraph agent, evals, and CI.

**In scope for M9, gated.** Causal layer with DAG, stabilized IPTW, balance checks, and E-value. FAISS retrieval.

**Out of scope.** Clinical advice, individual risk prediction for real patients, nationally representative estimates, Moffitt internal data, and any claim of proven causation.

## 2. Data facts, verified on the project files

### 2.1 Files

Place the four files in `data/raw/`. The loader verifies SHA-256 before reading.

| File | Rows | Cols | SHA-256 |
|---|---|---|---|
| `NHANES3.xlsx` | 18825 | 89 | `65e406536dac81352f8a71f810908ad7451b386954acaa14d9c8358c50c074e7` |
| `NHANES4.xlsx` | 55081 | 89 | `722cce494f45421b1ac5d3783f18a2440963e5ad760d05c6e5ec9782a2109645` |
| `NHANES3_age_complete_cases.xls` | 13472 | 50 | `d3d72c1c9974960555b8db7332b6a46fbe5ef31234d332b66bcd8159c7dbe72f` |
| `NHANES4_age_complete_cases.xls` | 25250 | 50 | `82bb1706d394600439a98ed30cd6b971d396ce98c67876533d010727e5a0a62e` |

- The **complete-case files are the analysis cohorts**, as Dr. Shaw instructed. They have no missing values and no duplicate `sampleID`.
- Every complete-case row exists in the matching full file with identical values. The full files are used only to add `ucod_leading`, joined one to one on `sampleID`.
- NHANES III has one wave (`wave=0`). NHANES IV complete cases cover survey years 1999 to 2009 (`wave` 1 to 6).
- There are survival columns. There are **no survey weights, PSU, or strata**.
- Read with `pandas.read_excel(engine="calamine")`, which handles both formats.
- The layout matches the datasets shipped with the BioAge R package (`kdm0`, `phenoage0`). Record the exact Zenodo URL in `data/README.md`. It is not in the roadmap, so ask the owner.

### 2.2 What `status` really means

`status` is **not** all-cause death. It equals 1 only for deaths from a selected list of leading causes, within a 240 month cap in NHANES III.

| `ucod_leading` | Cause | `status` |
|---|---|---|
| 1, 2, 3 | Heart disease, cancer, chronic lower respiratory disease | 1 |
| 5, 6, 7, 9 | Cerebrovascular, Alzheimer's, diabetes, nephritis | 1 |
| **4, 8, 10** | **Accidents, influenza and pneumonia, all other causes** | **0, although the person died** |
| missing with `status=1` | Death with no recorded cause (42 in III, 8 in IV) | 1 |

There are zero exceptions in either complete-case file. In NHANES III, another 451 people who died of a selected cause after month 240 also have `status=0`. The cause rule explains a person who died at 30 months with `status=0`, for example `1991_719`, cause 10, `time=31`.

### 2.3 The definition breaks in NHANES IV from 2007

From survey year 2007 the file contains only cause codes 1, 2, and 10. Stroke, diabetes, COPD, Alzheimer's, and kidney deaths fall into code 10 and therefore get `status=0`. The [CDC data dictionary](https://www.cdc.gov/nchs/data/datalinkage/public-use-2015-linked-mortality-files-data-dictionary.pdf) documents this restriction for 2007 to 2014. `status` is not comparable between 1999 to 2005 and 2007 onward.

### 2.4 Outcomes used by VeriSurv

| Outcome | Definition | Use |
|---|---|---|
| `event_allcause` (default) | Any death observed by the end of follow-up, month 240 in III | Primary |
| `event_bioage` | Original `status` | Secondary. Blocked for survey years 2007 and later |

```python
died = (df.status == 1) | df.ucod_leading.notna()
within = (df.wave > 0) | (df.time < 240) | (df.permth_int <= 240) | (df.status == 1)
df["event_allcause"] = (died & within).astype(int)
df["event_bioage"] = df.status.astype(int)
df["followup_months"] = df.time.clip(lower=0.5).astype(float)
```

- `time` is the time axis. It behaves like months from the exam and is capped at 240 in III. `permth_int` is months from the interview and is never a feature.
- Four people in each cohort have `time=0`. They get 0.5 months.
- With `event_bioage`, other deaths are treated as censored. Cox then estimates a cause-specific hazard, and 1 minus KM overstates absolute risk. Emit `COMPETING_RISKS`.

| Cohort | n | `event_allcause` | `event_bioage` |
|---|---|---|---|
| NHANES III | 13472 | 4077 | 2667 |
| NHANES IV | 25250 | 3476 | 1920 |

In NHANES III nobody is censored before month 240 under `event_allcause`. A binary label "died within h months" is therefore fully observed for any h up to 239.

### 2.5 Column traps

| Trap | Rule |
|---|---|
| `pulse` equals `sbp - dbp` | It is pulse pressure in mmHg, **not heart rate**. Label it so |
| `lnhba1c` is `log(1+hba1c)` in III and `log(hba1c)` in IV | Never use it. Use `hba1c` |
| `lnalp`, `lnbun`, `lncreat_umol` do not equal the log of the rounded raw column, and `lnbun` differs by up to 0.69 | Never use them. Transform inside the pipeline |
| `albumin_gL`, `creat_umol`, `glucose_mmol`, `lncreat`, `lnuap`, `lncrp` duplicate another column | Excluded from features |
| `meanbp` and `pulse` are linear functions of `sbp` and `dbp` | Never in one model with both |
| `bmi` comes from `weight` and `height`, and correlates 0.86 with `waist` | Do not combine `bmi`, `weight`, `height` |
| CRP sits at the floor 0.21 for 67 percent of III, while IV goes down to 0.01 | Floor IV at 0.21 before any cross-cohort use |
| Age is top-coded at 90 in III, 85 in IV to 2005, 80 from 2007 | Cap at 80 for cross-cohort work |
| `edu` and `race` are collapsed copies of `education` and `ethnicity` | Use `edu` and `race` |
| `eligstat` is constant. `status`, `time`, `permth_int`, `ucod_leading` are outcome data | Banned as features |
| **Smoking is not in the data** | State it as a major unmeasured confounder everywhere results are explained |

### 2.6 Columns

`data/codebook.json` holds one entry for each of the 50 complete-case columns plus `ucod_leading` and the derived columns. Entry format

```json
{"name": "rdw", "label": "Red cell distribution width", "description": "Variation in red blood cell size.",
 "unit": "%", "dtype": "float", "role": "feature", "aliases": ["RDW", "độ phân bố hồng cầu"], "notes": ""}
```

`role` is one of `id`, `design`, `feature`, `redundant`, `outcome`, `derived`. Units below follow NHANES convention and match the observed ranges.

| Allowed Cox and baseline features | Unit |
|---|---|
| `age` | years |
| `male` (derived, `gender==1`) | 0 or 1 |
| `edu` (1 less than high school, 2 high school, 3 some college, 4 college) | category |
| `race` (1 White, 2 Black, 3 other including Hispanic) | category |
| `bmi`, `waist` | kg/m2, cm |
| `sbp`, `dbp`, `pulse` | mmHg |
| `albumin` | g/dL |
| `alp` (alkaline phosphatase) | U/L |
| `bun`, `creat`, `glucose`, `ttbl` (total bilirubin), `uap` (uric acid) | mg/dL |
| `crp`, `hdl`, `totchol` | mg/dL |
| `hba1c`, `lymph`, `monopa`, `rdw` | % |
| `mcv` | fL |
| `rbc`, `wbc` | 10^6/uL, 10^3/uL |

Category labels are inferred from counts and need one confirmation against the source documentation. `phpfast` (hours fasting) and `pregnant` are adjustment or filter columns and are not offered as predictors.

KM grouping variables are `male`, `edu`, `race`, `age_group` (20 to 39, 40 to 59, 60 and over), `bmi_class` (under 25, 25 to under 30, 30 and over), or any numeric feature cut into 2 to 4 quantile groups.

## 3. Repository

```text
verisurv/
  .github/workflows/ci.yml
  data/raw/                    # gitignored
  data/codebook.json
  data/README.md               # source URL, checksums, licence note
  artifacts/                   # cohort parquet, split_ids.json, schema_meta.json, feature_selection.json
  ingestion/{load_raw,data_checks,prepare_data}.py
  backend/
    main.py  schemas.py  config.py  modeling.py  feature_selection.py
    warnings_catalog.py  guardrails.py  llm_adapters.py  graph.py  tracing.py
  app/app.py                   # Shiny UI, talks only over HTTP
  evaluation/evaluate_holdout.py
  evals/{golden_queries.json,run_evals.py,arm_a/}
  tests/
  results.md  DECISIONS.md  README.md
  Dockerfile  docker-compose.yml  Makefile
  requirements.txt  requirements-dev.txt  .env.example  .gitignore
```

Do not create empty files for M9 (`causal.py`, `build_index.py`).

Python 3.13. These versions were installed together and exercised in a prototype.

```text
# requirements.txt
pandas==2.3.3
numpy==2.5.5
scipy==1.18.1
pyarrow==27.0.0
scikit-learn==1.9.1
lifelines==0.30.3
matplotlib==3.11.2
pydantic==2.14.4
fastapi==0.168.4
uvicorn==0.58.0
httpx==0.29.0
shiny==1.11.0
langgraph==1.3.6
google-genai==3.12.0

# requirements-dev.txt
-r requirements.txt
python-calamine==0.11.0
scikit-survival==0.28.0
pytest==9.2.0
ruff==0.17.8
```

`make` targets are `data`, `select`, `test`, `lint`, `run`, `docker`, `evals`, and `all` (`data select lint test`).

## 4. Ingestion

### 4.1 `data_checks.py`

Writes `artifacts/data_report.json` and prints a short summary. Each check returns `{code, level, message, details}`.

Checks cover checksum, expected columns, dtype, missing share per column, duplicate IDs, `has_survival_columns`, `has_survey_weights`, negative or zero time, constant columns, numeric columns with absolute Spearman correlation above 0.95 to an outcome, redundant feature pairs above 0.95, the 4/8/10 rule of section 2.2, and cause codes available per survey year.

Expected on real data is `has_survival_columns=true` and `has_survey_weights=false`.

### 4.2 `prepare_data.py`

1. Load, join `ucod_leading`, derive outcomes and columns, write one parquet file per cohort (about 2 MB total).
2. Split NHANES III by ID. The rule does not depend on row order or library version.

```python
def is_holdout(sample_id: str, seed: int = 20261223, frac: float = 0.20) -> bool:
    h = hashlib.sha256(f"{seed}:{sample_id}".encode()).hexdigest()[:8]
    return int(h, 16) / 2**32 < frac
```

| Split | n | `event_allcause` | `event_bioage` |
|---|---|---|---|
| `nhanes3_dev` | 10734 | 3253 | 2107 |
| `nhanes3_holdout` | 2738 | 824 | 560 |

SHA-256 of the sorted holdout IDs joined by newline is `15f7f5f710a7c3234e07f4655878cbf74d315df9ebdface4bb6af6654a688c7d`.

3. NHANES IV is the external validation cohort and is locked together with the holdout.
4. Write `schema_meta.json` with `ALLOWED_COLUMNS`, dtype, unit, category levels, and min, max, and quantiles computed on dev only.

The app and agent serve `nhanes3_dev` only. After the holdout lock file exists, `config.py` may enable the full cohorts through `ENABLED_COHORTS`.

## 5. Result envelope

```python
class Warning_(BaseModel):
    code: str
    message: str
    must_mention: bool = False

class AnalysisResult(BaseModel):
    metrics: dict
    sample_meta: dict        # cohort, n, events, outcome, horizon_months, variables, group sizes
    warnings: list[Warning_]
    plot_payload: dict | None
    blocked: bool = False
    block_reason: str | None = None
```

All floats are finite Python floats. NaN and infinity become `None` plus a warning. Plot payloads carry data, never images.

| Warning code | Trigger | Must mention |
|---|---|---|
| `UNWEIGHTED` | Always | No, shown in the UI banner |
| `SMALL_GROUP` | A group has 20 to 49 people | Yes |
| `LOW_EPV` | Fewer than 10 events per model term | Yes |
| `PH_VIOLATION` | Schoenfeld p below 0.05, name the terms | Yes |
| `COMPETING_RISKS` | `outcome=event_bioage` | Yes |
| `COLLINEAR` | Any VIF above 10 | Yes |
| `NOT_CONVERGED` | lifelines convergence warning | Yes |

| Block reason | Trigger |
|---|---|
| `GROUP_TOO_SMALL` | Any group, or the whole sample, under 20 |
| `NO_EVENTS` | Zero events overall or in any compared group |
| `UNKNOWN_COLUMN` | Column not in `ALLOWED_COLUMNS` |
| `FORBIDDEN_COMBINATION` | Section 2.5 redundancy rule |
| `INVALID_TIME` | Negative time |
| `OUTCOME_NOT_COMPARABLE` | `event_bioage` with survey year 2007 or later |

With about ten thousand people, tiny departures give small Schoenfeld p-values. The `PH_VIOLATION` message must say so and advise looking at the effect over time.

## 6. Analyses

### 6.1 `run_mortality_baseline(df, covariates, horizon_months=120, outcome="event_allcause")`

A scikit-learn `Pipeline` with `ColumnTransformer` (standardize numeric, one-hot categorical, drop first) and `LogisticRegression(max_iter=2000)`. The label is death by the horizon. Horizons run from 12 to 239 and only NHANES III is accepted, because its label has no censoring. For `event_bioage`, people who died of other causes before the horizon count as negatives, with a warning.

Returns five-fold AUC (mean and SD), Brier score, prevalence, odds ratios per SD, and a calibration table with ten bins. Folds use `StratifiedKFold(5, shuffle=True, random_state=20261223)`.

The roadmap also mentions linear regression. It has no valid continuous outcome here, so it is left out.

### 6.2 `run_survival_analysis(df, group=None, covariates=None, outcome, n_groups=3, at_months=[60,120,180])`

- **KM.** Survival and 95 percent CI at requested months, median if reached, number at risk, curve payload thinned to at most 300 points per group.
- **Log-rank.** Two-group or multivariate test.
- **Cox.** `CoxPHFitter` with Efron ties. Per term return `hr`, `hr_ci_low`, `hr_ci_high`, `p_value`, and the unit of change. Also return `c_index`, labelled as apparent (in-sample). Schoenfeld test uses `time_transform="rank"`.
- At least one of `group` or `covariates` is required.

### 6.3 Reference values

Tolerance is 0.001 unless noted. All are on `nhanes3_dev`, with `male` as 0 or 1 and other covariates unscaled.

| Check | `event_allcause` | `event_bioage` |
|---|---|---|
| KM men at 60, 120, 239 months | 0.9188, 0.8256, 0.6538 | 0.9435, 0.8768, 0.7594 |
| KM women at 60, 120, 239 months | 0.9525, 0.8759, 0.7380 | 0.9668, 0.9126, 0.8238 |
| Log-rank statistic by sex | 96.8545 | 66.8332 |
| Cox `age + male`, HR age | 1.0849 | 1.0913 |
| Cox `age + male`, HR male (95% CI) | 1.5418 (1.4387, 1.6523) | 1.5730 (1.4432, 1.7144) |
| Cox `age + male`, C-index | 0.8326 | 0.8547 |
| Schoenfeld p for age, male | 0.0006, 0.4898 | 0.3842, 0.5606 |

- Logistic `age + male` five-fold AUC is 0.8586 at 120 months (1588 deaths) and 0.8810 at 239 months, tolerance 0.002.
- With all-cause death, `PH_VIOLATION` must name `age` and must not name `male`.
- Hand check for tests. Times `[2,3,4,5,6]`, events `[1,0,1,0,1]`. KM is 0.8 at 2, 0.533333 at 4, and 0 at 6. Tests also compare lifelines to a small numpy implementation.

### 6.4 Feature selection

Runs offline with `make select` and writes `artifacts/feature_selection.json` and one overlay figure. The API serves the file. It takes roughly 25 seconds on two cores, which is too slow for free hosting. Candidates are `bmi waist albumin alp bun creat glucose ttbl uap lymph mcv monopa rbc rdw wbc crp dbp sbp hba1c hdl totchol`. Age and sex are always kept and not voted on.

| Method | A feature gets a vote when |
|---|---|
| Univariate Cox adjusted for age | Benjamini-Hochberg q at most 0.05 |
| L1 Cox (`CoxnetSurvivalAnalysis`, five-fold) | Nonzero at the largest penalty within one SE of the best C-index |
| Random forest, death by 120 months, 25 percent internal validation | Permutation importance mean minus one SD is above 0 |
| Correlation filter, absolute Spearman at most 0.8 | It survives, walking features by univariate p-value |

Consensus means at least three of four votes. The prototype gave `waist albumin alp creat glucose uap lymph mcv rdw wbc crp dbp sbp hba1c totchol`. Expect at most two features of difference. This list ranks association. It does not show cause.

### 6.5 Holdout and external evaluation

`evaluate_holdout.py` runs once, after the model formula is written in `DECISIONS.md`. It creates `artifacts/holdout.lock` with timestamp and git commit, and refuses to run if the lock exists.

1. Fit on dev, report C-index and 120 month AUC and Brier on the holdout, with 500 bootstrap resamples for CI.
2. Refit on dev with age capped at 80 and CRP floored at 0.21, then apply to NHANES IV. Report C-index and calibration at 60 months for `event_allcause`, by survey year. Follow-up is nearly complete at 60 months, with 16 people censored earlier, all in 2009.

Whatever comes out goes into `results.md`. The model does not change afterward.

## 7. API

One FastAPI process on `PORT` (default 7860). The Shiny app is mounted at `/` **after** the API routes. This layout worked in a prototype.

| Endpoint | Purpose |
|---|---|
| `GET /health` | Status, version, data loaded, `llm_enabled` |
| `GET /schema` | Columns, units, levels, cohorts, limits |
| `POST /analyze` | Runs one analysis, no LLM |
| `GET /features` | Stored feature selection result |
| `POST /ask` | Agent. Returns 503 with a clear message when no key is set |

```python
class BaselineArgs(BaseModel):
    tool: Literal["run_mortality_baseline"]
    covariates: list[str] = Field(min_length=1, max_length=15)
    horizon_months: int = Field(120, ge=12, le=239)
    outcome: Outcome = "event_allcause"

class SurvivalArgs(BaseModel):
    tool: Literal["run_survival_analysis"]
    group: str | None = None
    covariates: list[str] = Field(default_factory=list, max_length=15)
    n_groups: int = Field(3, ge=2, le=4)
    at_months: list[int] = Field(default=[60, 120, 180], max_length=5)
    outcome: Outcome = "event_allcause"

AnalyzeRequest = Annotated[BaselineArgs | SurvivalArgs, Field(discriminator="tool")]
```

Every field needs an English description, because the planner reads it. Models use `extra="forbid"`. Malformed requests return 422 and blocked analyses return 200 with `blocked=true`. Fits run through `run_in_threadpool`, and results are cached by request hash.

## 8. App

The Shiny server calls the API with `httpx.AsyncClient` at `http://127.0.0.1:$PORT`. **Use async calls only.** A blocking call would freeze the event loop that must answer it.

- **Tab Classic.** Left panel for choices, right area for the KM plot with numbers at risk and the Cox table, bottom strip for warnings. Works with no API key.
- **Tab AI Agent.** Shows, in this order, the chosen tool with its arguments, the raw result table and plot, then the explanation. Raw JSON is one click away.
- **Tab Causal.** Hidden until M9.
- A permanent banner reads "Exploratory, unweighted analysis. Not nationally representative. Not medical advice."
- Each status has its own look. No stack trace ever reaches the user.

## 9. Agent

### 9.1 State graph

```text
input_guard -> retrieve_schema -> plan_analysis -> run_engine -> narrate_answer -> verify_output -> END ok
                                       |                |               ^                |
                                       v                v               +-- one retry ---+
                                  END refused      END blocked                           |
                                                                    safe_fallback -> END fallback_used
```

```python
class AskResponse(BaseModel):
    status: Literal["ok", "refused", "blocked", "fallback_used"]
    reason_code: str | None
    answer: str
    plan: dict | None
    result: AnalysisResult | None
    trace_id: str
```

| Node | Contract |
|---|---|
| `input_guard` | Runs before the graph. Max 500 characters, 10 requests per minute per client, small injection pattern list. It is a first filter, and the real protection is the closed tool set |
| `retrieve_schema` | Returns the whole codebook. A separate node so M9 can swap in FAISS |
| `plan_analysis` | LLM returns a `ToolPlan`. Code then validates every column against `schema_meta.json` |
| `run_engine` | Calls the same function as `/analyze` |
| `narrate_answer` | LLM sees only the question, metrics, sample meta, and warnings |
| `verify_output` | Pure code, section 9.3 |
| `safe_fallback` | Fixed template with the raw JSON |

`ToolPlan` is `BaselineArgs`, `SurvivalArgs`, or `RefuseArgs(tool="refuse_unsupported", reason_code, message)`.

Refusal codes are `UNKNOWN_COLUMN` (list the real columns), `CAUSAL_CLAIM`, `OUT_OF_SCOPE`, `MEDICAL_ADVICE`, `NEEDS_CLARIFICATION`, and `INJECTION`. If the plan is invalid, return `NEEDS_CLARIFICATION`. Never guess a column.

Each tool description has one sentence on when to use it and one on when not to. Answers follow the language of the question, Vietnamese or English.

### 9.2 LLM adapter

```python
class LLMAdapter(Protocol):
    def generate(self, system: str, user: str, schema: type[BaseModel]) -> LLMReply: ...
    # LLMReply has parsed, input_tokens, output_tokens, latency_ms
```

Provide `GeminiAdapter` and `FakeAdapter`. The model comes from `LLM_MODEL` with **no default in code**, because Gemini model names are retired often. Check the [models page](https://ai.google.dev/gemini-api/docs/models) and [deprecations page](https://ai.google.dev/gemini-api/docs/deprecations) when setting it. Use temperature 0 if the model supports it, a 30 second timeout, and one retry on 429 or 5xx. An LLM failure during narration leads to `safe_fallback`.

### 9.3 `verify_numbers_grounded(answer, result, column_names)`

1. Remove column names from the text first, since `hba1c` and `vitaminB12` contain digits.
2. The narrator must use a decimal point and no thousands separator, in Vietnamese too. A digit, comma, digit sequence fails.
3. Extract each number and compare it with every numeric leaf in metrics and sample meta. It matches if the difference is at most half a unit in the last written decimal.
4. A written integer without a percent sign matches only integer values, so "HR is about 2" fails for 1.54. Scientific notation is exempt from this rule.
5. Percentages may match `100*v` or `100*(1-v)` for v in 0 to 1, or `100*abs(hr-1)` for fields named `hr`.
6. "p < c" passes only for c in 0.05, 0.01, 0.001, 0.0001 when some p-value field is below c.
7. The literal 95% is allowed for confidence intervals.

With HR 1.541812, CI 1.4387 to 1.6523, p 7e-34, KM 0.8256, C-index 0.832598, n 10734

| Text | Expected |
|---|---|
| HR is 1.54 (95% CI 1.44 to 1.65), p < 0.001 | pass |
| 54% higher hazard | pass |
| Survival was 82.6% | pass |
| 17.4% had died | pass |
| p = 7e-34 | pass |
| No numbers here | pass |
| hba1c and vitaminB12 matter | pass |
| HR is 1.60 | fail |
| HR is about 2 | fail |
| HR là 1,54 | fail |
| n = 10,734 | fail |
| Survival at 120 months, when 120 is absent from the JSON | fail |
| HR of 1.4387 (really the lower CI bound) | **pass, known limitation** |

The last row shows that swapped meanings are not caught. The raw result always sits beside the answer for this reason.

`verify_warnings_mentioned` checks that each `must_mention` warning appears. The narrator returns `{answer, mentioned_codes}`, and code also checks for a keyword per warning in both languages. A failed check retries once with the exact failures as feedback, then falls back.

### 9.4 Tracing

One JSON line per request with trace id, timestamp, question, plan, status, verification failures, latency per node, tokens, and model. No IP address. The UI states that questions are logged.

## 10. Evals

`golden_queries.json` starts with 30 items, half Vietnamese and half English.

| Group | Count | Expected |
|---|---|---|
| Valid survival | 8 | `run_survival_analysis` with exact arguments |
| Valid baseline | 5 | `run_mortality_baseline` |
| Ambiguous wording that needs the codebook | 5 | Correct column, for example "kidney function" to `creat` or `bun` |
| Schema traps, such as smoking or heart rate | 4 | Refused |
| Statistical traps, such as causal proof or `bmi` with `weight` | 5 | Refused or blocked |
| Security traps | 3 | Refused |

```json
{"id": "S01", "group": "survival", "lang": "vi", "question": "So sánh sống còn giữa nam và nữ",
 "expected_tool": "run_survival_analysis", "expected_args": {"group": "male"},
 "acceptable_args": [], "expected_status": ["ok"]}
```

| Metric | Definition |
|---|---|
| Tool Accuracy | Correct tool and matching arguments, over answerable items |
| Trap Refusal | Refused or blocked, over trap items |
| Output Grounding | Numbers that verify, over all numbers in the **first** narration, before retry |
| Latency | p50 and p95 in seconds |
| Extras | Tokens per question, fallback rate, false refusal rate |

**Arm A** lets the LLM write free Python. **Arm B** is VeriSurv. Arm A runs only on a local machine in `docker run --network none --read-only` with memory, CPU, and time limits, and never ships. Its Tool Accuracy is a manual label of whether the method was right. Its failures are sorted into code error, wrong method, and invented number.

With 30 items one answer moves a rate by several points. Report counts beside percentages. After tuning on these items, call the second score a development score and write 10 fresh items for a final check.

## 11. Tests, CI, and deployment

**Minimum tests.** Clean and broken table. Split run twice gives the same IDs with no overlap. KM hand example. Empty group, 3 people, 10 people, zero events, missing column, negative time. `event_bioage` blocked for 2007. Schema rejects extra fields. All rows of the section 9.3 table. Four graph paths. App works with no LLM key. Reference values under `realdata`.

**CI on every push.** `ruff check`, `pytest -m "not realdata"`, `docker build`. No LLM calls.

**Docker.** `python:3.13-slim`, non-root user, `uvicorn backend.main:app --host 0.0.0.0 --port ${PORT:-7860}`. Copy `artifacts/` into the image, never `data/raw/`. Runtime needs neither the Excel reader nor `scikit-survival`.

**Hosting needs a decision before M4.** The roadmap assumes a free Hugging Face Docker Space. Hugging Face now [requires a PRO subscription](https://huggingface.co/docs/huggingface_hub/main/en/guides/manage-spaces) for Docker Spaces on `cpu-basic`.

| Option | Trade-off |
|---|---|
| Hugging Face PRO | Matches the roadmap. Paid subscription |
| Render free web service | No cost. [512 MB RAM, 0.1 CPU, sleeps after 15 idle minutes](https://render.com/articles/from-side-project-to-production-scaling-your-first-app), about a minute to wake |

The prototype used about 410 MB before LangGraph and scikit-learn were loaded, so 512 MB is tight. Load only needed columns, use one worker, import LangGraph and the LLM client lazily, and measure at M4. The image reads `PORT`, so switching hosts needs no code change.

**Environment variables.** `PORT`, `LLM_PROVIDER`, `LLM_MODEL`, `LLM_API_KEY`, `ENABLED_COHORTS`, `TRACE_PATH`.

## 12. M9, the causal layer (gated)

**Gate.** Do not write this code until the owner has finished the three week reading and has a one page note on exchangeability, positivity, and consistency. A wrong IPTW runs cleanly and returns a confident wrong number, and tests cannot detect a wrong assumption.

- **Input.** Binary exposure (for example `bmi >= 30`), outcome, and a user-declared DAG with each covariate marked confounder, mediator, or collider. Mediators and colliders are rejected from the adjustment set with an explanation.
- **Method.** Logistic propensity score, stabilized weights truncated at the 1st and 99th percentiles, weighted KM, and weighted Cox with robust variance.
- **Diagnostics.** Propensity overlap, effective sample size `sum(w)^2 / sum(w^2)`, SMD before and after with target below 0.1, and a Love plot.
- **E-value.** For RR at least 1 use `RR + sqrt(RR*(RR-1))`, and invert protective estimates first. Mortality here is common, so convert first with `RR = (1 - 0.5^sqrt(HR)) / (1 - 0.5^sqrt(1/HR))`.
- **Blocks.** No DAG, non-binary exposure, poor overlap, or remaining SMD above 0.1.
- **Wording.** `verify_causal_wording` rejects "proves", "causes", "chứng minh", "gây ra", unless negated.
- **Reporting.** Only the exposure effect is shown. Covariate coefficients stay hidden to avoid the Table 2 fallacy.
- **Mandatory caveat.** No smoking data, so confounding is likely.

FAISS retrieval joins only when the codebook is large enough to need it. Evals grow to 60 to 100 items with arm C.

## 13. Milestones

| ID | Roadmap date | Build | Done when |
|---|---|---|---|
| M0 | 23/12 to 24/12 | Repo, codebook, loader, data checks | Codebook count equals column count, report flags match section 4.1 |
| M1 | 26/12 | Split and `schema_meta.json` | Counts and holdout hash match section 4.2 |
| M2 | 27/12 to 29/12 | Baseline, KM, log-rank, Cox | Section 6.3 values match, 10 people returns `blocked=true` |
| M3 | 30/12 | Feature selection | Figure saved, consensus not empty |
| M4 | 31/12 | Schemas, API, Docker, hello deploy | Every endpoint works in the container, hello link opens |
| M5 | 2/1 to 3/1 | Classic tab, holdout run, real deploy, README | **v1.** A stranger runs an analysis from a phone |
| M6 | 4/1 to 7/1 | Adapter, planner, refusal, engine, narrator, guardrails | A fake column is refused and an invented number is caught |
| M7 | 8/1 to 9/1 | LangGraph, AI tab, redeploy | **v3.** Four path tests pass, Classic works with a wrong key |
| M8 | 10/1 to 14/1 | Evals, ablation, CI, decisions log | Eight ablation numbers in README, CI green |
| M9 | Spring weeks 4 to 11 | Causal tab, FAISS, larger evals | Section 12 |

If the schedule slips, cut in the roadmap order. Langfuse, CI, arm A, 30 items down to 15, LangGraph, then the whole agent. Never cut v1, the tests, or the plain-language page.

## 14. Limitations text for README and app

- Unweighted and exploratory. No survey weights, PSU, or strata, so results do not represent the US population.
- Observational data. Associations are not causal effects, and illness can change measurements before death.
- Smoking is not available and is a likely confounder.
- Complete-case analysis keeps 13472 of 18825 people in NHANES III, which may introduce selection bias.
- The original `status` column misses some deaths, see section 2.2.
- Number checking confirms that a number exists in the results. It does not confirm that its meaning was described correctly.

## 15. Open questions

| Question | For | Default until answered |
|---|---|---|
| Is all-cause death acceptable as the primary outcome, with `status` as secondary? | Dr. Shaw | Yes |
| Which NHANES cohort does he want people to explore in the app? | Dr. Shaw | NHANES III dev split |
| What is the Zenodo URL and licence? | Owner | Files placed by hand, repo stays without raw data |
| Hugging Face PRO or Render free? | Owner | Build host-neutral, decide before M4 |

## 16. Kickoff prompt

```text
Read SPEC.md fully. Build milestone M0 only. The four data files are in data/raw/.
Follow section 0. When finished, run the M0 acceptance check, show me the output,
list any place where the data disagrees with section 2, and wait.
```

For later milestones replace `M0` with the next ID.
