# Decisions

One entry for each choice the spec leaves open (SPEC rule 8).

## D001, 2026-12-23, M0: Codebook roles for columns the spec does not classify
- `gender`, `education`, `ethnicity`, `height`, `weight`, `meanbp` and all `ln*` and unit-duplicate
  columns get `role="redundant"`. The spec bans them as features but gives them no role.
- `year`, `wave`, `pregnant`, `phpfast` get `role="design"` (adjustment, filter or survey design).
- `eligstat` gets `role="outcome"`. It belongs to the mortality linkage and is banned as a feature.
- The derived columns `male`, `event_allcause`, `event_bioage`, `followup_months`, `age_group`,
  `bmi_class` get `role="derived"`. `male` is still an allowed feature, as section 2.6 says.

## D002, 2026-12-23, M0: Derived columns live in `ingestion/load_raw.py`
`derive_columns()` sits in the loader so `data_checks.py` (M0) and `prepare_data.py` (M1) share one
implementation of the SPEC 2.4 code.

## D003, 2026-12-23, M0: Check levels
Checks use the levels `ok`, `info`, `warning`, `error`. Only `error` makes `data_checks.py` exit
non-zero. Expected facts (time=0 rows, the 2007 cause-code restriction, redundant pairs that
section 2.5 lists) are `warning` or `info`.

## D004, 2026-12-23, M0: Survey design column detection
`has_survey_weights` matches column names against `^wt|wtmec|wtint|sdmv|psu|strat`, case
insensitive. Body `weight` does not match.

## D005, 2026-12-23, M0: Data checks read NHANES IV
The section 4.1 checks (cause codes per survey year, 4/8/10 rule, section 2 counts) need NHANES IV.
They read only structural counts and print no values. This happens before the split exists.
The NHANES IV cohort is not otherwise explored, plotted or tested on its values.

## D006, 2026-12-23, M0: Explained selected-cause deaths with status 0
A selected-cause death with `status=0` is explained when `wave=0` and `permth_int > 240`
(death after the 240 month cap). This reproduces the 451 count of section 2.2.

## D007, 2026-12-23, M0: Local Python
The machine had Python 3.15 only. Python 3.13.17 was installed through the Windows Python install
manager, and `.venv` uses it, matching section 3.

## D008, 2026-12-23, M1: Parquet files are not committed
The cohort parquet files hold row-level data, and rule 7 bans raw data in git, so
`artifacts/*.parquet` stays gitignored. `split_ids.json` (IDs only) and `schema_meta.json`
(dev summary statistics) are committed. How the Docker image in CI gets the parquet files is
decided at M4.

## D009, 2026-12-23, M1: ALLOWED_COLUMNS
`ALLOWED_COLUMNS` is the 26 features of section 2.6 (including derived `male`) plus the KM-only
grouping columns `age_group` and `bmi_class`. Outcomes and `followup_months` are listed separately.
The only forbidden combination reachable from these columns is `sbp + dbp + pulse`, because
`meanbp`, `weight` and `height` are not allowed at all.

## D010, 2026-12-23, M1: Holdout counts printed once by prepare_data.py
Section 4.2's acceptance table needs the holdout n and event totals, so `prepare_data.py` prints
those three totals. Nothing else about the holdout or NHANES IV is computed. Tests check only the
holdout ID list and its hash, never holdout values.

## D011, 2026-12-23, M1: Parquet keeps a reduced column set
Each parquet file keeps the ID, design, outcome and allowed columns (40 columns). Redundant columns
are dropped, which keeps memory low for the 512 MB host option.

## D012, 2026-12-23, M2: Deterministic row order for the Schoenfeld test
lifelines' `rank` time transform is `cumsum(events)` over rows sorted by duration, so deaths at
tied times get ranks that depend on the input row order. Section 6.3's Schoenfeld p-values are
reproduced exactly in the original file order (0.0006, 0.4898 and 0.3842, 0.5606). The parquet
files keep file order with an explicit `row_order` column, and every analysis sorts by it with a
stable sort first. Shuffled input gives identical results (test `test_row_order_makes_results_deterministic`).

## D013, 2026-12-23, M2: Two extra block reasons
`MISSING_ARGUMENT` (neither group nor covariates for survival) and `UNSUPPORTED_COHORT`
(the baseline on a cohort other than NHANES III) are added to the section 5 list, because rule 5
requires a block rather than an exception for these.

## D014, 2026-12-23, M2: Baseline details
- The label is `event == 1 and followup_months <= horizon`, which gives the section 6.3 count of
  1588 deaths at 120 months.
- Five-fold AUC is the mean and SD over folds. Brier and the ten-bin calibration table use the
  out-of-fold predictions, with deciles of predicted risk. Odds ratios come from a refit on all rows.
- Categorical covariates (`edu`, `race`, `age_group`, `bmi_class`) are one-hot with the lowest level
  dropped. `male` stays 0/1.

## D015, 2026-12-23, M2: Cox details
- When `group` is given and is not already a covariate, it joins the Cox model: as dummies for a
  categorical group, as quantile-group dummies for a numeric one.
- VIF is computed from the inverse correlation matrix of the Cox or logistic design.
- KM at a month beyond a group's follow-up returns empty values plus a non-mandatory
  `BEYOND_FOLLOWUP` warning. Unparseable values become `None` plus `NON_FINITE`.
- KM group labels for categorical columns use the category labels (for example `female`, `male`).

## D016, 2026-12-23, M3: scikit-survival installed without ecos
`scikit-survival==0.28.0` depends on `ecos`, which has no wheel for Python 3.13 on Windows and does not
build. `CoxnetSurvivalAnalysis` does not use `ecos`, so it is installed with `--no-deps` plus `osqp`,
`numexpr`, `joblib`. Runtime never needs scikit-survival.

## D017, 2026-12-23, M3: Feature selection settings and the 3-feature difference
- Univariate Cox: candidate + age, BH over the 21 candidates.
- L1 Cox: features standardized, age and male unpenalized (`penalty_factor` 0), 60 alphas down to
  0.001 of the maximum, five-fold `KFold(shuffle, seed 20261223)`, C-index per fold; the largest
  alpha with mean C-index at least best minus one SE.
- Random forest: 300 trees, `min_samples_leaf=20`, `max_features="sqrt"`, stratified 25% validation,
  permutation importance on validation AUC with 10 repeats. Permutation runs single-process
  because loky workers ran out of memory under OpenBLAS.
- Correlation filter: walks candidates by univariate p, starting from an empty kept set.
- Result: 16 features, which differs from the prototype by `+bun`, `+rbc`, `-totchol`, one more than
  "at most two". The random forest votes change a lot with hyperparameters and scoring (tested:
  sklearn defaults, leaf 5, accuracy scoring), and no standard setting reproduces the prototype.
  The settings were not tuned to match it, because that would fit the method to a target list.
  **Owner to review.**

## D018, 2026-12-23, M4: Parquet in the Docker image
`.dockerignore` keeps the holdout and NHANES IV parquet out of the image. The dev parquet is copied
when present. CI builds the image without parquet files (they are gitignored, D008), so a CI image
answers `/health` with `data_loaded=false`. The deploy image is built from a machine that has
run `make data`.

## D019, 2026-12-23, M4: No local Docker, no deploy yet
Docker is not installed on the build machine, so the image is checked only by CI. The hello deploy is
not done: hosting (Hugging Face PRO or Render) is an open owner decision (SPEC 15) and needs the
owner's account. Measured locally: about 270 MB working set (355 MB private) after one Cox and one
logistic fit, before LangGraph is loaded.

## D020, 2026-12-23, M4: Shared engine entry point and cache
`backend.modeling.run_analysis(args, cohort)` serves both `/analyze` and the agent's `run_engine`.
Results are cached in memory by SHA-256 of cohort plus request JSON, 256 entries, FIFO eviction.
`/analyze?cohort=` accepts only enabled cohorts (403 otherwise).

## D021, 2026-12-23, M5: Holdout not run
`evaluation/evaluate_holdout.py` is built and tested on synthetic data only. It refuses to run without
a `HOLDOUT_FORMULA:` line in this file, and writes `artifacts/holdout.lock` before reading any
holdout row. Choosing the formula is the owner's scientific decision and the run is irreversible,
so the agent did not run it. A suggestion for the owner to accept or change, which is *not* active
because the prefix is missing:
`PROPOSED_FORMULA: age + male + waist + albumin + alp + creat + glucose + uap + lymph + mcv + rdw + wbc + crp + dbp + sbp + hba1c`
(age, sex, and the consensus features that both this run and the prototype selected; `bun` and
`rbc` are left out because only this run selected them).

## D022, 2026-12-23, M6: Number grounding details
- Numbers are compared as absolute values, so "-0.5" and "0.5" are the same number.
- Besides numeric leaves, the check accepts number tokens that appear verbatim in label strings and
  dict keys of `metrics` and `sample_meta` (group labels such as "20 to 39", the months keys of KM), and in
  the result's warning messages. Without this, naming a group label or a requested month would fail.
- p-value fields are keys named `p`, `p_value`, or ending in `_p` or `p_value`.
- "95%" is allowed only when confidence-interval wording (CI, confidence, interval, khoảng, tin cậy,
  KTC) appears within 30 characters.
- Narrator input drops bulky fields (`calibration`, `auc_folds`, `vif`) but never changes a value.

## D023, 2026-12-23, M6: Warning mention check
A `must_mention` warning passes only when its code is in `mentioned_codes` and at least one keyword
for it (English or Vietnamese, `warnings_catalog.WARNINGS`) appears in the answer.

## D024, 2026-12-23, M6: Refusal and guard codes
- `input_guard` adds the reason code `RATE_LIMITED` (10 per minute per client, in memory). Questions
  over 500 characters get `NEEDS_CLARIFICATION`.
- An LLM refusal message is shown after the fixed template only when it contains no digits, because
  refusal text is not number-checked. `UNKNOWN_COLUMN` refusals are generated by code and list the
  real columns.
- Planner LLM failure or a plan that fails the schema gives `NEEDS_CLARIFICATION`.

## D025, 2026-12-23, M6: Gemini adapter
Uses `response_json_schema` from the Pydantic model and validates the reply with Pydantic again.
Temperature 0, dropped automatically if the model rejects it. 30 s timeout, one retry on 429 or 5xx.
It has not been called live: no key or model was configured during the build.

## D026, 2026-12-23, M6: Pipeline before LangGraph
`backend/graph.py` implements every node of SPEC 9.1 as a function on a shared state dict, chained by
`run_pipeline`. M7 replaces only that wiring with a LangGraph `StateGraph`. `/ask` works now when
`LLM_API_KEY` and `LLM_MODEL` are set.

## D027, 2026-12-23, M7: LangGraph wiring
`build_graph()` compiles a `StateGraph` over a `TypedDict` state, with the SPEC 9.1 nodes and
conditional edges: `plan_analysis` goes to END when refused, `run_engine` goes to END when blocked,
`verify_output` goes to END when ok, back to `narrate_answer` once, then to `safe_fallback`. Each node
sets its own status. `input_guard` runs before the graph. LangGraph is imported lazily and the
compiled graph is cached. Measured on Windows with LangGraph and google-genai loaded after one
ask: about 300 MB working set (375 MB private).

## D028, 2026-12-23, M7: Wrong key behaviour
With a wrong key the planner's LLM call fails, so `/ask` returns 200 with `status=refused`,
`reason_code=NEEDS_CLARIFICATION`. `/health`, `/schema`, `/analyze`, `/features` and the Classic tab
do not touch the LLM and keep working. A 400 from Gemini is not retried; 429 and 5xx are retried once.

## D029, 2026-12-23, M8: Eval matching rules
Argument lists (covariates, at_months) are compared as sets. Only the keys listed in
`expected_args` are compared, so an unlisted default (for example `n_groups`) does not count.
`acceptable_args` lists alternatives for ambiguous wording (for example `bun` for kidney function).
Trap items count as refused when `status` is refused or blocked, whatever the reason code.

## D030, 2026-12-23, M8: Oracle adapter
`run_evals.py --adapter oracle` replays the expected plan and writes a narration that quotes only
`n` and `events`. It exercises the real pipeline and data offline and validates the golden set. Its
output is labelled "not a score" and gitignored.

## D031, 2026-12-23, M8: Arm A sandbox
The arm A script runs as `docker run --rm --network none --read-only --memory 1g --memory-swap 1g
--cpus 1 --pids-limit 128 --tmpfs /tmp:size=64m --security-opt no-new-privileges`, with only the dev
parquet mounted read-only and a 120 s timeout. 1 GB rather than 512 MB because lifelines plus
scikit-learn can exceed 512 MB for free-form code. Arm A grounding counts answer numbers that
appear in the script's own output, using the same SPEC 9.3 rules.

## D032, 2026-12-23, M8: Eight ablation numbers not produced
No LLM key or model was configured and Docker is not installed on the build machine, so the
README ablation table says "pending". Producing it: set `LLM_API_KEY` and `LLM_MODEL`, run
`make evals` (arm B); build `evals/arm_a` and run `run_arm_a.py run`, label `labels.csv`, run
`run_arm_a.py score` (arm A).

## D033, 2026-12-23, M8: CI
`.github/workflows/ci.yml` runs `ruff check`, `pytest -m "not realdata"` with no LLM key, and
`docker build`. Tests use synthetic artifacts built by `tests/conftest.py`, so CI needs no data.
Not yet run on GitHub: nothing is committed or pushed. On Linux `scikit-survival` should install
normally; if `ecos` has no wheel there, use the `--no-deps` install of D016.
