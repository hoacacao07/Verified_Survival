# Results

All numbers below come from code in this repository. Development results are on `nhanes3_dev`
(10734 people, 3253 all-cause deaths). The holdout and NHANES IV sections are appended once by
`evaluation/evaluate_holdout.py` and never edited.

## Development reference checks (SPEC 6.3)

All checks pass within tolerance 0.001 (AUC 0.002). `tests/test_modeling.py::test_reference_values`.

| Check | `event_allcause` | `event_bioage` |
|---|---|---|
| KM men at 60, 120, 239 months | 0.9188, 0.8256, 0.6538 | 0.9435, 0.8768, 0.7594 |
| KM women at 60, 120, 239 months | 0.9525, 0.8759, 0.7380 | 0.9668, 0.9126, 0.8238 |
| Log-rank statistic by sex | 96.8545 | 66.8332 |
| Cox `age + male`, HR age | 1.0849 | 1.0913 |
| Cox `age + male`, HR male (95% CI) | 1.5418 (1.4387, 1.6523) | 1.5730 (1.4432, 1.7144) |
| Cox `age + male`, C-index (apparent) | 0.8326 | 0.8547 |
| Schoenfeld p for age, male | 0.0006, 0.4898 | 0.3842, 0.5606 |

Logistic `age + male` five-fold AUC: 0.8586 at 120 months (1588 deaths), 0.8810 at 239 months.

## Feature selection (SPEC 6.4)

Consensus (at least 3 of 4 votes), 16 features:
`waist albumin alp bun creat glucose uap lymph mcv rbc rdw wbc crp dbp sbp hba1c`.
This differs from the prototype list by three features (`+bun`, `+rbc`, `-totchol`), one more than
the spec expects; see DECISIONS D017. The list ranks association with death, not cause.

## Holdout and external evaluation

Not run yet. It waits for the owner to write `HOLDOUT_FORMULA:` in DECISIONS.md.
