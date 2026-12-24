# Data

The four source files are placed by hand in `data/raw/`, which git ignores. The loader
(`ingestion/load_raw.py`) checks each file's SHA-256 before reading it.

| File | Rows | Cols | SHA-256 |
|---|---|---|---|
| `NHANES3.xlsx` | 18825 | 89 | `65e406536dac81352f8a71f810908ad7451b386954acaa14d9c8358c50c074e7` |
| `NHANES4.xlsx` | 55081 | 89 | `722cce494f45421b1ac5d3783f18a2440963e5ad760d05c6e5ec9782a2109645` |
| `NHANES3_age_complete_cases.xls` | 13472 | 50 | `d3d72c1c9974960555b8db7332b6a46fbe5ef31234d332b66bcd8159c7dbe72f` |
| `NHANES4_age_complete_cases.xls` | 25250 | 50 | `82bb1706d394600439a98ed30cd6b971d396ce98c67876533d010727e5a0a62e` |

## Source

The layout matches the datasets shipped with the BioAge R package (`kdm0`, `phenoage0`).

- Zenodo URL: **TODO, ask the owner** (SPEC section 15)
- Licence: **TODO, ask the owner**

## Codebook

`codebook.json` has one entry for each of the 50 complete-case columns, `ucod_leading`, and
the six derived columns (`male`, `event_allcause`, `event_bioage`, `followup_months`,
`age_group`, `bmi_class`), 57 entries in all. See SPEC sections 2.5 and 2.6 for the column traps.
