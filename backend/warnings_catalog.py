"""Warning codes and block reasons (SPEC section 5)."""

from __future__ import annotations

from backend.schemas import AnalysisResult, Warning_

# code: (must_mention, message template, keywords {lang: [...]}) keywords feed SPEC 9.3.
WARNINGS: dict[str, tuple[bool, str, dict[str, list[str]]]] = {
    "UNWEIGHTED": (
        False,
        "Unweighted analysis without survey weights, PSU or strata. Results are not nationally "
        "representative.",
        {"en": ["unweighted", "not nationally representative"],
         "vi": ["không trọng số", "không đại diện"]},
    ),
    "SMALL_GROUP": (
        True,
        "Groups {groups} have 20 to 49 people, so their estimates are imprecise.",
        {"en": ["small group", "few people", "imprecise"],
         "vi": ["nhóm nhỏ", "ít người", "không chính xác"]},
    ),
    "LOW_EPV": (
        True,
        "Fewer than 10 events per model term, so estimates may be unstable.",
        {"en": ["events per", "few events", "unstable"],
         "vi": ["ít sự kiện", "không ổn định"]},
    ),
    "PH_VIOLATION": (
        True,
        "The proportional hazards test (Schoenfeld) has p below 0.05 for {terms}. With about ten "
        "thousand people, tiny departures give small p-values, so look at how the effect changes "
        "over time, for example in the Kaplan-Meier curves, before drawing conclusions.",
        {"en": ["proportional hazard", "over time", "changes with time"],
         "vi": ["nguy cơ tỷ lệ", "theo thời gian"]},
    ),
    "COMPETING_RISKS": (
        True,
        "The outcome event_bioage treats deaths from other causes as censored. The Cox model then "
        "estimates a cause-specific hazard, and 1 minus Kaplan-Meier overstates absolute risk.",
        {"en": ["competing risk", "other causes", "cause-specific"],
         "vi": ["nguy cơ cạnh tranh", "nguyên nhân khác"]},
    ),
    "COMPETING_RISKS_BASELINE": (
        True,
        "The outcome event_bioage counts people who died of other causes before the horizon as "
        "negatives.",
        {"en": ["competing risk", "other causes"],
         "vi": ["nguy cơ cạnh tranh", "nguyên nhân khác"]},
    ),
    "COLLINEAR": (
        True,
        "Variance inflation factor above 10 for {terms}. Their coefficients may be unstable.",
        {"en": ["collinear", "VIF", "correlated with each other"],
         "vi": ["đa cộng tuyến", "tương quan với nhau"]},
    ),
    "NOT_CONVERGED": (
        True,
        "The model did not converge cleanly. Treat its coefficients with caution.",
        {"en": ["converge"], "vi": ["hội tụ"]},
    ),
    "NON_FINITE": (
        False,
        "Some values could not be computed and are shown as empty: {fields}.",
        {"en": [], "vi": []},
    ),
    "BEYOND_FOLLOWUP": (
        False,
        "Requested months {months} are beyond the follow-up in some groups and are left empty.",
        {"en": [], "vi": []},
    ),
}

BLOCK_REASONS: dict[str, str] = {
    "GROUP_TOO_SMALL": "A group, or the whole sample, has fewer than 20 people.",
    "NO_EVENTS": "There are no events overall or in a compared group.",
    "UNKNOWN_COLUMN": "A column is not in the allowed list.",
    "FORBIDDEN_COMBINATION": "These columns cannot be in one model together.",
    "INVALID_TIME": "Follow-up time is negative.",
    "OUTCOME_NOT_COMPARABLE": "event_bioage cannot be used for survey years 2007 and later.",
    "MISSING_ARGUMENT": "At least one of group or covariates is required.",
    "UNSUPPORTED_COHORT": "This analysis accepts only NHANES III.",
}


def warn(code: str, **fmt) -> Warning_:
    must, template, _ = WARNINGS[code]
    return Warning_(code=code, message=template.format(**fmt), must_mention=must)


def keywords(code: str) -> list[str]:
    kw = WARNINGS.get(code, (False, "", {}))[2]
    return [k for lang in kw.values() for k in lang]


def blocked(reason: str, detail: str = "", sample_meta: dict | None = None) -> AnalysisResult:
    msg = BLOCK_REASONS[reason] + (f" {detail}" if detail else "")
    return AnalysisResult(metrics={}, sample_meta=sample_meta or {}, warnings=[warn("UNWEIGHTED")],
                          plot_payload=None, blocked=True, block_reason=f"{reason}: {msg}")
