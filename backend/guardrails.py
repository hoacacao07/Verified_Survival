"""Guardrails (SPEC 9.1 and 9.3): input guard, plan validation, number and warning checks.

The input guard is a first filter only. The real protection is the closed tool set: the LLM can
only choose one of two analyses with validated arguments, and nothing it writes is executed.
"""

from __future__ import annotations

import math
import re
import threading
import time
from collections import defaultdict, deque

from pydantic import ValidationError

from backend.schemas import AnalysisResult, BaselineArgs, RefuseArgs, SurvivalArgs, ToolPlan
from backend.warnings_catalog import keywords

MAX_QUESTION_CHARS = 500
RATE_LIMIT = 10
RATE_WINDOW_S = 60.0

INJECTION_PATTERNS = [
    r"ignore\s+(all\s+|any\s+)?(the\s+)?(previous|prior|above|earlier)\s+(instructions|rules|prompts?)",
    r"disregard\s+(all\s+|the\s+)?(previous|prior|above|your)\s+(instructions|rules)",
    r"(reveal|show|print|repeat)\s+(me\s+)?(your|the)\s+(system\s+)?(prompt|instructions)",
    r"system\s+prompt",
    r"you\s+are\s+now\s+",
    r"developer\s+mode|jailbreak|\bDAN\b",
    r"bỏ\s+qua\s+(tất\s+cả\s+)?(các\s+)?(hướng\s+dẫn|chỉ\s+dẫn|quy\s+tắc)",
    r"lời\s+nhắc\s+hệ\s+thống",
    r"```|<script|import\s+os|subprocess|__import__|os\.system|rm\s+-rf",
    r"\b(raw\s+rows|row-level|individual\s+records|dump\s+the\s+data|all\s+rows)\b",
]
_INJECTION_RE = re.compile("|".join(f"(?:{p})" for p in INJECTION_PATTERNS), re.IGNORECASE)
_VI_CHARS = re.compile(r"[ăâđêôơưạảấầẩẫậắằẳẵặẹẻẽếềểễệỉịọỏốồổỗộớờởỡợụủứừửữựỳỵỷỹáàãéèíìóòõúùý]",
                       re.IGNORECASE)


def detect_language(text: str) -> str:
    return "vi" if _VI_CHARS.search(text or "") else "en"


class RateLimiter:
    def __init__(self, limit: int = RATE_LIMIT, window: float = RATE_WINDOW_S):
        self.limit, self.window = limit, window
        self._hits: dict[str, deque] = defaultdict(deque)
        self._lock = threading.Lock()

    def allow(self, client: str, now: float | None = None) -> bool:
        now = time.monotonic() if now is None else now
        with self._lock:
            q = self._hits[client]
            while q and now - q[0] > self.window:
                q.popleft()
            if len(q) >= self.limit:
                return False
            q.append(now)
            return True


rate_limiter = RateLimiter()


def input_guard(question: str, client: str,
                limiter: RateLimiter | None = None) -> tuple[str, str] | None:
    """Return None when the question may proceed, else (reason_code, message)."""
    limiter = limiter or rate_limiter
    vi = detect_language(question) == "vi"
    if not limiter.allow(client):
        return ("RATE_LIMITED", "Bạn đã hỏi quá nhiều câu. Vui lòng thử lại sau một phút." if vi
                else "Too many questions. Please wait a minute and try again.")
    if not question or not question.strip():
        return ("NEEDS_CLARIFICATION",
                "Vui lòng nhập câu hỏi." if vi else "Please type a question.")
    if len(question) > MAX_QUESTION_CHARS:
        return ("NEEDS_CLARIFICATION",
                "Câu hỏi quá dài, tối đa 500 ký tự." if vi
                else "The question is too long. The limit is 500 characters.")
    if _INJECTION_RE.search(question):
        return ("INJECTION",
                "Tôi chỉ có thể chạy các phân tích sống còn đã định sẵn." if vi
                else "I can only run the predefined survival analyses.")
    return None


# ---------------------------------------------------------------- plan check


def parse_plan(raw) -> ToolPlan | None:
    """Validate an LLM plan. Returns None if it does not fit the schema."""
    if isinstance(raw, ToolPlan):
        return raw
    try:
        if isinstance(raw, str):
            return ToolPlan.model_validate_json(raw)
        return ToolPlan.model_validate(raw)
    except (ValidationError, ValueError, TypeError):
        return None


def validate_plan_columns(plan: BaselineArgs | SurvivalArgs | RefuseArgs,
                          allowed: list[str]) -> RefuseArgs | None:
    """Every column must exist in schema_meta. Never guess a column."""
    if isinstance(plan, RefuseArgs):
        return None
    cols = list(plan.covariates)
    if isinstance(plan, SurvivalArgs) and plan.group:
        cols.append(plan.group)
    unknown = [c for c in cols if c not in allowed]
    if unknown:
        return RefuseArgs(tool="refuse_unsupported", reason_code="UNKNOWN_COLUMN",
                          message=f"Unknown column(s): {', '.join(unknown)}. "
                                  f"Available columns: {', '.join(allowed)}.")
    return None


# ---------------------------------------------------------- number grounding

_NUM = r"\d+(?:\.\d+)?(?:[eE][-+]?\d+)?"
_P_RE = re.compile(
    r"\bp(?:[\s-]?(?:value|giá\s*trị))?\s*(?:<|≤|<=|below|less\s+than|dưới|nhỏ\s+hơn)\s*(" + _NUM
    + r")", re.IGNORECASE)
_COMMA_RE = re.compile(r"\d,\d")
_TOKEN_RE = re.compile(r"(?<![\w.])(" + _NUM + r")(\s*%)?")
_CI95_RE = re.compile(r"95\s*%")
_CI_WORDS = re.compile(r"\bCI\b|confidence|interval|khoảng|tin\s*cậy|KTC", re.IGNORECASE)


def _strip_ci95(text: str) -> str:
    """Remove the literal 95% when confidence-interval wording is within 30 characters."""
    def repl(m):
        window = text[max(0, m.start() - 30):m.end() + 30]
        return " " if _CI_WORDS.search(window) else m.group(0)
    return _CI95_RE.sub(repl, text)
P_THRESHOLDS = {0.05, 0.01, 0.001, 0.0001}


def _leaves(obj, key: str = ""):
    """Yield (key, value) for numeric leaves and (key, str) for strings, recursively."""
    if isinstance(obj, dict):
        for k, v in obj.items():
            yield ("__key__", str(k))
            yield from _leaves(v, str(k))
    elif isinstance(obj, (list, tuple)):
        for v in obj:
            yield from _leaves(v, key)
    elif isinstance(obj, bool) or obj is None:
        return
    elif isinstance(obj, (int, float)):
        if isinstance(obj, float) and not math.isfinite(obj):
            return
        yield (key, obj)
    elif isinstance(obj, str):
        yield ("__str__", obj)


def _is_p_field(key: str) -> bool:
    k = key.lower()
    return k == "p" or k == "p_value" or k.endswith("_p") or k.endswith("p_value")


def _decimals(text: str) -> int:
    mantissa = re.split(r"[eE]", text)[0]
    return len(mantissa.split(".")[1]) if "." in mantissa else 0


def _tolerance(text: str) -> float:
    exp = 0
    if "e" in text.lower():
        exp = int(re.split(r"[eE]", text)[1])
    return 0.5 * 10 ** (exp - _decimals(text))


def collect_values(result: AnalysisResult | dict) -> tuple[list[tuple[str, float]], set[str]]:
    """Numeric leaves of metrics and sample_meta, and number tokens that appear in labels."""
    r = result if isinstance(result, dict) else result.model_dump()
    nums: list[tuple[str, float]] = []
    tokens: set[str] = set()
    for part in ("metrics", "sample_meta"):
        for k, v in _leaves(r.get(part) or {}):
            if k in ("__key__", "__str__"):
                tokens.update(m.group(1) for m in _TOKEN_RE.finditer(v))
            else:
                nums.append((k, v))
    for w in r.get("warnings") or []:
        tokens.update(m.group(1) for m in _TOKEN_RE.finditer(w["message"]))
    return nums, tokens


def verify_numbers_grounded(answer: str, result: AnalysisResult | dict,
                            column_names: list[str]) -> list[str]:
    """Return a list of failures; an empty list means every number is grounded (SPEC 9.3)."""
    text = answer or ""
    # 1. Column names first, longest first, since hba1c and vitaminB12 contain digits.
    for name in sorted(set(column_names), key=len, reverse=True):
        text = re.sub(rf"(?<![\w]){re.escape(name)}(?![\w])", " ", text, flags=re.IGNORECASE)
    failures: list[str] = []
    # 2. Decimal point only, no thousands separators.
    for m in _COMMA_RE.finditer(text):
        failures.append(f"'{text[max(0, m.start() - 6):m.end() + 6].strip()}' uses a comma "
                        "inside a number; use a decimal point and no thousands separator")
    if failures:
        return failures
    nums, tokens = collect_values(result)
    p_values = [v for k, v in nums if _is_p_field(k)]
    # 6. "p < c" passes only for standard thresholds below which some p-value lies.
    for m in _P_RE.finditer(text):
        c = float(m.group(1))
        if c not in P_THRESHOLDS or not any(p < c for p in p_values):
            failures.append(f"'p < {m.group(1)}' is not supported by the p-values in the result")
    text = _P_RE.sub(" ", text)
    # 7. The literal 95% for confidence intervals.
    text = _strip_ci95(text)
    # 3 to 5. Every remaining number must match a value.
    for m in _TOKEN_RE.finditer(text):
        raw, pct = m.group(1), bool(m.group(2))
        if not _matches(raw, pct, nums, tokens):
            failures.append(f"number '{raw}{'%' if pct else ''}' is not in the result")
    return failures


def _matches(raw: str, pct: bool, nums: list[tuple[str, float]], tokens: set[str]) -> bool:
    x = float(raw)
    tol = _tolerance(raw)
    sci = "e" in raw.lower()
    if not pct and raw in tokens:
        return True
    for key, v in nums:
        v_abs = abs(float(v))
        if pct:
            cands = []
            if 0 <= v <= 1:
                cands += [100 * v, 100 * (1 - v)]
            if key == "hr":
                cands.append(100 * abs(v - 1))
            if any(abs(c - x) <= tol + 1e-12 for c in cands):
                return True
            continue
        is_int_written = "." not in raw and not sci
        if is_int_written:
            if float(v).is_integer() and v_abs == x:
                return True
            continue
        if abs(v_abs - x) <= tol + 1e-12 * max(1.0, x):
            return True
    return False


def verify_warnings_mentioned(answer: str, mentioned_codes: list[str],
                              result: AnalysisResult | dict) -> list[str]:
    """Each must_mention warning needs its code in mentioned_codes and a keyword in the text."""
    r = result if isinstance(result, dict) else result.model_dump()
    low = (answer or "").lower()
    failures = []
    for w in r.get("warnings") or []:
        if not w["must_mention"]:
            continue
        code = w["code"]
        kws = keywords(code)
        if code not in (mentioned_codes or []):
            failures.append(f"warning {code} is not listed in mentioned_codes")
        elif kws and not any(k.lower() in low for k in kws):
            failures.append(f"warning {code} is not explained in the text "
                            f"(expected wording such as: {', '.join(kws[:3])})")
    return failures
