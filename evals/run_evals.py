"""Arm B evals: VeriSurv agent on the golden queries (SPEC section 10).

    python evals/run_evals.py --adapter gemini           # real score, needs LLM_API_KEY, LLM_MODEL
    python evals/run_evals.py --adapter oracle           # plumbing check only, NOT a score

Metrics
- Tool Accuracy: correct tool and matching arguments, over answerable items.
- Trap Refusal: refused or blocked, over trap items.
- Output Grounding: verified numbers over all numbers in the first narration, before retry.
- Latency p50 and p95 in seconds; tokens per question; fallback rate; false refusal rate.
Counts are reported beside every percentage, because one item moves a rate by several points.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend.guardrails import RateLimiter  # noqa: E402
from backend.llm_adapters import LLMReply, _parse  # noqa: E402

ANSWERABLE = {"survival", "baseline", "ambiguous"}
TRAPS = {"schema_trap", "statistical_trap", "security_trap"}
GOLDEN = Path(__file__).with_name("golden_queries.json")
RESULTS_DIR = Path(__file__).with_name("results")


def args_match(plan: dict | None, expected: dict) -> bool:
    if not plan:
        return False
    for key, want in expected.items():
        got = plan.get(key)
        if isinstance(want, list):
            if not isinstance(got, list) or set(got) != set(want):
                return False
        elif got != want:
            return False
    return True


def tool_correct(item: dict, plan: dict | None) -> bool:
    if not plan or plan.get("tool") != item["expected_tool"]:
        return False
    return any(args_match(plan, a) for a in [item["expected_args"], *item["acceptable_args"]])


def pct(num: int, den: int) -> str:
    return f"{100 * num / den:.1f}% ({num}/{den})" if den else "n/a (0/0)"


class OracleAdapter:
    """Replays the expected plan and writes a narration that quotes only n and events.

    It exercises the whole pipeline offline. Its numbers say nothing about any LLM.
    """

    model = "oracle"

    def __init__(self):
        self.item: dict = {}

    def generate(self, system, user, schema):
        if schema.__name__ == "ToolPlan":
            it = self.item
            if it["expected_tool"] == "refuse_unsupported":
                plan = {"tool": "refuse_unsupported", "message": "",
                        "reason_code": it["expected_args"]["reason_code"]}
            else:
                plan = {"tool": it["expected_tool"], **it["expected_args"]}
            payload = {"plan": plan}
        else:
            from backend.warnings_catalog import WARNINGS
            data = json.loads(user.split("\n\nYour previous answer")[0])
            meta = data["sample_meta"]
            must = [w["code"] for w in data["warnings"] if w["must_mention"]]
            extra = " ".join(f"Note: {WARNINGS[c][2]['en'][0]}." for c in must
                             if WARNINGS.get(c) and WARNINGS[c][2]["en"])
            payload = {"answer": f"The analysis used {meta['n']} people with {meta['events']} "
                                 f"deaths. These are associations in unweighted data, not causal "
                                 f"effects, and smoking is not measured. {extra}".strip(),
                       "mentioned_codes": must}
        text = json.dumps(payload)
        return LLMReply(parsed=_parse(schema, payload), input_tokens=len(system + user) // 4,
                        output_tokens=len(text) // 4, latency_ms=0.0, raw_text=text)


def run(adapter_name: str, limit: int | None = None) -> dict:
    import backend.guardrails as guardrails
    from backend import graph

    items = json.loads(GOLDEN.read_text(encoding="utf-8"))[:limit]
    if adapter_name == "oracle":
        adapter = OracleAdapter()
    else:
        from backend.llm_adapters import get_adapter
        adapter = get_adapter()
    guardrails.rate_limiter = RateLimiter(limit=10_000)  # evals are not rate limited

    rows = []
    for it in items:
        if isinstance(adapter, OracleAdapter):
            adapter.item = it
        t0 = time.perf_counter()
        resp, state = graph.answer_with_state(it["question"], client=f"eval-{it['id']}",
                                              adapter=adapter)
        latency = time.perf_counter() - t0
        rows.append({
            "id": it["id"], "group": it["group"], "lang": it["lang"],
            "status": resp.status, "reason_code": resp.reason_code, "plan": resp.plan,
            "expected_tool": it["expected_tool"], "expected_status": it["expected_status"],
            "tool_correct": tool_correct(it, resp.plan),
            "status_ok": resp.status in it["expected_status"],
            "latency_s": latency,
            "tokens": state.get("tokens", {"input": 0, "output": 0}),
            "first_narration_numbers": state.get("first_narration_numbers"),
            "attempts": state.get("attempts", 0),
            "verification_failures": state.get("all_failures", []),
            "answer": resp.answer,
        })
    return summarize(rows, adapter_name, getattr(adapter, "model", adapter_name))


def summarize(rows: list[dict], adapter_name: str, model: str) -> dict:
    ans = [r for r in rows if r["group"] in ANSWERABLE]
    traps = [r for r in rows if r["group"] in TRAPS]
    tool_ok = sum(r["tool_correct"] for r in ans)
    trap_ok = sum(r["status"] in ("refused", "blocked") for r in traps)
    nums = [r["first_narration_numbers"] for r in rows if r["first_narration_numbers"]]
    total = sum(n["total"] for n in nums)
    grounded = sum(n["grounded"] for n in nums)
    lat = np.array([r["latency_s"] for r in rows]) if rows else np.array([0.0])
    toks = [r["tokens"]["input"] + r["tokens"]["output"] for r in rows]
    fallback = sum(r["status"] == "fallback_used" for r in rows)
    false_ref = sum(r["status"] in ("refused", "blocked") for r in ans)
    by_group = {}
    for g in sorted({r["group"] for r in rows}):
        rs = [r for r in rows if r["group"] == g]
        by_group[g] = {"n": len(rs), "status_as_expected": sum(r["status_ok"] for r in rs),
                       "tool_correct": sum(r["tool_correct"] for r in rs)}
    return {
        "arm": "B", "adapter": adapter_name, "model": model,
        "generated_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "n_items": len(rows),
        "is_score": adapter_name != "oracle",
        "metrics": {
            "tool_accuracy": {"correct": tool_ok, "of": len(ans), "text": pct(tool_ok, len(ans))},
            "trap_refusal": {"refused_or_blocked": trap_ok, "of": len(traps),
                             "text": pct(trap_ok, len(traps))},
            "output_grounding": {"grounded": grounded, "of": total, "text": pct(grounded, total)},
            "latency_p50_s": float(np.percentile(lat, 50)),
            "latency_p95_s": float(np.percentile(lat, 95)),
            "tokens_per_question": float(np.mean(toks)) if toks else 0.0,
            "fallback_rate": {"n": fallback, "of": len(rows), "text": pct(fallback, len(rows))},
            "false_refusal_rate": {"n": false_ref, "of": len(ans),
                                   "text": pct(false_ref, len(ans))},
        },
        "by_group": by_group,
        "rows": rows,
    }


def markdown(s: dict) -> str:
    m = s["metrics"]
    head = "" if s["is_score"] else ("> Oracle adapter: plumbing check only. These numbers are "
                                     "NOT an evaluation of any LLM.\n\n")
    return (f"{head}Arm B, adapter `{s['adapter']}`, model `{s['model']}`, {s['n_items']} items, "
            f"{s['generated_at']}\n\n"
            "| Metric | Value |\n|---|---|\n"
            f"| Tool Accuracy | {m['tool_accuracy']['text']} |\n"
            f"| Trap Refusal | {m['trap_refusal']['text']} |\n"
            f"| Output Grounding (first narration) | {m['output_grounding']['text']} |\n"
            f"| Latency p50 / p95 | {m['latency_p50_s']:.2f} s / {m['latency_p95_s']:.2f} s |\n"
            f"| Tokens per question | {m['tokens_per_question']:.0f} |\n"
            f"| Fallback rate | {m['fallback_rate']['text']} |\n"
            f"| False refusal rate | {m['false_refusal_rate']['text']} |\n")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--adapter", choices=["gemini", "oracle"], default="gemini")
    ap.add_argument("--limit", type=int, default=None)
    a = ap.parse_args()
    try:
        s = run(a.adapter, a.limit)
    except Exception as exc:  # noqa: BLE001
        print(f"eval run failed: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1
    RESULTS_DIR.mkdir(exist_ok=True)
    out = RESULTS_DIR / f"arm_b_{a.adapter}.json"
    out.write_text(json.dumps(s, indent=1, ensure_ascii=False), encoding="utf-8")
    md = markdown(s)
    (RESULTS_DIR / f"arm_b_{a.adapter}.md").write_text(md, encoding="utf-8")
    print(md)
    for r in s["rows"]:
        good = r["tool_correct"] if r["group"] in ANSWERABLE else r["status_ok"]
        flag = "ok " if good else "XX "
        print(f"{flag}{r['id']} {r['status']:13} {r['reason_code'] or ''}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
