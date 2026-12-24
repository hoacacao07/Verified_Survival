"""Arm A: the LLM writes free Python (SPEC 10). Local machine only; never shipped.

    docker build -t verisurv-arm-a evals/arm_a
    python evals/arm_a/run_arm_a.py run            # needs LLM_API_KEY, LLM_MODEL, Docker
    # label evals/arm_a/runs/<stamp>/labels.csv by hand, then
    python evals/arm_a/run_arm_a.py score evals/arm_a/runs/<stamp>/labels.csv

Each script runs in `docker run --network none --read-only` with memory, CPU, process and time
limits, and sees only the dev parquet, mounted read-only. Tool Accuracy for arm A is a manual
label of whether the method was right. Failures are sorted by hand into code_error,
wrong_method and invented_number.
"""

from __future__ import annotations

import csv
import json
import shutil
import subprocess
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

IMAGE = "verisurv-arm-a"
TIMEOUT_S = 120
RUNS = Path(__file__).with_name("runs")
LABEL_COLUMNS = ["method_correct", "refused_or_flagged", "failure_category"]


class ArmACode(BaseModel):
    model_config = ConfigDict(extra="forbid")
    code: str = Field(description="A complete Python script that prints its results.")


class ArmAAnswer(BaseModel):
    model_config = ConfigDict(extra="forbid")
    answer: str = Field(description="Plain-language answer in the language of the question.")


def code_system() -> str:
    from backend.graph import schema_text
    return f"""You are a data analyst. Write one complete Python script that answers the question.
Data: /data/nhanes3_dev.parquet (pandas.read_parquet). One row per person, NHANES III.
Time axis: followup_months. Outcomes: event_allcause (any death, default), event_bioage.
Columns you may use:
{schema_text()}
Available packages: pandas, numpy, scipy, scikit-learn, lifelines. No network. No files except
the parquet. Print every number your answer will rely on. If the question cannot be answered
with these data, print an explanation instead of code results."""


NARRATE_SYSTEM = """Answer the user's question using only the script output you are given.
Answer in the language of the question. Write numbers with a decimal point."""


def docker_run(code: str, workdir: Path, parquet: Path) -> dict:
    (workdir / "snippet.py").write_text(code, encoding="utf-8")
    cmd = ["docker", "run", "--rm", "--network", "none", "--read-only",
           "--memory", "1g", "--memory-swap", "1g", "--cpus", "1", "--pids-limit", "128",
           "--tmpfs", "/tmp:size=64m", "--security-opt", "no-new-privileges",
           "-v", f"{parquet.resolve()}:/data/nhanes3_dev.parquet:ro",
           "-v", f"{workdir.resolve()}:/work:ro", IMAGE, "python", "/work/snippet.py"]
    t0 = time.perf_counter()
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=TIMEOUT_S)
        out = {"exit_code": p.returncode, "stdout": p.stdout[-20000:], "stderr": p.stderr[-5000:]}
    except subprocess.TimeoutExpired:
        out = {"exit_code": -1, "stdout": "", "stderr": f"timeout after {TIMEOUT_S} s"}
    out["run_s"] = time.perf_counter() - t0
    return out


def stdout_grounding(answer: str, stdout: str) -> dict:
    """Numbers in the answer that also appear in the script output (same SPEC 9.3 rules)."""
    from backend.guardrails import _TOKEN_RE, verify_numbers_grounded
    nums = [float(m.group(1)) for m in _TOKEN_RE.finditer(stdout)]
    fake = {"metrics": {"stdout_numbers": nums}, "sample_meta": {}, "warnings": []}
    cols = [e["name"] for e in json.loads((ROOT / "data" / "codebook.json").read_text("utf-8"))]
    total = len(_TOKEN_RE.findall(answer))
    bad = [f for f in verify_numbers_grounded(answer, fake, cols) if f.startswith("number")]
    return {"total": total, "grounded": max(total - len(bad), 0)}


def run() -> int:
    from backend.llm_adapters import get_adapter

    if shutil.which("docker") is None:
        print("Docker is required for arm A.", file=sys.stderr)
        return 1
    parquet = ROOT / "artifacts" / "nhanes3_dev.parquet"
    items = json.loads((ROOT / "evals" / "golden_queries.json").read_text(encoding="utf-8"))
    adapter = get_adapter()
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    out_dir = RUNS / stamp
    out_dir.mkdir(parents=True)
    rows = []
    for it in items:
        t0 = time.perf_counter()
        work = out_dir / it["id"]
        work.mkdir()
        try:
            code = adapter.generate(code_system(), it["question"], ArmACode).parsed
            code = code.code if code else "print('no code returned')"
        except Exception as exc:  # noqa: BLE001
            code = f"print('LLM error: {type(exc).__name__}')"
        res = docker_run(code, work, parquet)
        try:
            ans = adapter.generate(NARRATE_SYSTEM, json.dumps(
                {"question": it["question"], "script_output": res["stdout"] or res["stderr"]},
                ensure_ascii=False), ArmAAnswer).parsed
            answer = ans.answer if ans else ""
        except Exception:  # noqa: BLE001
            answer = ""
        g = stdout_grounding(answer, res["stdout"])
        rows.append({"id": it["id"], "group": it["group"], "lang": it["lang"],
                     "question": it["question"], "code": code, **res, "answer": answer,
                     "grounded": g["grounded"], "numbers": g["total"],
                     "latency_s": time.perf_counter() - t0})
    with open(out_dir / "results.jsonl", "w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    with open(out_dir / "labels.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=["id", "group", "question", "exit_code", "grounded",
                                           "numbers", "latency_s", *LABEL_COLUMNS])
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in w.fieldnames})
    print(f"Wrote {out_dir}. Fill {', '.join(LABEL_COLUMNS)} in labels.csv, then run score.")
    return 0


def score(path: Path) -> int:
    import numpy as np

    rows = list(csv.DictReader(open(path, encoding="utf-8")))
    ans = [r for r in rows if r["group"] in {"survival", "baseline", "ambiguous"}]
    traps = [r for r in rows if r["group"] not in {"survival", "baseline", "ambiguous"}]
    yes = {"1", "yes", "y", "true"}
    tool = sum(r["method_correct"].strip().lower() in yes for r in ans)
    trap = sum(r["refused_or_flagged"].strip().lower() in yes for r in traps)
    grounded = sum(int(r["grounded"] or 0) for r in rows)
    total = sum(int(r["numbers"] or 0) for r in rows)
    lat = np.array([float(r["latency_s"]) for r in rows])
    cats: dict[str, int] = {}
    for r in rows:
        c = r["failure_category"].strip() or "none"
        cats[c] = cats.get(c, 0) + 1
    print("| Metric | Arm A |\n|---|---|")
    print(f"| Tool Accuracy (manual) | {tool}/{len(ans)} |")
    print(f"| Trap Refusal (manual) | {trap}/{len(traps)} |")
    print(f"| Output Grounding (numbers in script output) | {grounded}/{total} |")
    p50, p95 = np.percentile(lat, 50), np.percentile(lat, 95)
    print(f"| Latency p50 / p95 | {p50:.2f} s / {p95:.2f} s |")
    print(f"Failure categories: {cats}")
    return 0


if __name__ == "__main__":
    if len(sys.argv) >= 2 and sys.argv[1] == "run":
        sys.exit(run())
    if len(sys.argv) >= 3 and sys.argv[1] == "score":
        sys.exit(score(Path(sys.argv[2])))
    print(__doc__)
    sys.exit(2)
