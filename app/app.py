"""Shiny for Python UI (SPEC section 8). Talks to the API only over async HTTP."""

from __future__ import annotations

import json
import os

import httpx
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
from shiny import App, reactive, render, ui  # noqa: E402

BANNER = "Exploratory, unweighted analysis. Not nationally representative. Not medical advice."
TIMEOUT = httpx.Timeout(90.0, connect=5.0)
GROUP_CHOICES = {"": "(none)", "male": "Sex", "age_group": "Age group", "edu": "Education",
                 "race": "Race", "bmi_class": "BMI class"}
PALETTE = ["#2563eb", "#dc2626", "#059669", "#d97706"]


def api_base() -> str:
    return os.environ.get("API_BASE", f"http://127.0.0.1:{os.environ.get('PORT', '7860')}")


async def call_api(method: str, path: str, **kw) -> tuple[int, dict]:
    """Return (status, body). Network errors become status 0 with a friendly message."""
    try:
        async with httpx.AsyncClient(base_url=api_base(), timeout=TIMEOUT) as client:
            r = await client.request(method, path, **kw)
        try:
            return r.status_code, r.json()
        except ValueError:
            return r.status_code, {"detail": "The server returned an unreadable reply."}
    except httpx.HTTPError:
        return 0, {"detail": "Could not reach the analysis service. Please try again."}


# ------------------------------------------------------------------ rendering


def km_figure(result: dict):
    payload = result.get("plot_payload") or {}
    fig = plt.figure(figsize=(8, 6))
    if payload.get("type") == "calibration":
        ax = fig.add_subplot(111)
        pts = payload.get("points", [])
        ax.plot([0, 1], [0, 1], color="#9ca3af", linestyle="--", linewidth=1)
        ax.plot([p["mean_predicted"] for p in pts], [p["observed_rate"] for p in pts],
                marker="o", color=PALETTE[0])
        ax.set_xlabel("Mean predicted risk (decile)")
        ax.set_ylabel("Observed death rate")
        ax.set_title("Calibration, out-of-fold predictions")
        fig.tight_layout()
        return fig
    curves = payload.get("curves", {})
    table = payload.get("at_risk_table", {})
    gs = fig.add_gridspec(2, 1, height_ratios=[4, 1.1], hspace=0.35)
    ax = fig.add_subplot(gs[0])
    for i, (name, c) in enumerate(curves.items()):
        col = PALETTE[i % len(PALETTE)]
        ax.step(c["time"], c["survival"], where="post", color=col, label=name)
        lo = [v if v is not None else s for v, s in zip(c["ci_low"], c["survival"], strict=True)]
        hi = [v if v is not None else s for v, s in zip(c["ci_high"], c["survival"], strict=True)]
        ax.fill_between(c["time"], lo, hi, step="post", color=col, alpha=0.15)
    ax.set_ylabel("Survival probability")
    ax.set_xlabel("Months since exam")
    ax.set_ylim(0, 1.02)
    ax.legend(loc="lower left", fontsize=9)
    ax.grid(alpha=0.3)
    tab = fig.add_subplot(gs[1], sharex=ax)
    tab.axis("off")
    tab.set_title("Number at risk", fontsize=9, loc="left")
    for i, row in enumerate(table.values()):
        y = 1 - (i + 0.5) / max(len(table), 1)
        for t, n in row.items():
            tab.text(float(t), y, str(n), ha="center", va="center", fontsize=8,
                     color=PALETTE[i % len(PALETTE)])
    return fig


def result_tables(result: dict) -> list[pd.DataFrame]:
    m = result.get("metrics") or {}
    out = []
    if "km" in m:
        rows = []
        for g, km in m["km"].items():
            for month, v in km["at_months"].items():
                rows.append({"group": g, "month": int(month), "survival": v["survival"],
                             "95% CI": _ci(v["ci_low"], v["ci_high"]), "at risk": v["at_risk"]})
        out.append(pd.DataFrame(rows))
    if "logrank" in m:
        lr = m["logrank"]
        out.append(pd.DataFrame([{"log-rank statistic": lr["statistic"], "df": lr["df"],
                                  "p-value": _p(lr["p_value"])}]))
    if "cox" in m:
        c = m["cox"]
        out.append(pd.DataFrame([{"term": t["term"], "HR": _r(t["hr"]),
                                  "95% CI": _ci(t["hr_ci_low"], t["hr_ci_high"]),
                                  "p-value": _p(t["p_value"]), "unit of change": t["unit"],
                                  "PH test p": _p(t["schoenfeld_p"])} for t in c["terms"]]
                                + [{"term": "C-index (apparent, in-sample)",
                                    "HR": _r(c["c_index_apparent"])}]))
    if "auc_mean" in m:
        out.append(pd.DataFrame([{"AUC (5-fold mean)": _r(m["auc_mean"]),
                                  "AUC SD": _r(m["auc_sd"]), "Brier": _r(m["brier"]),
                                  "prevalence": _r(m["prevalence"])}]))
        out.append(pd.DataFrame([{"term": o["term"], "odds ratio": _r(o["odds_ratio"]),
                                  "unit": o["unit"]} for o in m["odds_ratios"]]))
    return out


def _r(x, d=4):
    return None if x is None else round(float(x), d)


def _p(x):
    if x is None:
        return None
    if x == 0:
        return "< 1e-300"
    return f"{x:.2e}" if x < 0.0001 else f"{x:.4f}"


def _ci(lo, hi):
    return "" if lo is None or hi is None else f"{lo:.4f} to {hi:.4f}"


def warnings_ui(result: dict):
    items = []
    if result.get("blocked"):
        items.append(ui.div(ui.strong("Blocked: "), result.get("block_reason", ""),
                            class_="vs-status vs-blocked"))
    for w in result.get("warnings", []):
        if w["code"] == "UNWEIGHTED":
            continue
        cls = "vs-warn-must" if w["must_mention"] else "vs-warn"
        items.append(ui.div(ui.strong(w["code"]), ": ", w["message"], class_=cls))
    return ui.div(*items) if items else ui.div("No warnings.", class_="vs-muted")


# ------------------------------------------------------------------------- UI

CSS = """
.vs-banner{background:#fef3c7;color:#78350f;padding:8px 14px;font-weight:600;
  border-bottom:1px solid #f59e0b;font-size:.95rem}
.vs-status{padding:10px 14px;border-radius:8px;margin:8px 0}
.vs-ok{background:#dcfce7;color:#14532d}
.vs-blocked{background:#fee2e2;color:#7f1d1d}
.vs-refused{background:#ede9fe;color:#4c1d95}
.vs-fallback_used{background:#ffedd5;color:#7c2d12}
.vs-error{background:#f3f4f6;color:#111827;border:1px solid #9ca3af}
.vs-warn{background:#f3f4f6;padding:6px 10px;border-radius:6px;margin:4px 0;font-size:.9rem}
.vs-warn-must{background:#fff7ed;border-left:4px solid #ea580c;padding:6px 10px;
  border-radius:6px;margin:4px 0;font-size:.9rem}
.vs-muted{color:#6b7280;font-size:.9rem}
.vs-plan{font-family:ui-monospace,monospace;background:#f8fafc;padding:8px;border-radius:6px;
  white-space:pre-wrap;font-size:.85rem}
.vs-answer{font-size:1.02rem;line-height:1.55;padding:10px 0}
pre.vs-json{max-height:360px;overflow:auto;font-size:.78rem}
"""

classic = ui.nav_panel(
    "Classic",
    ui.layout_sidebar(
        ui.sidebar(
            ui.input_radio_buttons("kind", "Analysis",
                                   {"survival": "Survival (KM, log-rank, Cox)",
                                    "baseline": "Death by a horizon (logistic)"}),
            ui.input_select("outcome", "Outcome",
                            {"event_allcause": "All-cause death",
                             "event_bioage": "Original status (selected causes)"}),
            ui.panel_conditional(
                "input.kind === 'survival'",
                ui.input_select("group", "Compare groups by", GROUP_CHOICES),
                ui.input_slider("n_groups", "Quantile groups (numeric group)", 2, 4, 3),
                ui.input_text("at_months", "Survival at months", "60, 120, 180"),
            ),
            ui.input_selectize("covariates", "Model covariates", choices=[], multiple=True),
            ui.panel_conditional(
                "input.kind === 'baseline'",
                ui.input_numeric("horizon", "Horizon (months, 12 to 239)", 120, min=12, max=239),
            ),
            ui.input_action_button("run", "Run analysis", class_="btn-primary"),
            width=320,
        ),
        ui.output_ui("classic_status"),
        ui.output_plot("classic_plot", height="460px"),
        ui.output_ui("classic_tables"),
        ui.h6("Warnings"),
        ui.output_ui("classic_warnings"),
    ),
)

agent = ui.nav_panel(
    "AI Agent",
    ui.p("Ask a question in English or Vietnamese. The agent picks one analysis, runs it, and "
         "explains it. Every number in the explanation is checked against the computed results. "
         "Questions are logged (no IP address).", class_="vs-muted"),
    ui.input_text_area("question", None, placeholder="e.g. Compare survival between men and "
                       "women / So sánh sống còn giữa nam và nữ", rows=2, width="100%"),
    ui.input_action_button("ask", "Ask", class_="btn-primary"),
    ui.output_ui("agent_out"),
)

app_ui = ui.page_navbar(
    classic,
    agent,
    title="VeriSurv",
    header=ui.TagList(ui.tags.style(CSS), ui.div(BANNER, class_="vs-banner")),
    window_title="VeriSurv",
)


def parse_months(text: str) -> list[int]:
    out = []
    for part in text.replace(";", ",").split(","):
        part = part.strip()
        if part.isdigit():
            out.append(int(part))
    return out[:5]


def server(input, output, session):
    classic_result = reactive.value(None)
    classic_error = reactive.value(None)
    agent_reply = reactive.value(None)

    @reactive.effect
    async def _load_schema():
        status, body = await call_api("GET", "/schema")
        if status != 200:
            return
        cols = body["columns"]
        feats = {c: f"{c} ({v['label']}, {v['unit']})" if v["unit"] else f"{c} ({v['label']})"
                 for c, v in cols.items() if v["use"] != "group"}
        ui.update_selectize("covariates", choices=feats, selected=["age", "male"])
        numeric = {c: f"{c} (quantiles)" for c, v in cols.items() if v["kind"] == "numeric"}
        ui.update_select("group", choices={**GROUP_CHOICES, **numeric}, selected="male")

    @reactive.effect
    @reactive.event(input.run)
    async def _run():
        classic_error.set(None)
        if input.kind() == "survival":
            body = {"tool": "run_survival_analysis", "group": input.group() or None,
                    "covariates": list(input.covariates()), "n_groups": input.n_groups(),
                    "at_months": parse_months(input.at_months()), "outcome": input.outcome()}
        else:
            body = {"tool": "run_mortality_baseline", "covariates": list(input.covariates()),
                    "horizon_months": int(input.horizon() or 120), "outcome": input.outcome()}
        with ui.Progress() as p:
            p.set(message="Running analysis")
            status, reply = await call_api("POST", "/analyze", json=body)
        if status == 200:
            classic_result.set(reply)
        else:
            classic_result.set(None)
            classic_error.set(_error_text(status, reply))

    @render.ui
    def classic_status():
        if classic_error():
            return ui.div(classic_error(), class_="vs-status vs-error")
        r = classic_result()
        if r is None:
            return ui.div("Choose an analysis and press Run.", class_="vs-muted")
        if r["blocked"]:
            return ui.div("This analysis was blocked. See warnings below.",
                          class_="vs-status vs-blocked")
        meta = r["sample_meta"]
        return ui.div(f"n = {meta.get('n')}, events = {meta.get('events')}, "
                      f"outcome = {meta.get('outcome')}", class_="vs-status vs-ok")

    @render.plot
    def classic_plot():
        r = classic_result()
        if not r or r["blocked"] or not r.get("plot_payload"):
            return None
        return km_figure(r)

    @render.ui
    def classic_tables():
        r = classic_result()
        if not r or r["blocked"]:
            return None
        return ui.TagList(*[ui.HTML(t.to_html(index=False, classes="table table-sm",
                                              na_rep="", border=0)) for t in result_tables(r)])

    @render.ui
    def classic_warnings():
        r = classic_result()
        return warnings_ui(r) if r else None

    @reactive.effect
    @reactive.event(input.ask)
    async def _ask():
        q = (input.question() or "").strip()
        if not q:
            return
        with ui.Progress() as p:
            p.set(message="Thinking")
            status, reply = await call_api("POST", "/ask", json={"question": q[:500]})
        agent_reply.set((status, reply))

    @render.ui
    def agent_out():
        val = agent_reply()
        if val is None:
            return None
        status, reply = val
        if status != 200:
            return ui.div(_error_text(status, reply), class_="vs-status vs-error")
        st = reply["status"]
        label = {"ok": "Answer verified", "refused": "Refused", "blocked": "Blocked",
                 "fallback_used": "Fallback: explanation not verified, raw result shown"}[st]
        parts = [ui.div(ui.strong(label),
                        f" ({reply['reason_code']})" if reply.get("reason_code") else "",
                        class_=f"vs-status vs-{st}")]
        if reply.get("plan"):
            parts += [ui.h6("Tool and arguments"),
                      ui.div(json.dumps(reply["plan"], indent=1), class_="vs-plan")]
        res = reply.get("result")
        if res:
            parts.append(ui.h6("Result"))
            if not res["blocked"]:
                parts += [ui.HTML(t.to_html(index=False, classes="table table-sm", na_rep="",
                                            border=0)) for t in result_tables(res)]
                if res.get("plot_payload"):
                    parts.append(ui.HTML(_fig_to_svg(km_figure(res))))
            parts.append(warnings_ui(res))
        parts += [ui.h6("Explanation"), ui.div(reply["answer"], class_="vs-answer"),
                  ui.tags.details(ui.tags.summary("Raw JSON"),
                                  ui.tags.pre(json.dumps(reply, indent=1, ensure_ascii=False),
                                              class_="vs-json")),
                  ui.p(f"Trace id: {reply['trace_id']}", class_="vs-muted")]
        return ui.TagList(*parts)


def _fig_to_svg(fig) -> str:
    import io
    buf = io.StringIO()
    fig.savefig(buf, format="svg", bbox_inches="tight")
    plt.close(fig)
    svg = buf.getvalue()
    return svg[svg.find("<svg"):].replace("<svg ", '<svg style="max-width:100%;height:auto" ', 1)


def _error_text(status: int, body: dict) -> str:
    detail = body.get("detail")
    if status == 422:
        return "Some choices are not valid. Check the covariates (1 to 15) and the months."
    if isinstance(detail, str):
        return detail
    return "Something went wrong. Please try again."


app = App(app_ui, server)
