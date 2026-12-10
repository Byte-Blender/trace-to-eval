"""Build a self-contained HTML report for demos.

Reads the real artifacts (suites, runs, baseline, cases) and renders one
standalone file with embedded CSS - no server, no external assets.

Usage:
    python -m scripts.build_report [--out docs/report.html]
"""

from __future__ import annotations

import argparse
import html
from datetime import datetime
from pathlib import Path

from agent.config import ROOT_DIR, AgentConfig
from evals.runner import load_baseline, load_cases, read_case_results
from scripts.plot_versions import latest_per_version

GATE_PP = 5.0  # percentage points below baseline


# ------------------------------------------------------------------ helpers


def esc(value: object) -> str:
    return html.escape(str(value), quote=True)


def pct(value: float | None) -> str:
    return "n/a" if value is None else f"{value * 100:.1f}%"


def pill(ok: bool, yes: str = "PASS", no: str = "FAIL") -> str:
    return f'<span class="pill {"good" if ok else "bad"}">{yes if ok else no}</span>'


def fmt_rows(rows: list | None, limit: int = 8) -> str:
    if rows is None:
        return "(no rows)"
    shown = rows[:limit]
    text = "\n".join(repr(row) for row in shown)
    if len(rows) > limit:
        text += f"\n... {len(rows) - limit} more"
    return text or "(empty)"


# ------------------------------------------------------------------ sections


def render_hero(baseline: dict, latest: dict[str, dict]) -> str:
    model = AgentConfig().model
    best = latest.get("v3") or next(iter(latest.values()), {})
    bad = latest.get("vbad")
    cases = len(best.get("cases", []))
    repeats = best.get("repeats", "?")
    blocked = ""
    if bad and baseline.get("overall_pass_rate") is not None:
        required = baseline["overall_pass_rate"] - GATE_PP / 100
        if bad["overall_pass_rate"] < required:
            blocked = (
                f'<div class="kpi bad"><div class="kpi-value">{pct(bad["overall_pass_rate"])}</div>'
                f'<div class="kpi-label">bad prompt - blocked</div></div>'
            )
    return f"""
    <header class="hero">
      <div class="hero-top">
        <span class="eyebrow">LLM agent quality loop</span>
        <span class="meta">{esc(model)} &middot; {cases} cases &times; {repeats} runs</span>
      </div>
      <h1>Trace <span class="arrow">&rarr;</span> Eval <span class="arrow">&rarr;</span> Gate</h1>
      <p class="pitch">Instrumented an LLM text-to-SQL agent with OpenTelemetry, turned real
      failures into regression tests, and gated prompt changes in CI on pass-rate thresholds.</p>
      <div class="kpis">
        <div class="kpi"><div class="kpi-value">{pct(baseline.get("overall_pass_rate"))}</div>
          <div class="kpi-label">baseline ({esc(baseline.get("prompt_version"))})</div></div>
        <div class="kpi"><div class="kpi-value">{cases}</div>
          <div class="kpi-label">eval cases</div></div>
        <div class="kpi"><div class="kpi-value">{sum(1 for c in best.get("cases", []) if c.get("passed"))}</div>
          <div class="kpi-label">cases passing</div></div>
        {blocked}
      </div>
      <div class="flow">
        <div class="flow-step"><b>1. Trace</b><span>every run emits OTel spans</span></div>
        <div class="flow-arrow">&rarr;</div>
        <div class="flow-step"><b>2. Capture</b><span>failures become test cases</span></div>
        <div class="flow-arrow">&rarr;</div>
        <div class="flow-step"><b>3. Evaluate</b><span>deterministic graders + judge</span></div>
        <div class="flow-arrow">&rarr;</div>
        <div class="flow-step"><b>4. Gate</b><span>CI blocks regressions</span></div>
      </div>
    </header>
    """


def render_versions(latest: dict[str, dict], baseline: dict) -> str:
    from scripts.plot_versions import _version_key

    versions = sorted(latest, key=_version_key)
    required = (baseline.get("overall_pass_rate") or 0) - GATE_PP / 100
    rows = []
    for version in versions:
        data = latest[version]
        rate = data["overall_pass_rate"]
        is_baseline = version == baseline.get("prompt_version")
        color = "good" if is_baseline else ("bad" if rate < required else "info")
        note = "baseline" if is_baseline else ("below gate" if rate < required else "")
        rows.append(
            f"""
            <div class="bar-row">
              <div class="bar-label">{esc(version)}
                {f'<span class="tag">{note}</span>' if note else ''}</div>
              <div class="bar-track"><div class="bar-fill {color}" style="width:{rate * 100:.1f}%"></div></div>
              <div class="bar-value">{pct(rate)}</div>
              <div class="bar-meta">{len(data.get("cases", []))} cases &times; {data.get("repeats", "?")} runs</div>
            </div>"""
        )
    return f"""
    <section class="card">
      <h2>Prompt versions</h2>
      <p class="sub">Same harness, same cases, one prompt at a time. The gate requires
      {pct(required)} (baseline &minus; {GATE_PP:g}pp).</p>
      <div class="bars">{"".join(rows)}</div>
    </section>
    """


def render_groups(results: list) -> str:
    groups: dict[str, list] = {}
    for result in results:
        groups.setdefault(result.group, []).append(result)
    rows = []
    for group, items in sorted(groups.items()):
        passed = sum(1 for item in items if item.passed)
        rate = passed / len(items)
        rows.append(
            f"""
            <div class="group">
              <div class="group-name">{esc(group)}</div>
              <div class="bar-track"><div class="bar-fill info" style="width:{rate * 100:.1f}%"></div></div>
              <div class="group-value">{passed}/{len(items)}</div>
            </div>"""
        )
    return f"""
    <section class="card">
      <h2>Pass rate by case group</h2>
      <p class="sub">Heldout cases are never tuned against - they exist to catch overfitting.</p>
      {"".join(rows)}
    </section>
    """


def _failing_run(result) -> dict | None:
    for run in result.runs:
        if not run["passed"]:
            return run
    return None


def render_cases(cases: list, results: list) -> str:
    by_id = {result.id: result for result in results}
    rows = []
    for case in cases:
        result = by_id.get(case.id)
        if result is None:
            status = '<span class="pill muted">not run</span>'
            rate = "&ndash;"
            detail = ""
        else:
            status = pill(result.passed)
            rate = pct(result.pass_rate)
            detail = ""
            failed = _failing_run(result)
            if failed is not None:
                output = failed["output"]
                failed_checks = "".join(
                    f'<li><b>{esc(g["name"])}</b>: {esc(g["detail"])}</li>'
                    for g in failed["grades"]
                    if not g["passed"]
                )
                detail = f"""
                <details>
                  <summary>inspect failing run</summary>
                  <div class="detail">
                    <div class="kv"><span>SQL returned</span><pre>{esc(output.get("final_sql") or "(none)")}</pre></div>
                    <div class="grid2">
                      <div><h4>Expected rows</h4><pre>{esc(fmt_rows(case.expected_rows))}</pre></div>
                      <div><h4>Returned rows</h4><pre>{esc(fmt_rows(output.get("rows")))}</pre></div>
                    </div>
                    <div class="kv"><span>Failed checks</span><ul class="checks">{failed_checks}</ul></div>
                    <div class="kv"><span>Trace</span><code>{esc(output.get("trace_id"))}</code></div>
                  </div>
                </details>"""
        rows.append(
            f"""
            <tr class="{'' if result is None or result.passed else 'row-fail'}">
              <td><code>{esc(case.id)}</code></td>
              <td><span class="tag">{esc(case.group)}</span></td>
              <td class="question">{esc(case.question)}{detail}</td>
              <td class="num">{rate}</td>
              <td>{status}</td>
            </tr>"""
        )
    return f"""
    <section class="card">
      <h2>Case explorer</h2>
      <p class="sub">Every case, with the failing run expandable - SQL, expected vs returned rows,
      failed checks and the trace id.</p>
      <div class="table-wrap">
        <table>
          <thead><tr><th>Case</th><th>Group</th><th>Question</th><th>Pass rate</th><th>Status</th></tr></thead>
          <tbody>{"".join(rows)}</tbody>
        </table>
      </div>
    </section>
    """


def render_promoted(cases: list) -> str:
    failures = [case for case in cases if case.group == "failure"]
    if not failures:
        return ""
    cards = []
    for case in failures:
        cards.append(
            f"""
            <div class="promoted">
              <div class="promoted-head"><code>{esc(case.id)}</code>
                {''.join(f'<span class="tag">{esc(tag)}</span>' for tag in case.tags)}</div>
              <p>{esc(case.question)}</p>
              <pre>{esc(case.expected_sql or "")}</pre>
              <div class="muted small">expected rows: {esc(fmt_rows(case.expected_rows, limit=3))}</div>
              <div class="muted small">source trace: <code>{esc(case.source_trace_id or "n/a")}</code></div>
            </div>"""
        )
    return f"""
    <section class="card">
      <h2>Promoted from real failures</h2>
      <p class="sub">These cases came from failed traces, not hand-written questions:
      failure &rarr; trace &rarr; promoted case &rarr; regression test.</p>
      {"".join(cards)}
    </section>
    """


def render_footer() -> str:
    return f"""
    <footer>
      <div>Reproduce: <code>python -m evals.runner --prompt-version v3 --repeats 3</code>
      then <code>pytest evals/test_overall.py</code></div>
      <div class="muted small">Generated {datetime.now().strftime("%Y-%m-%d %H:%M")} from
      evals/results and evals/baseline.json.</div>
    </footer>
    """


# ------------------------------------------------------------------ page

CSS = """
:root {
  --bg: #0d1117; --panel: #161b22; --panel2: #1f2630; --border: #30363d;
  --text: #e6edf3; --muted: #8b949e;
  --green: #3fb950; --red: #f85149; --blue: #58a6ff; --amber: #d29922;
}
* { box-sizing: border-box; }
body {
  margin: 0; background: var(--bg); color: var(--text);
  font: 15px/1.55 -apple-system, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
}
.wrap { max-width: 1080px; margin: 0 auto; padding: 40px 24px 64px; }
.hero { padding: 8px 0 28px; border-bottom: 1px solid var(--border); margin-bottom: 28px; }
.hero-top { display: flex; justify-content: space-between; align-items: center; gap: 12px; }
.eyebrow { text-transform: uppercase; letter-spacing: .12em; font-size: 12px; color: var(--blue); font-weight: 600; }
.meta { color: var(--muted); font-size: 13px; }
h1 { font-size: 46px; margin: 14px 0 8px; letter-spacing: -0.02em; }
h1 .arrow { color: var(--blue); }
.pitch { color: var(--muted); max-width: 720px; margin: 0 0 26px; font-size: 16px; }
.kpis { display: flex; flex-wrap: wrap; gap: 12px; }
.kpi { background: var(--panel); border: 1px solid var(--border); border-radius: 12px; padding: 14px 20px; min-width: 150px; }
.kpi-value { font-size: 28px; font-weight: 700; letter-spacing: -0.02em; }
.kpi-label { color: var(--muted); font-size: 12px; text-transform: uppercase; letter-spacing: .06em; }
.kpi.bad { border-color: rgba(248,81,73,.5); }
.kpi.bad .kpi-value { color: var(--red); }
.kpi.good .kpi-value { color: var(--green); }
.flow { display: flex; flex-wrap: wrap; gap: 10px; align-items: stretch; margin-top: 24px; }
.flow-step { background: var(--panel); border: 1px solid var(--border); border-radius: 10px; padding: 10px 14px; font-size: 13px; }
.flow-step b { display: block; font-size: 14px; }
.flow-step span { color: var(--muted); }
.flow-arrow { align-self: center; color: var(--blue); font-size: 18px; }
.card { background: var(--panel); border: 1px solid var(--border); border-radius: 14px; padding: 24px; margin-bottom: 20px; }
h2 { margin: 0 0 4px; font-size: 20px; }
.sub { color: var(--muted); margin: 0 0 20px; font-size: 14px; }
.bars { display: flex; flex-direction: column; gap: 14px; }
.bar-row { display: grid; grid-template-columns: 110px 1fr 70px 150px; align-items: center; gap: 12px; }
.bar-label { font-weight: 600; }
.bar-track { background: var(--panel2); border-radius: 999px; height: 12px; overflow: hidden; }
.bar-fill { height: 100%; border-radius: 999px; }
.bar-fill.good { background: var(--green); }
.bar-fill.bad { background: var(--red); }
.bar-fill.info { background: var(--blue); }
.bar-value { text-align: right; font-variant-numeric: tabular-nums; font-weight: 600; }
.bar-meta { color: var(--muted); font-size: 12px; }
.tag { display: inline-block; background: var(--panel2); color: var(--muted); border: 1px solid var(--border);
  border-radius: 999px; padding: 1px 10px; font-size: 12px; margin-left: 6px; }
.pill { display: inline-block; border-radius: 999px; padding: 2px 10px; font-size: 12px; font-weight: 700; }
.pill.good { background: rgba(63,185,80,.15); color: var(--green); }
.pill.bad { background: rgba(248,81,73,.15); color: var(--red); }
.pill.muted { background: var(--panel2); color: var(--muted); }
.group { display: grid; grid-template-columns: 120px 1fr 60px; gap: 12px; align-items: center; margin-bottom: 10px; }
.group-name { font-weight: 600; text-transform: capitalize; }
.group-value { text-align: right; color: var(--muted); font-variant-numeric: tabular-nums; }
.table-wrap { overflow-x: auto; }
table { width: 100%; border-collapse: collapse; font-size: 14px; }
th { text-align: left; color: var(--muted); font-weight: 600; font-size: 12px; text-transform: uppercase;
  letter-spacing: .06em; padding: 8px 10px; border-bottom: 1px solid var(--border); }
td { padding: 10px; border-bottom: 1px solid var(--border); vertical-align: top; }
tr.row-fail td { background: rgba(248,81,73,.04); }
td.num { font-variant-numeric: tabular-nums; white-space: nowrap; }
td.question { min-width: 320px; }
code { font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace; font-size: 12.5px; }
pre { background: var(--bg); border: 1px solid var(--border); border-radius: 8px; padding: 10px;
  overflow-x: auto; font-size: 12.5px; margin: 4px 0 10px; white-space: pre-wrap; }
details { margin-top: 8px; }
summary { cursor: pointer; color: var(--blue); font-size: 13px; }
.detail { margin-top: 10px; padding: 12px; background: var(--bg); border: 1px solid var(--border); border-radius: 8px; }
.kv span { display: block; color: var(--muted); font-size: 12px; text-transform: uppercase; letter-spacing: .05em; margin-top: 8px; }
.grid2 { display: grid; grid-template-columns: 1fr 1fr; gap: 12px; }
h4 { margin: 8px 0 2px; font-size: 13px; }
.checks { margin: 4px 0 0; padding-left: 18px; }
.checks li { color: var(--red); font-size: 13px; }
.promoted { border: 1px solid var(--border); border-radius: 10px; padding: 14px 16px; margin-bottom: 12px; background: var(--bg); }
.promoted-head { display: flex; align-items: center; flex-wrap: wrap; gap: 6px; }
.promoted p { margin: 8px 0; }
.muted { color: var(--muted); }
.small { font-size: 12px; }
footer { margin-top: 32px; padding-top: 18px; border-top: 1px solid var(--border); color: var(--muted);
  display: flex; justify-content: space-between; gap: 12px; flex-wrap: wrap; font-size: 13px; }
@media (max-width: 720px) {
  h1 { font-size: 32px; }
  .bar-row { grid-template-columns: 80px 1fr 60px; }
  .bar-meta { display: none; }
  .grid2 { grid-template-columns: 1fr; }
}
"""


def build_report(out: Path) -> Path:
    cases = load_cases()
    results = read_case_results()
    baseline = load_baseline() or {}
    latest = latest_per_version(ROOT_DIR / "evals" / "results" / "suites")

    body = "".join(
        [
            render_hero(baseline, latest),
            render_versions(latest, baseline),
            render_groups(results),
            render_cases(cases, results),
            render_promoted(cases),
            render_footer(),
        ]
    )
    page = f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Trace to Eval Loop - report</title>
<style>{CSS}</style>
</head>
<body><div class="wrap">{body}</div></body>
</html>
"""
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(page, encoding="utf-8")
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT_DIR / "docs" / "report.html")
    args = parser.parse_args(argv)
    path = build_report(args.out)
    print(f"Report written to {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
