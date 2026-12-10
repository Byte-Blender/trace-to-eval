# Trace → Eval Loop

**I instrumented an LLM agent with OpenTelemetry, turned real failures into a regression test suite, and gated prompt/model changes in CI on pass-rate thresholds.**

AI agents fail in unpredictable ways. A fix for one failure quietly breaks something else, and nobody notices until users complain. This project closes that loop:

```
Trace  ->  Capture  ->  Evaluate  ->  Gate
record      bad runs     replay &      block changes
every run   become       score         below baseline
            test cases
```

The system under test is a small **text-to-SQL agent** over a SQLite database: small enough to understand, objectively gradable, and realistic enough to fail in interesting ways. The harness is generic - anything exposing `run_agent(case_input, config) -> AgentOutput` can be plugged in.

## Architecture

```
 text-to-SQL agent
      | emits spans (OpenTelemetry)
      v
 Langfuse (stores and displays traces)  --or-->  local traces/spans.jsonl
      | you review and tag failures
      v
 export / promote scripts --> evals/cases/*.jsonl (in git)
      |
      v
 pytest harness --> graders --> results + score report
      |
      v
 GitHub Actions --> pass or fail the pull request
```

## Quick start

```bash
# 1. Environment
python -m venv .venv
.venv\Scripts\activate            # Windows  (source .venv/bin/activate on Linux/macOS)
pip install -r requirements.txt
copy .env.example .env            # then fill in your provider, or use the mock

# 2. Build the sample database
python data/make_db.py

# 3. Ask one question (offline with the mock model)
set LLM_PROVIDER=mock             # Windows  (export LLM_PROVIDER=mock elsewhere)
python -m agent.agent "How many customers are there?"

# 4. Cheap test tier (no model calls)
pytest
ruff check .

# 5. Full eval suite (needs a model; 3 runs per case)
python -m evals.runner --prompt-version v1
```

Any **OpenAI-compatible** endpoint works (Groq, OpenRouter, Gemini-compatible, Ollama, ...): set `LLM_BASE_URL`, `LLM_API_KEY`, `LLM_MODEL` in `.env`.

## Demo report

`docs/report.html` is a self-contained visual report (no server, no external assets):
KPI cards, prompt-version bars, group pass rates, and a case explorer where failing
runs expand to show the SQL, expected vs returned rows, and the failed checks.

```bash
python -m scripts.build_report   # regenerates it from the current results
```

## How it works

- **Trace** - every run emits `agent.run` > `llm.chat` / `sql.execute` spans with prompt version, model, tokens, latency, SQL text and errors. Secrets are redacted before they reach a span.
- **Capture** - `scripts/export_failures.py` turns failed traces into draft cases; `scripts/promote_trace.py <trace_id>` walks you through a reference result and appends a validated case to `failures.jsonl`.
- **Evaluate** - deterministic graders first (result match, read-only SQL, step/token/latency budgets, no error), plus one cached, binary LLM judge for fuzzy answers. Each case runs 3 times and passes at 2/3.
- **Gate** - the aggregate pass rate must stay within 5 percentage points of `evals/baseline.json`, otherwise CI fails.

See [DEFINITIONS.md](DEFINITIONS.md) for the exact pass rules and the failure-tag vocabulary.

## Repository layout

```
agent/            text-to-SQL agent (agent.py, tools.py, llm.py, config.py)
prompts/          versioned prompts (v1, v2, ...)
data/             sample.db builder + SQLite database
observability/    OpenTelemetry setup and redaction
evals/
  cases/          normal / failures / edge / heldout JSONL
  graders/        deterministic.py, judge.py
  runner.py       run cases, aggregate, replay, save baseline
  test_cases.py   per-case pytest gate
  test_overall.py aggregate regression gate
  replay/         committed saved outputs for model-free CI replay
  baseline.json   current best pass rate
scripts/          export_failures, promote_trace, plot_versions
.github/workflows cheap.yml (every PR), evals.yml (live suite)
```

## Commands

| Command | What it does |
|---|---|
| `pytest` | cheap tier: grader/tool/schema/dataset tests |
| `python -m evals.runner --repeats 3` | run the live suite and write results |
| `python -m evals.runner --replay` | regrade saved outputs, no model calls |
| `python -m evals.runner --save-baseline` | promote the latest suite to baseline |
| `EVAL_MODE=replay pytest evals/test_cases.py` | per-case gate without model calls |
| `pytest evals/test_overall.py` | aggregate baseline gate |
| `python scripts/export_failures.py --from-jsonl traces/spans.jsonl` | failed traces → draft cases |
| `python scripts/promote_trace.py <trace_id> --langfuse` | one trace → regression case |
| `python scripts/plot_versions.py` | pass-rate chart per prompt version |
| `python -m scripts.build_report` | regenerate the HTML demo report |

## Results

| Prompt | Overall case pass rate | Cases | Runs/case | Notes |
|---|---|---|---|---|
| v1 | 78.1% | 32 | 3 | first prompt |
| v2 | 87.9% | 33 | 1 | adds case-insensitive filters + exact requested columns |
| v3 | 88.2% | 34 | 3 | adds COUNT-vs-SUM rule; **saved as baseline** |
| vbad | 73.5% | 34 | 3 | deliberately degraded prompt; **blocked by the gate** |

![Pass rate by prompt version](docs/version_comparison.png)

The gate requires `overall >= baseline - 5pp` (83.2% with the v3 baseline).
The bad prompt scores 73.5% and `pytest evals/test_overall.py` fails against it;
restoring the good outputs turns the gate green again.

Known failures under v3:

- `normal_016` and its promoted failure twin: "more than 2 line items" is still
  misread as `SUM(quantity) > 2` instead of counting rows.
- `heldout_003`, `heldout_004`: left failing on purpose - heldout cases are never
  tuned against, so they stay an honest overfitting signal.
- The judge case passes; its verdicts are cached by output hash.

## Status

- [x] Sample database, guarded read-only SQL tool, agent loop
- [x] OpenTelemetry spans + redaction, Langfuse OTLP export (US/EU regions)
- [x] Eval schema, deterministic graders, cached binary judge
- [x] pytest harness with pass-rate logic, replay mode, baseline gate
- [x] Failure export / promotion scripts, version chart
- [x] Two-tier GitHub Actions CI
- [x] Live runs on Gemini free tier, v1 → v2 → v3 comparison, saved baseline
- [x] Deliberately bad prompt blocked by the gate (73.5% vs 83.2% required)
- [x] Self-contained HTML demo report (`docs/report.html`)
- [ ] 40+ cases (34 committed) and 10+ promoted failures (2 promoted)
- [ ] Demo video and write-up

## Limitations

- Grading is row-strict: a correct answer with extra columns fails result match.
- The judge is binary and cached; it is calibrated by hand before being trusted.
- The sample database is small and synthetic; it is a harness, not a benchmark.
- Free-tier quotas are tight (e.g. 15 requests/minute), so runs are paced with
  `LLM_MIN_INTERVAL_S` and can take a while; a full 34-case suite at 3 runs is
  ~100 requests.
