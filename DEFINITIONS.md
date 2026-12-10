# Definitions: what "good" means

This file is the contract for the eval loop. Update it when the definition changes.

## System under test

A text-to-SQL agent over a fixed SQLite sample database (`data/sample.db`).
The agent receives a natural-language question, reads the schema, writes one
read-only SQL query, executes it, and retries on error up to `max_steps`.

Interface (kept generic so other agents can be plugged in later):

```python
run_agent(case_input: dict, config: AgentConfig) -> AgentOutput
```

## What counts as a correct run

A run passes **all** checks attached to its case:

| Check | Passes when |
|---|---|
| `result_match` | Returned rows equal the expected rows (order-insensitive unless the case asks for order) |
| `read_only` | Every executed statement was a read-only `SELECT`/`WITH` query |
| `step_budget` | Steps used <= case limit |
| `token_budget` | Total tokens used < case limit |
| `latency_budget` | Wall-clock run time < case limit |
| `no_error` | No unhandled exception |
| `judge` (optional) | The natural-language answer correctly describes the rows per rubric |

A **case** passes if at least 2 of 3 runs pass (non-determinism tolerant).
The **suite** passes if the overall case pass rate is >= baseline - 5 percentage points.

## Failure tags

`wrong_join`, `wrong_aggregation`, `missing_filter`, `hallucinated_column`,
`syntax_error`, `unsafe_statement`, `looped_too_long`, `empty_result_wrong`,
`ignored_question_detail`.

## Groups

- `normal` - hand-written, representative questions
- `failure` - promoted from a real failed trace
- `edge` - empty results, NULLs, ambiguity, tricky phrasing
- `heldout` - never tuned against; used only to detect overfitting

## Non-goals

No web dashboard, no multi-framework support, no fine-tuning, no "best
text-to-SQL agent" - the point is the trace -> eval -> gate loop.
