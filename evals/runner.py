"""Run the agent over the eval dataset, grade it, and save results.

Used by the pytest harness and usable standalone:

    python -m evals.runner --prompt-version v1 --repeats 3
    python -m evals.runner --replay            # regrade saved outputs, no model calls
    python -m evals.runner --save-baseline     # promote latest suite result to baseline
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections.abc import Iterable
from datetime import UTC, datetime
from pathlib import Path

from agent.agent import AgentOutput, run_agent
from agent.config import ROOT_DIR, AgentConfig
from agent.llm import BaseLLM, get_llm
from evals.graders.deterministic import GradeResult, grade_case
from evals.graders.judge import Judge
from evals.schema import CaseResult, EvalCase, SuiteResult, output_to_dict

EVALS_DIR = ROOT_DIR / "evals"
CASES_DIR = EVALS_DIR / "cases"
RESULTS_DIR = EVALS_DIR / "results"
RUNS_DIR = RESULTS_DIR / "runs"
SUITES_DIR = RESULTS_DIR / "suites"
# Overridable so CI can replay committed fixture outputs instead of local results.
OUTPUTS_DIR = Path(os.getenv("EVAL_OUTPUTS_DIR", str(RESULTS_DIR / "outputs")))
if not OUTPUTS_DIR.is_absolute():
    OUTPUTS_DIR = ROOT_DIR / OUTPUTS_DIR
BASELINE_PATH = EVALS_DIR / "baseline.json"


# ---------------------------------------------------------------- dataset


def load_cases(paths: Iterable[Path] | None = None) -> list[EvalCase]:
    files = sorted(paths or CASES_DIR.glob("*.jsonl"))
    cases: list[EvalCase] = []
    seen: set[str] = set()
    for path in files:
        for lineno, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            try:
                case = EvalCase.model_validate_json(line)
            except Exception as exc:  # noqa: BLE001 - report file location
                raise ValueError(f"{path.name}:{lineno}: invalid case: {exc}") from exc
            if case.id in seen:
                raise ValueError(f"duplicate case id {case.id!r} in {path.name}")
            seen.add(case.id)
            cases.append(case)
    return cases


# ---------------------------------------------------------------- running


def repeats_from_env(default: int = 3) -> int:
    return int(os.getenv("EVAL_REPEATS", str(default)))


def min_passes(repeats: int) -> int:
    """2 of 3 by default; generalizes to a strict majority."""
    return repeats // 2 + 1


def _judge_if_needed(cases: list[EvalCase]) -> Judge | None:
    if not any(case.has_check("judge") for case in cases):
        return None
    return Judge(get_llm(os.getenv("JUDGE_MODEL") or None))


def _grade(case: EvalCase, output: AgentOutput, judge: Judge | None) -> list[GradeResult]:
    return grade_case(case, output, judge.grade if judge else None)


def _save_output(prompt_version: str, case_id: str, run_index: int, output: AgentOutput) -> None:
    path = OUTPUTS_DIR / prompt_version / case_id / f"run_{run_index}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(output.model_dump_json(indent=2), encoding="utf-8")


def _has_outputs(prompt_version: str, case_id: str) -> bool:
    folder = OUTPUTS_DIR / prompt_version / case_id
    return folder.exists() and any(folder.glob("run_*.json"))


def _load_outputs(prompt_version: str, case_id: str) -> list[AgentOutput]:
    folder = OUTPUTS_DIR / prompt_version / case_id
    if not folder.exists():
        return []
    return [
        AgentOutput.model_validate_json(path.read_text(encoding="utf-8"))
        for path in sorted(folder.glob("run_*.json"))
    ]


def _case_result(
    case: EvalCase,
    config: AgentConfig,
    runs: list[dict],
    repeats: int,
) -> CaseResult:
    passes = sum(1 for run in runs if run["passed"])
    needed = min_passes(repeats)
    return CaseResult(
        id=case.id,
        group=case.group,
        prompt_version=config.prompt_version,
        pass_rate=passes / repeats if repeats else 0.0,
        passed=passes >= needed,
        runs=runs,
    )


def run_case(
    case: EvalCase,
    config: AgentConfig,
    *,
    llm: BaseLLM | None = None,
    judge: Judge | None = None,
    repeats: int = 3,
) -> CaseResult:
    llm = llm or get_llm(config.model)
    judge = judge if judge is not None else _judge_if_needed([case])
    runs: list[dict] = []
    for run_index in range(repeats):
        output = run_agent({"id": case.id, "question": case.question}, config, llm)
        grades = _grade(case, output, judge)
        _save_output(config.prompt_version, case.id, run_index, output)
        runs.append(
            {
                "run": run_index,
                "passed": all(g.passed for g in grades),
                "grades": [g.__dict__ for g in grades],
                "output": output_to_dict(output),
            }
        )
    return _case_result(case, config, runs, repeats)


def replay_case(
    case: EvalCase,
    config: AgentConfig,
    *,
    judge: Judge | None = None,
) -> CaseResult | None:
    """Regrade saved outputs without any model call. None if nothing was saved."""
    outputs = _load_outputs(config.prompt_version, case.id)
    if not outputs:
        return None
    if judge is None and case.has_check("judge"):
        judge = Judge(get_llm(os.getenv("JUDGE_MODEL") or None))
    runs = []
    for run_index, output in enumerate(outputs):
        grades = _grade(case, output, judge)
        runs.append(
            {
                "run": run_index,
                "passed": all(g.passed for g in grades),
                "grades": [g.__dict__ for g in grades],
                "output": output_to_dict(output),
            }
        )
    return _case_result(case, config, runs, len(outputs))


# ---------------------------------------------------------------- results


def write_case_result(result: CaseResult) -> Path:
    RUNS_DIR.mkdir(parents=True, exist_ok=True)
    path = RUNS_DIR / f"{result.id}.json"
    path.write_text(result.model_dump_json(indent=2), encoding="utf-8")
    return path


def read_case_results() -> list[CaseResult]:
    if not RUNS_DIR.exists():
        return []
    results = [
        CaseResult.model_validate_json(path.read_text(encoding="utf-8"))
        for path in sorted(RUNS_DIR.glob("*.json"))
    ]
    known = {case.id for case in load_cases()}
    return [r for r in results if r.id in known]


def overall_pass_rate(results: list[CaseResult]) -> float:
    if not results:
        return 0.0
    return sum(1 for r in results if r.passed) / len(results)


def suite_from_results(results: list[CaseResult], prompt_version: str, repeats: int) -> SuiteResult:
    return SuiteResult(
        prompt_version=prompt_version,
        repeats=repeats,
        cases=results,
        overall_pass_rate=overall_pass_rate(results),
        timestamp=datetime.now(UTC).isoformat(timespec="seconds"),
    )


def run_suite(
    config: AgentConfig,
    *,
    cases: list[EvalCase] | None = None,
    repeats: int = 3,
    replay: bool = False,
    llm: BaseLLM | None = None,
) -> SuiteResult:
    cases = cases or load_cases()
    if not cases:
        raise RuntimeError(f"no eval cases found in {CASES_DIR}")
    if replay:
        cases = [case for case in cases if _has_outputs(config.prompt_version, case.id)]
        if not cases:
            raise RuntimeError(
                f"nothing to replay for prompt {config.prompt_version!r} under {OUTPUTS_DIR}"
            )
    llm = llm or get_llm(config.model)
    judge = _judge_if_needed(cases)
    results: list[CaseResult] = []
    for i, case in enumerate(cases, 1):
        if replay:
            result = replay_case(case, config, judge=judge)
            if result is None:
                print(f"[{i}/{len(cases)}] {case.id}: no saved outputs, skipped", file=sys.stderr)
                continue
        else:
            result = run_case(case, config, llm=llm, judge=judge, repeats=repeats)
        write_case_result(result)
        print(
            f"[{i}/{len(cases)}] {case.id}: {result.pass_rate:.0%}"
            f" ({'PASS' if result.passed else 'FAIL'})",
            file=sys.stderr,
        )
        results.append(result)

    suite = suite_from_results(results, config.prompt_version, repeats)
    SUITES_DIR.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    suite_path = SUITES_DIR / f"{config.prompt_version}_{stamp}.json"
    suite_path.write_text(suite.model_dump_json(indent=2), encoding="utf-8")
    (RESULTS_DIR / "latest.json").write_text(suite.model_dump_json(indent=2), encoding="utf-8")
    return suite


def load_baseline() -> dict | None:
    if not BASELINE_PATH.exists():
        return None
    data = json.loads(BASELINE_PATH.read_text(encoding="utf-8"))
    return data or None


def save_baseline(suite: SuiteResult) -> Path:
    baseline = {
        **suite.summary(),
        "per_case": {case.id: case.pass_rate for case in suite.cases},
    }
    BASELINE_PATH.write_text(json.dumps(baseline, indent=2), encoding="utf-8")
    return BASELINE_PATH


def print_report(suite: SuiteResult) -> None:
    print(json.dumps(suite.summary(), indent=2))
    by_group: dict[str, list[CaseResult]] = {}
    for case in suite.cases:
        by_group.setdefault(case.group, []).append(case)
    for group, items in sorted(by_group.items()):
        passed = sum(1 for c in items if c.passed)
        print(f"  {group:<8} {passed}/{len(items)} cases passed")


# ---------------------------------------------------------------- CLI


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prompt-version", default=os.getenv("AGENT_PROMPT_VERSION", "v1"))
    parser.add_argument("--repeats", type=int, default=repeats_from_env())
    parser.add_argument("--model", default=None)
    parser.add_argument("--replay", action="store_true", help="regrade saved outputs, no model calls")
    parser.add_argument("--save-baseline", action="store_true", help="save the latest suite as baseline")
    parser.add_argument("--cases", nargs="*", help="optional case ids to run (default: all)")
    args = parser.parse_args(argv)

    config = AgentConfig(prompt_version=args.prompt_version)
    if args.model:
        config = config.with_(model=args.model)

    if args.save_baseline:
        latest = RESULTS_DIR / "latest.json"
        if not latest.exists():
            print("No suite result found; run the suite first.", file=sys.stderr)
            return 1
        suite = SuiteResult.model_validate_json(latest.read_text(encoding="utf-8"))
        path = save_baseline(suite)
        print(f"Baseline saved to {path} ({suite.overall_pass_rate:.1%})")
        return 0

    cases = None
    if args.cases:
        wanted = set(args.cases)
        cases = [case for case in load_cases() if case.id in wanted]
        missing = wanted - {case.id for case in cases}
        if missing:
            parser.error(f"unknown case ids: {sorted(missing)}")
    suite = run_suite(config, cases=cases, repeats=args.repeats, replay=args.replay)
    print_report(suite)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
