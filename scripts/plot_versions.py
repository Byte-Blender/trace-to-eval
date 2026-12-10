"""Chart pass rate per prompt version from saved suite results.

Usage: python scripts/plot_versions.py [--out evals/results/version_comparison.png]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT_DIR = Path(__file__).resolve().parent.parent
SUITES_DIR = ROOT_DIR / "evals" / "results" / "suites"


def latest_per_version(suites_dir: Path) -> dict[str, dict]:
    """Best suite per prompt version: most cases first, then newest.

    Partial runs (e.g. a single debugged case) must not mask a full suite run.
    """
    latest: dict[str, dict] = {}
    for path in sorted(suites_dir.glob("*.json")):
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            continue
        version = data.get("prompt_version")
        if not version:
            continue
        current = latest.get(version)
        if current is None:
            latest[version] = data
            continue
        new_count = len(data.get("cases", []))
        old_count = len(current.get("cases", []))
        if new_count > old_count or (
            new_count == old_count and data.get("timestamp", "") > current.get("timestamp", "")
        ):
            latest[version] = data
    return latest


def _version_key(version: str) -> tuple[int, str]:
    digits = "".join(ch for ch in version if ch.isdigit())
    return (int(digits) if digits else 10**6, version)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suites-dir", type=Path, default=SUITES_DIR)
    parser.add_argument("--out", type=Path, default=ROOT_DIR / "evals" / "results" / "version_comparison.png")
    args = parser.parse_args(argv)

    latest = latest_per_version(args.suites_dir)
    if not latest:
        print(f"No suite results in {args.suites_dir}. Run the eval suite first.")
        return 1

    versions = sorted(latest, key=_version_key)
    rates = [latest[v]["overall_pass_rate"] * 100 for v in versions]
    best = max(rates)

    fig, ax = plt.subplots(figsize=(7, 4), dpi=150)
    bars = ax.bar(
        versions,
        rates,
        color=["#2e7d32" if r == best else "#5b8def" for r in rates],
        width=0.6,
    )
    ax.bar_label(bars, fmt="%.1f%%", padding=3)
    ax.set_ylabel("Case pass rate (%)")
    ax.set_ylim(0, max(105, best + 10))
    ax.set_title("Eval pass rate by prompt version")
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()

    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out)
    print(f"Saved chart to {args.out}")
    for version in versions:
        data = latest[version]
        print(
            f"  {version:<6} {data['overall_pass_rate']:.1%}  "
            f"({len(data.get('cases', []))} cases x {data.get('repeats', '?')} runs, {data.get('timestamp')})"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
