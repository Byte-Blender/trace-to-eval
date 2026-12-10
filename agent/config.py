"""Agent configuration: model, prompt version, limits, database path."""

from __future__ import annotations

import os
from dataclasses import dataclass, replace
from pathlib import Path

from dotenv import load_dotenv

ROOT_DIR = Path(__file__).resolve().parent.parent
PROMPTS_DIR = ROOT_DIR / "prompts"
DEFAULT_DB_PATH = ROOT_DIR / "data" / "sample.db"

load_dotenv(ROOT_DIR / ".env")


@dataclass(frozen=True)
class AgentConfig:
    """Everything a run needs. Frozen so a run's config can be logged as-is."""

    model: str = os.getenv("LLM_MODEL", "mock")
    prompt_version: str = os.getenv("AGENT_PROMPT_VERSION", "v1")
    db_path: Path = DEFAULT_DB_PATH
    max_steps: int = int(os.getenv("AGENT_MAX_STEPS", "4"))
    temperature: float = float(os.getenv("AGENT_TEMPERATURE", "0.0"))
    max_tokens: int = int(os.getenv("AGENT_MAX_TOKENS", "512"))
    row_limit: int = 200

    def with_(self, **overrides) -> AgentConfig:
        return replace(self, **overrides)


def load_prompt(version: str) -> str:
    path = PROMPTS_DIR / f"{version}.txt"
    if not path.exists():
        raise FileNotFoundError(f"Prompt {version!r} not found at {path}")
    return path.read_text(encoding="utf-8")
