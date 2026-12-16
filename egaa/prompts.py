"""Prompt file loading and validation."""

from __future__ import annotations

from pathlib import Path


def load_prompts(path: str | Path) -> list[str]:
    """Read a newline-delimited prompt file into non-empty stripped lines."""
    lines = Path(path).read_text(encoding="utf-8").splitlines()
    return [line.strip() for line in lines if line.strip()]


def validate_prompts(prompts: list[str], name: str) -> None:
    """Reject an empty prompt set with a caller-readable name."""
    if not prompts:
        raise ValueError(f"{name} prompt set is empty")
