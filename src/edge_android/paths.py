"""Canonical path resolution helpers for the repository."""

from __future__ import annotations

from pathlib import Path


def get_project_root() -> Path:
    """Locate the repository root containing ``pyproject.toml``."""
    here = Path(__file__).resolve()
    for parent in here.parents:
        if (parent / "pyproject.toml").is_file():
            return parent
    return Path.cwd().resolve()


def get_artifacts_dir(subdir: str = "") -> Path:
    """Return a path under ``artifacts/`` (creating parent directory if needed)."""
    base = get_project_root() / "artifacts"
    target = base / subdir if subdir else base
    target.mkdir(parents=True, exist_ok=True)
    return target


def get_android_dir() -> Path:
    """Return the path to the reference Android skeleton directory."""
    return get_project_root() / "android"
