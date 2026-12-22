"""Shared file locations for the standalone numerical scripts."""

from pathlib import Path

if not __debug__:
    raise RuntimeError("Run without -O. These checks use Python assertions.")


def result_path(name):
    """Keep generated files separate from the archived reference values."""
    folder = Path(__file__).resolve().parents[1] / "build" / "results"
    folder.mkdir(parents=True, exist_ok=True)
    return folder / (name + ".json")
