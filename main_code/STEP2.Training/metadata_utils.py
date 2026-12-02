"""Helpers that keep run metadata portable.

Callers often pass absolute paths to the training scripts. Those paths must not
leak into run records (`run_config.json`, `runs.json`) that may be shared with
other machines, so metadata is stored relative to a documented base directory
or, when that is not possible, as a basename.
"""

from __future__ import annotations

import os
from typing import Iterable, List, Optional


def portable_path(path: str, base: Optional[str] = None) -> str:
    """Return ``path`` relative to ``base`` when possible, else its basename.

    Relative inputs are returned unchanged (with OS separators normalized to
    ``/``). Absolute inputs that live outside ``base`` are reduced to their
    basename so no local mount point is recorded.
    """
    if path is None:
        return path
    text = os.fspath(path)
    if not text:
        return text
    if base:
        try:
            relative = os.path.relpath(os.path.abspath(text), os.path.abspath(base))
        except ValueError:
            relative = None
        if relative and relative != ".." and not relative.startswith(".." + os.sep):
            return relative.replace(os.sep, "/")
    if os.path.isabs(text):
        return os.path.basename(text.rstrip(os.sep)) or text
    return text.replace(os.sep, "/")


def portable_tokens(tokens: Iterable[str]) -> List[str]:
    """Replace absolute paths, including ``--option=/path`` tokens, with basenames."""
    result: List[str] = []
    for token in tokens:
        text = os.fspath(token)
        if "=" in text:
            option, value = text.split("=", 1)
            if os.path.isabs(value):
                value = os.path.basename(value.rstrip(os.sep)) or value
                text = f"{option}={value}"
        elif os.path.isabs(text):
            text = os.path.basename(text.rstrip(os.sep)) or text
        result.append(text)
    return result
