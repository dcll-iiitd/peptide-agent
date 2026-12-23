"""
Loads the per-class p10-p90 distributional windows (03_windows.csv) and
resolves which window applies to a given task.

These are the windows validate_sequence()'s class_windows parameter expects:
{class: {criterion: (p10, p90)}}. Nothing here computes a verdict -- that
stays in rulebook.py. This module only loads data/03_windows.csv and
decides whether a task maps to exactly one class.

Wiring status: backend/agent.py, backend/score_seq.py (its task has no
activities key, so it gets None there), and harness/tools.py's
rulebook_tool call windows_for_task(). backend/tools/sequence_editor.py,
eval/run_three_arm_eval.py, and scripts/generate_novel_batch*.py are
deliberately left unwired.
"""

from __future__ import annotations

import csv
import os

_CRITERIA = ("length", "charge", "hydrophobic_pct")
_REQUIRED_COLS = {"class", "criterion", "p10", "p90"}

_cache: dict[str, dict[str, tuple[float, float]]] | None = None
_cache_path: str | None = None


def load_class_windows(path: str | None = None) -> dict[str, dict[str, tuple[float, float]]] | None:
    """Load {class: {criterion: (p10, p90)}} from the windows csv.

    path defaults to the CLASS_WINDOWS_PATH env var, falling back to
    data/03_windows.csv. Returns None -- never raises -- if the file is
    missing or malformed (wrong columns, unreadable, bad numbers). Cached
    after the first successful read for a given resolved path.
    """
    global _cache, _cache_path

    resolved = path or os.environ.get("CLASS_WINDOWS_PATH", "data/03_windows.csv")

    if _cache is not None and _cache_path == resolved:
        return _cache

    try:
        with open(resolved, newline="") as f:
            reader = csv.DictReader(f)
            if reader.fieldnames is None or not _REQUIRED_COLS <= set(reader.fieldnames):
                return None
            windows: dict[str, dict[str, tuple[float, float]]] = {}
            for row in reader:
                criterion = row["criterion"]
                if criterion not in _CRITERIA:
                    continue
                cls = row["class"]
                windows.setdefault(cls, {})[criterion] = (
                    float(row["p10"]), float(row["p90"]),
                )
    except (OSError, csv.Error, KeyError, ValueError):
        return None

    if not windows:
        return None

    _cache, _cache_path = windows, resolved
    return windows


def windows_for_task(task: dict) -> dict[str, tuple[float, float]] | None:
    """The one class_windows dict for this task's single activity, or None.

    None when the task has zero or several activities, the activity isn't
    a known class, or the windows file isn't available. Several activities
    is an open question -- no rule is invented here, it is just
    treated the same as "unavailable".
    """
    activities = task.get("activities") or []
    if len(activities) != 1:
        return None

    windows = load_class_windows()
    if windows is None:
        return None

    return windows.get(activities[0])
