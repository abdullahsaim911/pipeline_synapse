"""Golden-file helper for contract snapshots.

A snapshot records the exact value a refactor must preserve. Set
``SYNAPSE_UPDATE_SNAPSHOTS=1`` to rewrite snapshots after an intentional,
reviewed contract change; the rewrite is reported as a skip so it is visible.
"""

from __future__ import annotations

import difflib
import json
import os
from pathlib import Path
from typing import Any

import pytest

SNAPSHOT_DIR = Path(__file__).resolve().parent / "snapshots"
UPDATE_ENV = "SYNAPSE_UPDATE_SNAPSHOTS"
MAX_DIFF_LINES = 200


def _dump(value: Any) -> str:
    return json.dumps(value, indent=2, sort_keys=True, ensure_ascii=False) + "\n"


def assert_matches_snapshot(name: str, value: Any, *, environment: dict[str, str]) -> None:
    """Compare ``value`` with ``snapshots/<name>.json``.

    ``environment`` records library versions that shape the value (for example
    FastAPI and Pydantic for OpenAPI output). The comparison always runs; when
    versions differ, a failure says so, because the difference may come from
    the library rather than from Synapse code.
    """

    path = SNAPSHOT_DIR / f"{name}.json"
    document = {"environment": environment, "value": value}

    if os.environ.get(UPDATE_ENV, "").strip().lower() in {"1", "true", "yes"}:
        SNAPSHOT_DIR.mkdir(parents=True, exist_ok=True)
        path.write_text(_dump(document), encoding="utf-8", newline="\n")
        pytest.skip(f"snapshot {path.name} rewritten ({UPDATE_ENV} is set)")

    if not path.is_file():
        pytest.fail(
            f"Missing snapshot {path}. Create it deliberately with "
            f"{UPDATE_ENV}=1 python -m pytest tests/contracts"
        )

    recorded = json.loads(path.read_text(encoding="utf-8"))
    version_note = ""
    if recorded.get("environment") != environment:
        version_note = (
            f"\nNote: snapshot recorded with {recorded.get('environment')}, this run uses "
            f"{environment}. Check whether the diff comes from the library before re-recording."
        )

    expected_text = _dump(recorded["value"])
    actual_text = _dump(value)
    if expected_text != actual_text:
        diff = list(difflib.unified_diff(
            expected_text.splitlines(), actual_text.splitlines(),
            fromfile=f"snapshot/{path.name}", tofile="current", lineterm="",
        ))
        shown = "\n".join(diff[:MAX_DIFF_LINES])
        more = f"\n... {len(diff) - MAX_DIFF_LINES} more diff lines" if len(diff) > MAX_DIFF_LINES else ""
        pytest.fail(
            f"Contract changed relative to {path.name}. If the change is intended and "
            f"reviewed, rerun with {UPDATE_ENV}=1.{version_note}\n{shown}{more}",
            pytrace=False,
        )
