"""Layering rule: code outside ``api/`` must not import the ``api`` package.

The pipeline, AI and feature packages (orchestrator, synthesizer, voice, qa,
...) sit below the web layer. Today a few modules break this rule; they are
listed in ``KNOWN_VIOLATIONS`` with the refactoring phase that removes them.
The list may only shrink: a new violation fails, and so does an entry that no
longer occurs (delete it so the rule tightens).

Package-local ``tests/`` folders, ``scripts/`` and ``migrations/`` are tooling
around the application and may import ``api``.
"""

from __future__ import annotations

import ast
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
EXCLUDED_TOP_LEVEL = {"api", "tests", "migrations", "scripts"}
EXCLUDED_PARTS = {"tests", "__pycache__"}

KNOWN_VIOLATIONS = {
    ("orchestrator/orchestrator.py", "api.resource_guard"): "Phase 2: move resource_guard below the API",
    ("tts_engine/lifecycle.py", "api.resource_guard"): "Phase 2: move resource_guard below the API",
    ("voice/routes.py", "api.security"): "Phase 2: apply the origin check where the router is included",
    ("qa/moment.py", "api.models"): "Phase 2: pass data access in from the API layer",
    ("qa/transcript.py", "api.models"): "frozen Ask file: documented exception unless the freeze is lifted",
}


def _first_party_sources() -> list[Path]:
    sources = sorted(ROOT.glob("*.py"))
    for package in sorted(ROOT.iterdir()):
        if (
            package.is_dir()
            and package.name not in EXCLUDED_TOP_LEVEL
            and (package / "__init__.py").is_file()
        ):
            sources.extend(
                path for path in sorted(package.rglob("*.py"))
                if not EXCLUDED_PARTS.intersection(path.relative_to(ROOT).parts)
            )
    return sources


def _api_imports(path: Path) -> set[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    found = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            modules = [alias.name for alias in node.names]
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            modules = [node.module]
        else:
            continue
        found.update(name for name in modules if name == "api" or name.startswith("api."))
    return found


def _violations() -> set[tuple[str, str]]:
    return {
        (path.relative_to(ROOT).as_posix(), module)
        for path in _first_party_sources()
        for module in _api_imports(path)
    }


def test_scan_covers_the_pipeline_packages():
    scanned = {path.relative_to(ROOT).parts[0] for path in _first_party_sources()}
    assert {"orchestrator", "synthesizer", "voice", "qa", "quiz", "tts_engine"} <= scanned


def test_no_new_imports_of_the_api_layer():
    new = sorted(_violations() - set(KNOWN_VIOLATIONS))
    assert not new, (
        "These modules now import the api package, which sits above them: "
        f"{new}. Pass the dependency in from the API layer instead."
    )


def test_known_violations_list_only_shrinks():
    resolved = sorted(set(KNOWN_VIOLATIONS) - _violations())
    assert not resolved, f"Fixed, so remove from KNOWN_VIOLATIONS: {resolved}"
