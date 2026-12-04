"""The HTTP surface must not change during refactoring.

Two snapshots guard it:

* ``api_routes`` - every route's path, methods, route name, default status
  code, response model and the names of all dependencies it runs (origin
  checks, local-only transport, authentication, feature flags). Security
  dependencies disappearing from a route shows up here.
* ``openapi`` - the request/response schemas clients rely on, with prose
  (descriptions, summaries) and generated operation IDs removed so that
  moving a function or editing a docstring is not reported as a break.

Status codes chosen at runtime (for example 200 vs 202 for processing jobs)
and error bodies are covered by the behaviour tests, not by these snapshots.
"""

from __future__ import annotations

from typing import Any, Iterator

import fastapi
import pydantic
from fastapi.dependencies.utils import get_dependant
from fastapi.routing import APIRoute

from api.main import app
from tests.contracts._snapshot import assert_matches_snapshot

ENVIRONMENT = {"fastapi": fastapi.__version__, "pydantic": pydantic.VERSION}
PROSE_KEYS = {"description", "summary", "operationId"}
# One route per router mounted in api/main.py: an empty walk must never pass.
SENTINEL_PATHS = {
    "/video/processing-jobs", "/video/quiz", "/video/ask", "/me/playback/{video_id}",
    "/me/voice-notes", "/me/explanation-requests", "/auth/login", "/voice/speak",
}


def _callable_name(call: Any) -> str:
    return getattr(call, "__name__", type(call).__name__)


def _dependency_names(dependant) -> set[str]:
    names: set[str] = set()
    for child in dependant.dependencies:
        if child.call is not None:
            names.add(_callable_name(child.call))
        names |= _dependency_names(child)
    return names


def _include_dependency_names(depends: tuple, path: str) -> set[str]:
    names: set[str] = set()
    for item in depends:
        call = getattr(item, "dependency", None)
        if call is not None:
            names.add(_callable_name(call))
            names |= _dependency_names(get_dependant(path=path, call=call))
    return names


def _walk(routes, prefix: str = "", inherited: tuple = ()) -> Iterator[tuple[str, Any, tuple]]:
    """Yield (effective path, route, include-level dependencies).

    Older FastAPI copies an included router's routes into ``app.routes`` with
    the prefix and include-level dependencies already applied. FastAPI 0.14x
    keeps a nested ``_IncludedRouter`` instead, so prefix and dependencies are
    accumulated here. Both produce the same table.
    """
    for route in routes:
        if isinstance(route, APIRoute):
            yield prefix + route.path, route, inherited
        elif hasattr(route, "original_router") and hasattr(route, "include_context"):
            context = route.include_context
            yield from _walk(
                route.original_router.routes,
                prefix + (context.prefix or ""),
                (*inherited, *(context.dependencies or ())),
            )
        else:
            yield prefix + (getattr(route, "path", None) or ""), route, inherited


def _type_name(value: Any) -> str | None:
    if value is None:
        return None
    return getattr(value, "__name__", None) or repr(value)


def route_table() -> list[dict[str, Any]]:
    rows = []
    for path, route, inherited in _walk(app.routes):
        if isinstance(route, APIRoute):
            dependencies = _dependency_names(route.dependant) | _include_dependency_names(inherited, path)
            rows.append({
                "path": path,
                "methods": sorted(route.methods or ()),
                "name": route.name,
                "status_code": route.status_code,
                "response_model": _type_name(route.response_model),
                "response_class": _type_name(getattr(route.response_class, "value", route.response_class)),
                "include_in_schema": route.include_in_schema,
                "dependencies": sorted(dependencies),
            })
        else:
            rows.append({
                "path": path,
                "methods": sorted(getattr(route, "methods", None) or ()),
                "name": getattr(route, "name", None),
            })
    return sorted(rows, key=lambda row: (row["path"], row["methods"], row["name"] or ""))


def _can_match_same_url(a: str, b: str) -> bool:
    left, right = a.strip("/").split("/"), b.strip("/").split("/")
    return len(left) == len(right) and all(
        x == y or x.startswith("{") or y.startswith("{") for x, y in zip(left, right)
    )


def route_precedence() -> list[list[str]]:
    """For routes that can match the same URL, which one Starlette tries first.

    The other snapshots are sorted, so they cannot see a change in include
    order; this one records it, e.g. GET /video/processing-jobs/{job_id} must
    stay ahead of GET /video/{video_id}/interventions.
    """
    ordered = [
        f"{method} {path}"
        for path, route, _ in _walk(app.routes) if isinstance(route, APIRoute)
        for method in sorted(route.methods or ())
    ]
    pairs = []
    for index, earlier in enumerate(ordered):
        for later in ordered[index + 1:]:
            (m1, p1), (m2, p2) = earlier.split(" ", 1), later.split(" ", 1)
            if m1 == m2 and p1 != p2 and _can_match_same_url(p1, p2):
                pairs.append([earlier, later])
    return sorted(pairs)


def test_route_precedence_is_unchanged():
    assert_matches_snapshot("api_route_precedence", route_precedence(), environment=ENVIRONMENT)


def test_route_walk_reaches_every_mounted_router():
    missing = SENTINEL_PATHS - {row["path"] for row in route_table()}
    assert not missing, f"route table is missing {sorted(missing)}; FastAPI routing internals may have changed"


def _without_prose(value: Any) -> Any:
    if isinstance(value, dict):
        return {key: _without_prose(item) for key, item in value.items() if key not in PROSE_KEYS}
    if isinstance(value, list):
        return [_without_prose(item) for item in value]
    return value


def test_route_table_is_unchanged():
    assert_matches_snapshot("api_routes", route_table(), environment=ENVIRONMENT)


def test_openapi_schema_is_unchanged():
    assert_matches_snapshot("openapi", _without_prose(app.openapi()), environment=ENVIRONMENT)
