"""FastAPI dependencies and shared service accessors used by several routers.

Tests override these with ``app.dependency_overrides`` keyed by the function
object, and ``api.routers.video`` re-exports them, so existing overrides such
as ``dependency_overrides[video_module.get_data_dir]`` keep working.
"""

import os

from fastapi import Request

_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# Created on first use so importing the API never loads PyTorch.
_orchestrator = None


def get_orchestrator():
    """The process-wide PipelineOrchestrator, created lazily."""
    global _orchestrator
    if _orchestrator is None:
        from orchestrator.orchestrator import PipelineOrchestrator
        _orchestrator = PipelineOrchestrator(base_dir="data")
    return _orchestrator


def get_data_dir() -> str:
    """Root folder holding data/<video_id>/ (dependency, overridable in tests)."""
    return os.path.join(_PROJECT_ROOT, "data")


def get_preparation_manager(request: Request):
    """Return the lifespan-owned worker, or None in router-only test apps."""
    return getattr(request.app.state, "explanation_preparation", None)
