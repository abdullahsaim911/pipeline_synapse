"""FastAPI dependencies and shared service accessors used by several routers.

Tests override these with ``app.dependency_overrides`` keyed by the function
object, and ``api.routers.video`` re-exports them, so existing overrides such
as ``dependency_overrides[video_module.get_data_dir]`` keep working.
"""

import os

from fastapi import Request
from sqlalchemy.orm import Session, sessionmaker

from api.processing_jobs import ProcessingJobManager
from common.resource_guard import require_processing_headroom
from youtube_runtime import extract_youtube_video_id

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


def processing_manager_for(request: Request, db: Session, preparation_manager):
    """Return the lifespan manager, with a lazy fallback for router-only apps."""
    manager = getattr(request.app.state, "processing_jobs", None)
    if manager is None:
        manager = ProcessingJobManager(
            session_factory=sessionmaker(bind=db.get_bind(), expire_on_commit=False),
            orchestrator_factory=get_orchestrator,
            preparation_manager=preparation_manager,
            video_id_extractor=extract_youtube_video_id,
            admission_guard=require_processing_headroom,
        )
        manager.start()
        request.app.state.processing_jobs = manager
    return manager
