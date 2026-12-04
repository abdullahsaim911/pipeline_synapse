"""
All /video endpoints, combined from the feature routers.

``api.main`` and many tests mount ``router`` from this module, so it keeps
every /video route. The feature modules own the endpoints:

  videos.py           search, metadata, interventions, legacy bookmark
  processing_jobs.py  durable processing jobs and the blocking /process call
  explanations.py     generation, streaming, preparation control, audio
  ask.py              Ask a Question

Include order is part of route matching; keep it.
"""

from fastapi import APIRouter

from api.dependencies import get_data_dir, get_orchestrator, get_preparation_manager
from api.routers import ask, explanations, processing_jobs, videos
from api.routers.ask import get_answer_gate, get_ask_service

router = APIRouter()
# processing_jobs before videos: GET /processing-jobs/{job_id} must keep
# matching before GET /{video_id}/interventions, as it did originally.
router.include_router(processing_jobs.router)
router.include_router(videos.router)
router.include_router(explanations.router)
router.include_router(ask.router)

# Re-exported for existing dependency overrides keyed by these functions.
__all__ = [
    "get_answer_gate",
    "get_ask_service",
    "get_data_dir",
    "get_orchestrator",
    "get_preparation_manager",
    "router",
]
