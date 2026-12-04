"""Durable video processing jobs (detection pipeline) and the blocking /process call."""

import logging

from fastapi import APIRouter, Depends, HTTPException, Request, Response
from sqlalchemy.orm import Session

from api.database import get_db
from api.dependencies import get_preparation_manager, processing_manager_for
from api.errors import processing_busy_error
from api.processing_jobs import (
    ProcessingJobBusyError,
    ProcessingJobNotFoundError,
    ProcessingJobTimeoutError,
)
from api.schemas import ProcessingJobResponse, ProcessVideoRequest, ProcessVideoResponse
from api.video_responses import processed_video_response
from common.resource_guard import LocalResourcesUnavailableError

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/video", tags=["video"])


@router.post(
    "/processing-jobs",
    response_model=ProcessingJobResponse,
    status_code=202,
)
def create_or_join_processing_job(
    request_body: ProcessVideoRequest,
    response: Response,
    request: Request,
    db: Session = Depends(get_db),
    preparation_manager=Depends(get_preparation_manager),
):
    """Create work for a video, or join its existing durable job/cache."""
    try:
        manager = processing_manager_for(request, db, preparation_manager)
        snapshot = manager.create_or_join(
            request_body.youtube_url, request_body.output_mode
        )
        if snapshot["status"] == "succeeded":
            response.status_code = 200
        return ProcessingJobResponse(**snapshot)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except ProcessingJobBusyError as exc:
        raise processing_busy_error(exc)
    except LocalResourcesUnavailableError:
        raise HTTPException(
            status_code=503,
            detail={"code": "local_resources_busy", "retryable": True},
            headers={"Retry-After": "15"},
        )
    except Exception as exc:
        logger.exception(
            "Could not create or join a processing job (error_type=%s)",
            type(exc).__name__,
        )
        raise HTTPException(status_code=500, detail="Processing job could not be created.")


@router.get(
    "/processing-jobs/{job_id}",
    response_model=ProcessingJobResponse,
)
def get_processing_job_status(
    job_id: str,
    request: Request,
    db: Session = Depends(get_db),
    preparation_manager=Depends(get_preparation_manager),
):
    """Return persisted status and the latest real pipeline stage."""
    try:
        manager = processing_manager_for(request, db, preparation_manager)
        return ProcessingJobResponse(**manager.get(job_id))
    except (ProcessingJobNotFoundError, ValueError):
        raise HTTPException(status_code=404, detail="Processing job not found.")


@router.post(
    "/processing-jobs/{job_id}/retry",
    response_model=ProcessingJobResponse,
    status_code=202,
)
def retry_processing_job(
    job_id: str,
    response: Response,
    request: Request,
    db: Session = Depends(get_db),
    preparation_manager=Depends(get_preparation_manager),
):
    """Retry failed work, recover a stale lease, or reuse a completed cache."""
    try:
        manager = processing_manager_for(request, db, preparation_manager)
        snapshot = manager.retry(job_id)
        if snapshot["status"] == "succeeded":
            response.status_code = 200
        return ProcessingJobResponse(**snapshot)
    except ProcessingJobBusyError as exc:
        raise processing_busy_error(exc)
    except (ProcessingJobNotFoundError, ValueError):
        raise HTTPException(status_code=404, detail="Processing job not found.")


@router.post(
    "/processing-jobs/{job_id}/cancel",
    response_model=ProcessingJobResponse,
    status_code=202,
)
def cancel_processing_job(
    job_id: str,
    response: Response,
    request: Request,
    db: Session = Depends(get_db),
    preparation_manager=Depends(get_preparation_manager),
):
    """Durably request cancellation of all unfinished work for the job's video."""
    try:
        manager = processing_manager_for(request, db, preparation_manager)
        snapshot = manager.cancel(job_id)
        if snapshot["status"] in {"cancelled", "succeeded"}:
            response.status_code = 200
        return ProcessingJobResponse(**snapshot)
    except (ProcessingJobNotFoundError, ValueError):
        raise HTTPException(status_code=404, detail="Processing job not found.")


@router.post(
    "/processing-jobs/{job_id}/resume",
    response_model=ProcessingJobResponse,
    status_code=202,
)
def resume_processing_job(
    job_id: str,
    response: Response,
    request: Request,
    db: Session = Depends(get_db),
    preparation_manager=Depends(get_preparation_manager),
):
    """Idempotently start a fresh attempt for a cancelled video."""
    try:
        manager = processing_manager_for(request, db, preparation_manager)
        snapshot = manager.resume(job_id)
        if snapshot["status"] == "succeeded":
            response.status_code = 200
        return ProcessingJobResponse(**snapshot)
    except ProcessingJobBusyError as exc:
        raise processing_busy_error(exc)
    except (ProcessingJobNotFoundError, ValueError):
        raise HTTPException(status_code=404, detail="Processing job not found.")


@router.post("/process", response_model=ProcessVideoResponse)
def process_video(
    request_body: ProcessVideoRequest,
    request: Request,
    db: Session = Depends(get_db),
    preparation_manager=Depends(get_preparation_manager),
):
    """
    Process video and detect intervention points.

    Runs M0 (Frame Extraction) + M0b (Transcription) + M1 (Synchronization).
    Stops before VLM, Synthesis, and TTS.

    Input: { "youtube_url": "https://www.youtube.com/watch?v=..." }
    Output: Video metadata + list of intervention points
    """
    temporary_manager = None
    try:
        if getattr(request.app.state, "processing_jobs", None) is None:
            temporary_manager = processing_manager_for(
                request, db, preparation_manager
            )
        manager = processing_manager_for(request, db, preparation_manager)
        created = manager.create_or_join(
            request_body.youtube_url, request_body.output_mode
        )
        snapshot = manager.wait(created["job_id"])
        if snapshot["status"] == "failed":
            logger.error(
                "Video processing job %s failed with code %s",
                snapshot["job_id"],
                snapshot["error_code"],
            )
            if snapshot["error_code"] == "persistence_failed":
                detail = "Processing results could not be saved."
            else:
                detail = snapshot["error_message"] or "Video processing failed."
            raise HTTPException(status_code=500, detail=detail)
        if snapshot["status"] == "cancelled":
            raise HTTPException(status_code=409, detail="Video processing was cancelled.")

        video_id = snapshot["video_id"]
        return processed_video_response(db, video_id)
    except ProcessingJobTimeoutError:
        raise HTTPException(status_code=504, detail="Video processing is still running.")
    except ProcessingJobBusyError as exc:
        raise processing_busy_error(exc)
    except HTTPException:
        raise
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception:
        logger.exception("Video processing failed")
        raise HTTPException(status_code=500, detail="Video processing failed.")
    finally:
        if temporary_manager is not None:
            temporary_manager.shutdown()
            if getattr(request.app.state, "processing_jobs", None) is temporary_manager:
                del request.app.state.processing_jobs
