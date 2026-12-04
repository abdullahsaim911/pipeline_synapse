"""Explanation generation, streaming, preparation status/control and audio serving."""

import logging
import re

from fastapi import APIRouter, Depends, HTTPException, Path as ApiPath, Query, Request, Response
from fastapi.responses import FileResponse, StreamingResponse
from sqlalchemy.orm import Session, sessionmaker

from api import dependencies
from api.database import get_db
from api.dependencies import get_data_dir, get_preparation_manager, processing_manager_for
from api.errors import processing_busy_error, retry_exhausted_error
from api.explanation_preparation import (
    ExplanationPreparationManager,
    PreparationCancelledError,
    PreparationNotRetryableError,
    PreparationRetryExhaustedError,
)
from api.explanation_service import (
    ExplanationTargetNotFoundError,
    find_valid_cached_explanation,
    resolve_explanation_audio_path,
)
from api.models import Explanation, Intervention, ProcessingJob, Video
from api.processing_jobs import ProcessingJobBusyError, ProcessingJobNotFoundError
from api.schemas import (
    ExplanationPreparationItem,
    ExplanationPreparationStatusResponse,
    ExplanationRetryResponse,
    GenerateExplanationRequest,
    GenerateExplanationResponse,
    ProcessingJobResponse,
)
from api.security import enforce_allowed_origin
from api.urls import explanation_audio_url
from common.output_modes import OUTPUT_MODE_PATTERN

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/video", tags=["video"])


def _audio_url(intervention_id: str, output_mode: str, audio_file_path: str | None) -> str | None:
    """Return the API resource for a generated audio file without exposing its path."""
    if not audio_file_path:
        return None
    return explanation_audio_url(intervention_id, output_mode)


@router.post("/intervention/explain", response_model=GenerateExplanationResponse)
def generate_explanation(
    request: GenerateExplanationRequest,
    db: Session = Depends(get_db),
    data_dir: str = Depends(get_data_dir),
    preparation_manager=Depends(get_preparation_manager),
):
    """
    Generate explanation for a specific intervention point.

    Uses orchestrator.generate_intervention_explanation() which reuses
    existing pipeline components (VLM, Synthesizer, TTS) with existing prompts.

    Input:
    {
        "video_id": "UoIIwzHug9M",
        "intervention_id": "uuid",
        "output_mode": "explanatory"  // brief, explanatory, detailed (default: explanatory)
    }

    Output:
    {
        "intervention_id": "uuid",
        "text_explanation": "...",
        "audio_file_path": "data/UoIIwzHug9M/interventions/550e8400/explanation.mp3",
        "output_mode": "explanatory"
    }

    Note: vlm_snapshot is NOT returned - frontend only needs final text/audio.
    If background preparation already owns this key, the shared generation
    lock makes this request wait and then reuse that job's validated cache.
    """
    temporary_manager = None
    try:
        if preparation_manager is None:
            # Router-only/test apps still use the admission-capable path; they
            # must not fall back to direct provider invocation.
            isolated_sessions = sessionmaker(
                bind=db.get_bind(), expire_on_commit=False
            )
            temporary_manager = ExplanationPreparationManager(
                session_factory=isolated_sessions,
                orchestrator_factory=dependencies.get_orchestrator,
                data_dir=data_dir,
            )
            temporary_manager.start()
            preparation_manager = temporary_manager
        result = preparation_manager.generate_manual(
            request.video_id,
            request.intervention_id,
            request.output_mode,
        )
        return GenerateExplanationResponse(
            explanation_id=getattr(result, "explanation_id", None),
            intervention_id=result.intervention_id,
            text_explanation=result.text_explanation,
            audio_file_path=result.audio_file_path,
            audio_url=_audio_url(
                result.intervention_id,
                result.output_mode,
                result.audio_file_path,
            ),
            text_file_path=result.text_file_path,
            vlm_snapshot_path=result.vlm_snapshot_path,
            output_mode=result.output_mode,
        )
    except ExplanationTargetNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc))
    except PreparationRetryExhaustedError as exc:
        raise retry_exhausted_error(exc)
    except ProcessingJobBusyError as exc:
        raise processing_busy_error(exc)
    except HTTPException:
        raise
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception:
        logger.exception(
            "Explanation generation failed for intervention %s",
            request.intervention_id,
        )
        raise HTTPException(status_code=500, detail="Explanation generation failed.")
    finally:
        if temporary_manager is not None:
            temporary_manager.shutdown()


@router.post('/intervention/explain/stream', dependencies=[Depends(enforce_allowed_origin)])
def stream_explanation(
    body: GenerateExplanationRequest,
    preparation_manager=Depends(get_preparation_manager),
):
    """Subscribe to the admitted attempt; status and persistence remain manager-owned."""
    import time
    from tts_engine.streaming import event_line
    manager = preparation_manager
    if manager is None:
        raise HTTPException(503, 'Explanation preparation is unavailable.')
    try:
        admitted = manager.request(body.video_id, body.intervention_id, body.output_mode)
    except ExplanationTargetNotFoundError as exc:
        raise HTTPException(404, str(exc)) from exc
    except ProcessingJobBusyError as exc:
        raise HTTPException(409, detail={'code': 'video_processing_busy'}) from exc
    key = (body.video_id, body.intervention_id, body.output_mode)

    def deliver():
        if admitted.status == 'ready':
            yield event_line('complete', cached=True)
            return
        if admitted.status in ('failed', 'cancelled'):
            yield event_line('error', code=admitted.error_code or admitted.status, retryable=admitted.status == 'failed')
            return
        deadline = time.monotonic() + 1800
        while time.monotonic() < deadline and not manager.audio_streams.closed:
            attempt = manager.get_stream_attempt(key)
            if attempt is not None:
                break
            with manager.audio_streams.condition:
                manager.audio_streams.condition.wait(timeout=1)
            statuses = manager.get_status(body.video_id, body.output_mode)
            state = next((item for item in statuses if item.intervention_id == body.intervention_id), None)
            if state and state.status in ('ready', 'failed', 'cancelled'):
                yield event_line('complete', cached=True) if state.status == 'ready' else event_line(
                    'error', code=state.error_code or state.status, retryable=state.status == 'failed')
                return
            yield event_line('keepalive')
        else:
            yield event_line('error', code='stream_unavailable', retryable=True)
            return
        try:
            yield from attempt.lines()
        except OSError:
            yield event_line('error', code='stream_unavailable', retryable=True)

    return StreamingResponse(deliver(), media_type='application/x-ndjson',
                             headers={'Cache-Control': 'no-store', 'X-Accel-Buffering': 'no'})


@router.get(
    "/{video_id}/explanations/status",
    response_model=ExplanationPreparationStatusResponse,
)
def get_explanation_preparation_status(
    video_id: str = ApiPath(..., pattern=r"^[A-Za-z0-9_-]{11}$"),
    output_mode: str = Query(
        default="explanatory",
        pattern=OUTPUT_MODE_PATTERN,
    ),
    preparation_manager=Depends(get_preparation_manager),
):
    """Return compact, timestamp-ordered preparation state for one mode."""
    if preparation_manager is None:
        raise HTTPException(
            status_code=503,
            detail="Explanation preparation is unavailable.",
        )
    try:
        items = preparation_manager.get_status(video_id, output_mode)
        return ExplanationPreparationStatusResponse(
            video_id=video_id,
            output_mode=output_mode,
            items=[
                ExplanationPreparationItem(
                    intervention_id=item.intervention_id,
                    timestamp=item.timestamp,
                    status=item.status,
                    error_code=item.error_code,
                    attempt_count=item.attempt_count,
                    requested=getattr(item, "requested", True),
                    retryable=getattr(item, "retryable", False),
                )
                for item in items
            ],
        )
    except ExplanationTargetNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc))


def _admit_preparation(response, preparation_manager, operation, video_id, intervention_id, output_mode):
    """Run ``preparation_manager.<operation>`` and map its outcome to HTTP.

    Shared by the retry and request endpoints, which differ only in the call.
    200 means nothing new was queued; 202 (the route default) means it was.
    """
    if preparation_manager is None:
        raise HTTPException(
            status_code=503,
            detail="Explanation preparation is unavailable.",
        )
    try:
        result = getattr(preparation_manager, operation)(
            video_id, intervention_id, output_mode
        )
        if not result.queued:
            response.status_code = 200
        return ExplanationRetryResponse(
            video_id=video_id,
            intervention_id=intervention_id,
            output_mode=output_mode,
            status=result.status,
            error_code=result.error_code,
            attempt_count=result.attempt_count,
        )
    except ExplanationTargetNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc))
    except PreparationCancelledError:
        raise HTTPException(status_code=409, detail={"code": "preparation_cancelled"})
    except PreparationNotRetryableError:
        raise HTTPException(
            status_code=409,
            detail={"code": "not_failed"},
        )
    except PreparationRetryExhaustedError as exc:
        raise retry_exhausted_error(exc)
    except ProcessingJobBusyError as exc:
        raise processing_busy_error(exc)


@router.post(
    "/{video_id}/interventions/{intervention_id}/explanations/retry",
    response_model=ExplanationRetryResponse,
    status_code=202,
    dependencies=[Depends(enforce_allowed_origin)],
)
def retry_explanation_preparation(
    response: Response,
    video_id: str = ApiPath(..., pattern=r"^[A-Za-z0-9_-]{11}$"),
    intervention_id: str = ApiPath(..., pattern=r"^[A-Za-z0-9-]{1,64}$"),
    output_mode: str = Query(
        default="explanatory",
        pattern=OUTPUT_MODE_PATTERN,
    ),
    preparation_manager=Depends(get_preparation_manager),
):
    """Requeue one failed preparation key without waiting for inference."""
    return _admit_preparation(
        response, preparation_manager, "retry", video_id, intervention_id, output_mode
    )


@router.post(
    "/{video_id}/interventions/{intervention_id}/explanations/request",
    response_model=ExplanationRetryResponse,
    status_code=202,
    dependencies=[Depends(enforce_allowed_origin)],
)
def request_explanation_preparation(
    response: Response,
    video_id: str = ApiPath(..., pattern=r"^[A-Za-z0-9_-]{11}$"),
    intervention_id: str = ApiPath(..., pattern=r"^[A-Za-z0-9-]{1,64}$"),
    output_mode: str = Query(
        default="explanatory",
        pattern=OUTPUT_MODE_PATTERN,
    ),
    preparation_manager=Depends(get_preparation_manager),
):
    """Admit one requested preparation key without waiting for inference."""
    return _admit_preparation(
        response, preparation_manager, "request", video_id, intervention_id, output_mode
    )


@router.post("/{video_id}/explanations/cancel", dependencies=[Depends(enforce_allowed_origin)])
def cancel_lecture_explanations(
    request: Request,
    video_id: str = ApiPath(..., pattern=r"^[A-Za-z0-9_-]{11}$"),
    db: Session = Depends(get_db),
    preparation_manager=Depends(get_preparation_manager),
):
    """Single-window lecture exit: fence unfinished work, retain completed cache."""
    if preparation_manager is None:
        raise HTTPException(status_code=503, detail="Explanation preparation is unavailable.")
    job = db.query(ProcessingJob).filter(ProcessingJob.video_id == video_id).one_or_none()
    if job is not None:
        processing_manager_for(request, db, preparation_manager).cancel(job.id)
    else:
        preparation_manager.cancel_video(video_id)
    return {"video_id": video_id, "status": "cancelled"}


@router.post("/{video_id}/explanations/open", response_model=ProcessingJobResponse,
             dependencies=[Depends(enforce_allowed_origin)])
def open_lecture_explanations(
    request: Request,
    video_id: str = ApiPath(..., pattern=r"^[A-Za-z0-9_-]{11}$"),
    db: Session = Depends(get_db),
    preparation_manager=Depends(get_preparation_manager),
):
    """Explicit re-entry uses existing cache/resume admission and Standard preparation."""
    video = db.get(Video, video_id)
    if video is None:
        raise HTTPException(status_code=404, detail="Lecture not found.")
    if preparation_manager is None:
        raise HTTPException(status_code=503, detail="Explanation preparation is unavailable.")
    manager = processing_manager_for(request, db, preparation_manager)
    job = db.query(ProcessingJob).filter(ProcessingJob.video_id == video_id).one_or_none()
    try:
        if job is not None and job.status in {"cancelling", "cancelled"}:
            return manager.resume(job.id)
        return manager.create_or_join(video.source_url, "explanatory")
    except ProcessingJobBusyError as exc:
        raise HTTPException(status_code=409, detail={"code": "video_processing_busy", "active_video_id": exc.video_id})
    except (ProcessingJobNotFoundError, ValueError):
        raise HTTPException(status_code=409, detail="This lecture cannot be resumed yet.")


@router.get("/intervention/{intervention_id}/explanation", response_model=GenerateExplanationResponse)
async def get_intervention_explanation(
    intervention_id: str,
    output_mode: str = "explanatory",
    db: Session = Depends(get_db)
):
    """
    Get explanation for a specific intervention if already generated.

    Returns the same structure as the explain endpoint.
    If explanation doesn't exist, returns 404.

    Args:
        intervention_id: UUID of the intervention
        output_mode: "brief", "explanatory" (default), or "detailed"

    Returns:
        GenerateExplanationResponse with text, audio, and file paths
    """
    # 1. Check if intervention exists
    intervention = db.query(Intervention).filter(
        Intervention.id == intervention_id
    ).first()

    if not intervention:
        raise HTTPException(status_code=404, detail="Intervention not found")

    # 2. Check if explanation exists for this intervention and mode
    explanation = db.query(Explanation).filter(
        Explanation.intervention_id == intervention_id,
        Explanation.output_mode == output_mode
    ).first()

    if not explanation:
        raise HTTPException(
            status_code=404,
            detail=f"Explanation not found for mode '{output_mode}'. Generate it first."
        )

    # 3. Return response matching Endpoint 3 structure
    return GenerateExplanationResponse(
        explanation_id=explanation.id,
        intervention_id=intervention_id,
        text_explanation=explanation.text_explanation,
        audio_file_path=explanation.audio_file_path,
        audio_url=_audio_url(
            intervention_id,
            explanation.output_mode,
            explanation.audio_file_path,
        ),
        text_file_path=explanation.text_file_path,
        vlm_snapshot_path=explanation.vlm_snapshot_path,
        output_mode=explanation.output_mode
    )


@router.get("/intervention/{intervention_id}/audio", name="get_explanation_audio")
async def get_explanation_audio(
    intervention_id: str,
    output_mode: str = Query(
        default="explanatory",
        pattern=OUTPUT_MODE_PATTERN,
    ),
    db: Session = Depends(get_db),
    data_dir: str = Depends(get_data_dir),
):
    """Serve one generated explanation MP3 referenced by the explanation database."""
    if not re.fullmatch(r"[A-Za-z0-9-]{1,64}", intervention_id):
        raise HTTPException(status_code=422, detail="Invalid intervention identifier")

    explanation = find_valid_cached_explanation(
        db, intervention_id, output_mode, data_dir
    )
    if explanation is None:
        raise HTTPException(status_code=404, detail="Explanation audio not found")

    audio_path = resolve_explanation_audio_path(
        data_dir, explanation.audio_file_path
    )
    if audio_path is None:
        raise HTTPException(status_code=404, detail="Explanation audio not found")

    return FileResponse(
        path=audio_path,
        media_type="audio/mpeg",
        filename=f"{intervention_id}-{output_mode}.mp3",
    )
