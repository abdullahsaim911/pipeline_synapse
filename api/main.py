"""
Synapse API - FastAPI backend for the accessibility pipeline.

Serves the Synapse pipeline endpoints for video processing, intervention detection,
and explanation generation.
"""

import sys
import time

from fastapi import Depends, FastAPI, Response, status
from contextlib import asynccontextmanager
from dotenv import load_dotenv

from api.auth import router as auth_router
from api.database import SessionLocal, engine
from api.dependencies import get_data_dir, get_orchestrator
from api.explanation_preparation import ExplanationPreparationManager
from api.logging_setup import configure_logging
from api.migrations import require_current_schema
from api.model_warmup import ModalWarmup
from api.on_demand import OnDemandExplanations
from api.processing_jobs import ProcessingJobManager
from common.resource_guard import require_processing_headroom
from api.routers import (
    explanation_requests_router,
    learning_history_router,
    library_router,
    personal_storage_router,
    quiz_router,
    video_router,
)
from api.security import configure_cors, enforce_allowed_origin
from stage_tracing import trace_stage
from voice.lifecycle import VoiceWarmup
from voice.routes import router as voice_router, shutdown_voice_runtime
from transcription.lifecycle import TranscriptionWarmup
from tts_engine.lifecycle import TTSWarmup
from youtube_runtime import extract_youtube_video_id

load_dotenv()
configure_logging()


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Start background services after Alembic has provisioned the schema."""
    startup_started = time.monotonic()
    trace_stage("backend", "startup")
    require_current_schema(engine)
    from api.personal_storage import reconcile_media
    with SessionLocal() as media_db:
        reconcile_media(media_db)
    # Warming runs in the background so an unavailable Modal never delays
    # startup. The VLM worker re-checks readiness before each extraction.
    warmup = ModalWarmup()
    warmup.start()
    app.state.model_warmup = warmup
    mistral_warmup = ModalWarmup.for_mistral()
    mistral_warmup.start()
    app.state.mistral_warmup = mistral_warmup
    preparation = ExplanationPreparationManager(
        session_factory=SessionLocal,
        orchestrator_factory=get_orchestrator,
        data_dir=get_data_dir(),
        before_inference=warmup.ensure_ready_for_inference,
    )
    app.state.explanation_preparation = preparation
    processing = ProcessingJobManager(
        session_factory=SessionLocal,
        orchestrator_factory=get_orchestrator,
        preparation_manager=preparation,
        video_id_extractor=extract_youtube_video_id,
        admission_guard=require_processing_headroom,
    )
    app.state.processing_jobs = processing
    requests = OnDemandExplanations(SessionLocal, preparation, processing)
    processing.context_ready = requests.source_ready
    app.state.on_demand_explanations = requests
    preparation.start(before_dispatch=requests.maintain)
    processing.start()
    requests.start()
    voice_warmup = VoiceWarmup()
    voice_warmup.start()
    app.state.voice_warmup = voice_warmup
    transcription_warmup = TranscriptionWarmup()
    transcription_warmup.start()
    app.state.transcription_warmup = transcription_warmup
    tts_warmup = TTSWarmup(before_warm=lambda: (
        voice_warmup.status not in {'idle', 'warming'}
        and transcription_warmup.status not in {'idle', 'warming'}
    ))
    tts_warmup.start()
    app.state.tts_warmup = tts_warmup
    trace_stage("backend", "ready", started_at=startup_started)
    try:
        yield
    finally:
        shutdown_started = time.monotonic()
        requests.shutdown()
        trace_stage("backend", "shutdown_started")
        preparation.begin_shutdown()
        warmup.request_stop()
        mistral_warmup.request_stop()
        voice_warmup.request_stop()
        transcription_warmup.request_stop()
        tts_warmup.request_stop()
        processing.shutdown()
        preparation.shutdown()
        warmup.stop()
        mistral_warmup.stop()
        voice_warmup.stop()
        transcription_warmup.stop()
        tts_warmup.stop()
        shutdown_voice_runtime()
        # Loaded only if an explanation ran; stops only a server Synapse started.
        ollama = sys.modules.get("orchestrator.ollama_service")
        if ollama is not None:
            ollama.shutdown_shared_ollama()
        # Shared CPU speech models are released at backend shutdown.
        tts = sys.modules.get("tts_engine.tts_engine")
        if tts is not None:
            tts.shutdown_shared_tts_engine()
        trace_stage("backend", "shutdown_complete", started_at=shutdown_started)


# Initialize FastAPI app
app = FastAPI(
    title="Synapse API",
    description="AI-powered accessibility pipeline for blind students",
    version="1.0.0",
    lifespan=lifespan
)

# CORS defaults to the Vite development origins. Packaged Electron's `null`
# origin is intentionally not enabled without a reviewed transport/auth design.
configure_cors(app)

# Include routers
app.include_router(video_router)
app.include_router(quiz_router)
app.include_router(learning_history_router)
app.include_router(library_router)
app.include_router(personal_storage_router)
app.include_router(explanation_requests_router)
app.include_router(auth_router)
# The voice router is web-layer-agnostic; it gets the origin check here.
app.include_router(voice_router, dependencies=[Depends(enforce_allowed_origin)])


# Health check endpoint
@app.get("/")
async def root():
    """Root endpoint - API health check."""
    return {
        "message": "Synapse API is running",
        "version": "1.0.0",
        "status": "healthy"
    }


@app.get("/health")
async def health_check():
    """Liveness only: this process can answer HTTP requests."""
    return {"status": "alive"}


@app.get("/ready")
async def readiness_check(response: Response):
    """Report whether latency-critical local workers finished warming."""
    voice_status = getattr(app.state.voice_warmup, "status", "unavailable")
    transcription_status = getattr(
        app.state.transcription_warmup, "status", "unavailable"
    )
    tts_status = getattr(getattr(app.state, "tts_warmup", None), "status", "unavailable")
    ready = (voice_status == "ready" and transcription_status == "ready"
             and tts_status in {"ready", "disabled"})
    if not ready:
        response.status_code = status.HTTP_503_SERVICE_UNAVAILABLE
    return {
        "status": "ready" if ready else "warming",
        "components": {
            "api": "ready",
            "voice": voice_status,
            "transcription": transcription_status,
            "tts": tts_status,
            "modal": getattr(app.state.model_warmup, "status", "unavailable"),
            "mistral": getattr(getattr(app.state, "mistral_warmup", None), "status", "disabled"),
        },
    }


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        "api.main:app",
        host="127.0.0.1",
        port=8000,
        reload=True
    )
