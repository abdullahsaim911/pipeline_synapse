"""Constants, stage names, errors and small records for explanation preparation.

Used by ``api.explanation_preparation.ExplanationPreparationManager``, which
re-exports these names for existing imports.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Optional

from stage_tracing import new_trace_id

DEFAULT_MAX_ATTEMPTS = 3
DEFAULT_VLM_RETRY_SECONDS = 30.0
DEFAULT_VLM_MAX_WAIT_SECONDS = 900.0
# Evidence waiting for Mistral. A full queue pauses further VLM work.
EXPLANATION_QUEUE_CAPACITY = 4
PERMANENT_FAILURE_REASONS = {
    "vlm_authentication_failed",
    "vlm_remote_rejected",
    "evidence_reported_unavailable",
}

STAGE_PENDING = "pending_extraction"
STAGE_WAITING_FOR_VLM = "waiting_for_vlm"
STAGE_EXTRACTING = "extracting_evidence"
STAGE_EVIDENCE_READY = "evidence_ready"
STAGE_EXPLAINING = "generating_explanation"
STAGE_TEXT_READY = "text_ready"
STAGE_TTS = "generating_tts"
STAGE_READY = "ready"
STAGE_FAILED = "failed"


class PreparationNotRetryableError(RuntimeError):
    """The requested key is not currently in a failed state."""


class PreparationRetryExhaustedError(RuntimeError):
    """The persistent retry limit has been reached."""

    def __init__(self, attempt_count: int):
        super().__init__("Explanation preparation retry limit reached")
        self.attempt_count = attempt_count


@dataclass(frozen=True)
class PreparationJob:
    video_id: str
    intervention_id: str
    output_mode: str
    trace_id: str = field(default_factory=new_trace_id, compare=False)
    enqueued_at: float = field(default=0.0, compare=False)

    @property
    def key(self) -> tuple[str, str, str]:
        return (self.video_id, self.intervention_id, self.output_mode)



@dataclass(frozen=True)
class _ExplanationWork:
    job: PreparationJob
    lease: "_Lease"
    snapshot: Optional[dict]
    text_artifact: Optional[dict] = None
    attempt: Any = None
    queued_at: float = field(default_factory=time.monotonic)


@dataclass(frozen=True)
class _Lease:
    owner: str
    preparation_job_id: str
    attempt_count: int


@dataclass
class _TrackedLease:
    job: PreparationJob
    lease: _Lease
    last_renewed: float
    lost: bool = False


@dataclass(frozen=True)
class PreparationSnapshot:
    intervention_id: str
    timestamp: float
    status: str
    error_code: Optional[str]
    attempt_count: int
    requested: bool = True
    retryable: bool = False


@dataclass(frozen=True)
class RetryResult:
    status: str
    error_code: Optional[str]
    attempt_count: int
    queued: bool = False
