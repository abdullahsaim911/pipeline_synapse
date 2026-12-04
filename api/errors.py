"""Shared translation of service exceptions into HTTP errors.

Status codes and ``detail`` bodies here are part of the API contract the
front-end reads (for example ``detail.code``); change them only deliberately.
"""

from typing import Optional

from fastapi import HTTPException
from fastapi.routing import APIRoute

from common.errors import ServiceError

from llm_interface.providers import (
    LLMConnectionError,
    LLMProviderError,
    LLMRateLimitError,
    LLMTimeoutError,
    LLMUnavailableError,
)


def processing_busy_error(exc) -> HTTPException:
    """409 for ``ProcessingJobBusyError``: another video owns the processing slot."""
    return HTTPException(
        status_code=409,
        detail={
            "code": "video_processing_busy",
            "active_video_id": exc.video_id,
            "active_job_id": exc.job_id,
        },
    )


def retry_exhausted_error(exc) -> HTTPException:
    """409 for ``PreparationRetryExhaustedError``."""
    return HTTPException(
        status_code=409,
        detail={"code": "retry_exhausted", "attempt_count": exc.attempt_count},
    )


def llm_transient_error(exc: LLMProviderError) -> Optional[HTTPException]:
    """Map the provider failures shared by Ask and Quiz; ``None`` for the rest.

    Each feature maps configuration and other failures itself, because their
    messages and status codes differ.
    """
    if isinstance(exc, LLMRateLimitError):
        return HTTPException(status_code=429, detail="The AI service is busy or over its quota. Please try again shortly.")
    if isinstance(exc, LLMTimeoutError):
        return HTTPException(status_code=504, detail="The AI service took too long to respond. Please try again.")
    if isinstance(exc, (LLMConnectionError, LLMUnavailableError)):
        return HTTPException(status_code=503, detail="The AI service is temporarily unavailable. Please try again.")
    return None


class ServiceErrorRoute(APIRoute):
    """Route class that answers a ``ServiceError`` like the HTTPException it replaced.

    Attached per router (``APIRouter(route_class=ServiceErrorRoute)``) rather
    than as an app-wide exception handler, so routers mounted on their own,
    as the tests do, behave the same as in the full app.
    """

    def get_route_handler(self):
        original = super().get_route_handler()

        async def handler(request):
            try:
                return await original(request)
            except ServiceError as exc:
                raise HTTPException(status_code=exc.status_code, detail=exc.detail) from exc

        return handler
