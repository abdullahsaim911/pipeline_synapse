"""Lecture search, metadata, interventions and the legacy shared bookmark."""

import json
import logging
import os
from typing import List

from fastapi import APIRouter, Depends, HTTPException, Path as ApiPath, Query
from sqlalchemy.orm import Session

from api.database import get_db
from api.dependencies import get_data_dir
from api.models import Intervention, Video
from api.schemas import (
    BookmarkRequest,
    BookmarkResponse,
    InterventionResponse,
    ProcessVideoResponse,
    VideoMetaResponse,
    VideoSearchResult,
)
from api.video_metadata import resolve_video_title
from api.video_responses import calculate_category_counts
from api.youtube_search import (
    YouTubeSearchService,
    YouTubeSearchNotConfiguredError,
    YouTubeSearchTimeoutError,
    YouTubeSearchRateLimitError,
    YouTubeSearchUnavailableError,
    YouTubeSearchProviderError,
    get_youtube_search_service,
)

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/video", tags=["video"])


@router.get("/search", response_model=List[VideoSearchResult])
def search_videos(
    q: str = Query(..., min_length=1, max_length=200, description="YouTube lecture search query"),
    search_service: YouTubeSearchService = Depends(get_youtube_search_service),
):
    """
    Search YouTube for public embeddable lectures <= 600s in length.

    Queries official YouTube Data API v3 using server-side YOUTUBE_API_KEY.
    Returns normalized objects: video_id, title, channel_name, thumbnail_url,
    duration_seconds, duration_formatted, canonical_url.
    """
    clean_query = q.strip()
    if not clean_query:
        raise HTTPException(status_code=400, detail="Search query must not be empty.")
    if len(clean_query) > 200:
        raise HTTPException(status_code=400, detail="Search query exceeds maximum length of 200 characters.")

    try:
        return search_service.search(clean_query)
    except YouTubeSearchNotConfiguredError as exc:
        logger.warning("YouTube search service not configured: %s", exc)
        raise HTTPException(status_code=503, detail="YouTube search is not configured.")
    except YouTubeSearchTimeoutError as exc:
        logger.warning("YouTube search provider timeout")
        raise HTTPException(status_code=504, detail="YouTube search request timed out.")
    except YouTubeSearchRateLimitError as exc:
        logger.warning("YouTube search rate limit or quota exceeded")
        raise HTTPException(status_code=429, detail="YouTube search rate limit or quota exceeded.")
    except YouTubeSearchUnavailableError as exc:
        logger.warning("YouTube search provider unavailable: %s", exc)
        raise HTTPException(status_code=503, detail="YouTube search provider is currently unavailable.")
    except YouTubeSearchProviderError as exc:
        logger.warning("YouTube search provider error: %s", exc)
        raise HTTPException(status_code=502, detail="YouTube search provider returned an error.")
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except Exception as exc:
        logger.exception("Unexpected error during YouTube search")
        raise HTTPException(status_code=500, detail="Search failed.")


@router.get("/meta/{video_id}", response_model=VideoMetaResponse)
async def get_video_metadata(
    video_id: str = ApiPath(..., pattern=r"^[A-Za-z0-9_-]{11}$"),
    db: Session = Depends(get_db),
    data_dir: str = Depends(get_data_dir),
):
    """
    Get video metadata and thumbnail.

    Checks if video exists in database and returns metadata.
    If not found, checks if the video directory exists on disk.
    """
    video_dir = os.path.join(data_dir, video_id)
    meta = {}
    meta_path = os.path.join(video_dir, "video_meta.json")
    if os.path.isfile(meta_path):
        try:
            with open(meta_path, "r", encoding="utf-8") as handle:
                loaded_meta = json.load(handle)
            if isinstance(loaded_meta, dict):
                meta = loaded_meta
        except (OSError, ValueError):
            logger.warning("Could not read video metadata for %s", video_id, exc_info=True)

    channel_name = (
        meta.get("channel_name")
        or meta.get("channel")
        or meta.get("uploader")
        or meta.get("author")
    )
    canonical_thumbnail = f"https://i.ytimg.com/vi/{video_id}/hqdefault.jpg"

    # Check database first
    video = db.query(Video).filter(Video.id == video_id).first()

    if video:
        return VideoMetaResponse(
            video_id=video.id,
            title=resolve_video_title(video.id, video.title, video_dir),
            channel_name=channel_name,
            duration_seconds=video.duration_seconds,
            duration_formatted=video.duration_formatted,
            thumbnail_url=video.thumbnail_url or meta.get("thumbnail_url") or canonical_thumbnail,
            exists=True,
            processed=True
        )

    # Check if video directory exists on disk
    if os.path.exists(video_dir):
        if meta:
            return VideoMetaResponse(
                video_id=video_id,
                title=meta.get("title"),
                channel_name=channel_name,
                duration_seconds=meta.get("duration_seconds"),
                duration_formatted=meta.get("duration_formatted"),
                thumbnail_url=meta.get("thumbnail_url") or canonical_thumbnail,
                exists=True,
                processed=False  # Not yet in DB
            )
        return VideoMetaResponse(
            video_id=video_id,
            thumbnail_url=canonical_thumbnail,
            exists=True,
            processed=False
        )

    # Video doesn't exist
    return VideoMetaResponse(
        video_id=video_id,
        exists=False,
        processed=False
    )


@router.post("/intervention/bookmark/{intervention_id}", response_model=BookmarkResponse)
async def toggle_bookmark(
    intervention_id: str,
    request: BookmarkRequest,
    db: Session = Depends(get_db)
):
    """
    Toggle bookmark status for an intervention point.

    Input: { "bookmarked": true }
    Output: Updated bookmark status
    """
    intervention = db.query(Intervention).filter(
        Intervention.id == intervention_id
    ).first()

    if not intervention:
        raise HTTPException(status_code=404, detail="Intervention not found")

    intervention.is_bookmarked = request.bookmarked
    db.commit()
    db.refresh(intervention)

    return BookmarkResponse(
        intervention_id=intervention_id,
        is_bookmarked=intervention.is_bookmarked
    )


@router.get("/{video_id}/interventions", response_model=ProcessVideoResponse)
async def get_interventions(
    video_id: str,
    db: Session = Depends(get_db)
):
    """
    Get every persisted intervention point for a video.

    Returns interventions in educational playback order. Explanation records
    are intentionally not part of this response model and are not required.
    Structure matches Endpoint 2's ProcessVideoResponse.

    Args:
        video_id: YouTube video ID

    Returns:
        ProcessVideoResponse with video metadata and all interventions
    """
    # 1. Validate video exists
    video = db.query(Video).filter(Video.id == video_id).first()
    if not video:
        raise HTTPException(status_code=404, detail="Video not found")

    # 2. Get all interventions, including those not yet explained.
    interventions = db.query(Intervention).filter(
        Intervention.video_id == video_id, Intervention.origin == "detected"
    ).order_by(
        Intervention.timestamp.asc(),
        Intervention.id.asc()
    ).all()

    # 3. Convert to response models
    intervention_responses = [InterventionResponse.model_validate(i) for i in interventions]

    # 4. Calculate category counts
    category_counts = calculate_category_counts(interventions)

    # 5. Return response matching Endpoint 2 structure
    return ProcessVideoResponse(
        video_id=video.id,
        title=video.title,
        duration_seconds=video.duration_seconds,
        duration_formatted=video.duration_formatted,
        total_keyframes=video.total_keyframes,
        total_interventions=len(intervention_responses),
        interventions=intervention_responses,
        category_counts=category_counts
    )
