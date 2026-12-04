"""Response builders shared by the video and processing-job routers."""

from typing import List

from fastapi import HTTPException
from sqlalchemy.orm import Session

from api.models import Intervention, Video
from api.schemas import CategoryCounts, InterventionResponse, ProcessVideoResponse


def calculate_category_counts(interventions: List) -> CategoryCounts:
    """
    Count interventions by content type category.

    Args:
        interventions: List of InterventionResponse or Intervention objects

    Returns:
        CategoryCounts with counts for each category
    """
    counts = CategoryCounts()

    for intervention in interventions:
        content_type = getattr(intervention, 'content_type', None)
        if not content_type:
            content_type = getattr(intervention, 'content_type', 'text')

        # Map content type to category
        content_lower = content_type.lower()

        if 'equation' in content_lower:
            counts.equation += 1
        elif 'graph' in content_lower:
            counts.graph += 1
        elif 'circuit' in content_lower:
            counts.circuit += 1
        elif 'diagram' in content_lower:
            counts.diagram += 1
        elif 'code' in content_lower:
            counts.code += 1
        elif 'handwritten' in content_lower:
            counts.handwritten_notes += 1
        elif 'biology' in content_lower:
            counts.biology += 1
        elif 'chemistry' in content_lower:
            counts.chemistry += 1
        elif 'physics' in content_lower:
            counts.physics += 1
        elif 'slide' in content_lower:
            counts.slide += 1
        elif 'table' in content_lower:
            counts.table += 1
        elif 'text' in content_lower:
            counts.text += 1
        else:
            counts.unknown += 1

    return counts


def processed_video_response(db: Session, video_id: str) -> ProcessVideoResponse:
    db.expire_all()
    video = db.get(Video, video_id)
    if video is None:
        raise HTTPException(status_code=500, detail="Processed video cache is unavailable.")
    interventions = (
        db.query(Intervention)
        .filter(Intervention.video_id == video_id, Intervention.origin == "detected")
        .order_by(Intervention.timestamp)
        .all()
    )
    return ProcessVideoResponse(
        video_id=video_id,
        title=video.title,
        duration_seconds=video.duration_seconds,
        duration_formatted=video.duration_formatted,
        total_keyframes=video.total_keyframes,
        total_interventions=len(interventions),
        interventions=[InterventionResponse.model_validate(item) for item in interventions],
        category_counts=calculate_category_counts(interventions),
    )


def require_video(db: Session, video_id: str) -> Video:
    video = db.get(Video, video_id)
    if video is None:
        raise HTTPException(status_code=404, detail="Processed video not found.")
    return video
