"""A learner's library of lectures (the ``library_items`` table) in one router.

Two endpoint families share the table and keep their original paths, tags
and dependencies:

  /me/library        list, add/update and remove (learning-history tag)
  /me/saved-library  library with preserved explanation snapshots
                     (personal-storage tag; local-only, origin-checked)
"""

import json
from datetime import timezone

from fastapi import APIRouter, Depends, HTTPException, Path as ApiPath, Response
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from api.auth import get_current_user as get_local_development_user
from api.database import get_db
from api.errors import ServiceErrorRoute
from api.history_schemas import LibraryItemResponse, LibraryUpsertRequest
from api.models import LibraryItem, SavedExplanation, User, Video
from api.personal_storage import capture_lecture, explanation_response, media_path
from api.security import enforce_allowed_origin, local_transport
from api.video_metadata import resolve_video_title
from api.video_responses import require_video
from common.timeutil import utcnow as _utcnow

router = APIRouter(prefix="/me", route_class=ServiceErrorRoute)


def _library_response(item: LibraryItem, video: Video) -> LibraryItemResponse:
    return LibraryItemResponse(
        id=str(item.id),
        video_id=video.id,
        title=video.title,
        youtube_url=video.source_url,
        thumbnail_url=video.thumbnail_url,
        duration_seconds=video.duration_seconds,
        added_at=item.added_at,
        last_accessed_at=item.last_accessed_at,
        preferred_mode=item.preferred_mode,
    )


@router.get("/library", response_model=list[LibraryItemResponse], tags=["learning-history"])
def list_library(
    db: Session = Depends(get_db),
    user: User = Depends(get_local_development_user),
):
    rows = db.query(LibraryItem, Video).join(Video, Video.id == LibraryItem.video_id).filter(
        LibraryItem.user_id == user.id
    ).order_by(LibraryItem.last_accessed_at.desc()).all()
    return [_library_response(item, video) for item, video in rows]


@router.put(
    "/library/{video_id}",
    tags=["learning-history"],
    response_model=LibraryItemResponse,
    dependencies=[Depends(enforce_allowed_origin)],
)
def save_library_item(
    body: LibraryUpsertRequest,
    video_id: str = ApiPath(..., min_length=1, max_length=128),
    db: Session = Depends(get_db),
    user: User = Depends(get_local_development_user),
):
    video = require_video(db, video_id)
    now = _utcnow()
    item = db.query(LibraryItem).filter(
        LibraryItem.user_id == user.id,
        LibraryItem.video_id == video_id,
    ).one_or_none()
    if item is None:
        item = LibraryItem(
            user_id=user.id,
            video_id=video_id,
            added_at=now,
            last_accessed_at=now,
            preferred_mode=body.preferred_mode,
        )
        db.add(item)
    else:
        item.last_accessed_at = now
        item.preferred_mode = body.preferred_mode
    db.commit()
    db.refresh(item)
    return _library_response(item, video)


@router.delete(
    "/library/{video_id}",
    tags=["learning-history"],
    status_code=204,
    dependencies=[Depends(enforce_allowed_origin)],
)
def delete_library_item(
    video_id: str,
    db: Session = Depends(get_db),
    user: User = Depends(get_local_development_user),
):
    db.query(LibraryItem).filter(
        LibraryItem.user_id == user.id,
        LibraryItem.video_id == video_id,
    ).delete(synchronize_session=False)
    db.commit()
    return Response(status_code=204)


@router.put("/saved-library/{video_id}", tags=["personal-storage"], dependencies=[Depends(enforce_allowed_origin), Depends(local_transport)])
def subscribe(video_id: str, db: Session = Depends(get_db), user: User = Depends(get_local_development_user)):
    video = db.get(Video, video_id)
    if not video:
        raise HTTPException(404, "Processed lecture not found.")
    existing = db.query(LibraryItem).filter_by(user_id=user.id, video_id=video_id).one_or_none()
    if not existing:
        try:
            with db.begin_nested():
                db.add(LibraryItem(user_id=user.id, video_id=video_id, preferred_mode="explanatory",
                    lecture_snapshot=json.dumps({"videoId": video.id, "videoTitle": video.title,
                        "videoUrl": video.source_url, "videoThumbnail": video.thumbnail_url})))
                db.flush()
        except IntegrityError:
            pass
    capture_lecture(db, user.id, video_id)
    db.commit()
    return {"videoId": video_id}


@router.get("/saved-library", tags=["personal-storage"], dependencies=[Depends(enforce_allowed_origin), Depends(local_transport)])
def library(db: Session = Depends(get_db), user: User = Depends(get_local_development_user)):
    items = db.query(LibraryItem, Video).outerjoin(Video, Video.id == LibraryItem.video_id).filter(
        LibraryItem.user_id == user.id).order_by(LibraryItem.last_accessed_at.desc()).all()
    result = []
    for item, video in items:
        if video:
            capture_lecture(db, user.id, video.id)
        versions = db.query(SavedExplanation).filter_by(user_id=user.id, video_id=item.video_id).order_by(
            SavedExplanation.created_at.desc(), SavedExplanation.id).all()
        metadata = json.loads(item.lecture_snapshot) if item.lecture_snapshot else {}
        if video:
            metadata = {"videoId": video.id,
                        "videoTitle": resolve_video_title(video.id, video.title, media_path(video.id)),
                        "videoUrl": video.source_url, "videoThumbnail": video.thumbnail_url}
            item.lecture_snapshot = json.dumps(metadata)
        result.append({**metadata, "videoId": item.video_id,
                       "savedAt": int(item.added_at.replace(tzinfo=timezone.utc).timestamp() * 1000),
                       "explanations": [explanation_response(row) for row in versions]})
    db.commit()
    return result
