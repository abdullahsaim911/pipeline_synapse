"""Local account personal storage. No client-supplied ownership or file paths."""
from datetime import timedelta
import json

from fastapi import APIRouter, Depends, File, Form, HTTPException, Query, Response, UploadFile
from fastapi.responses import FileResponse
from pydantic import BaseModel, ConfigDict
from sqlalchemy.orm import Session

from api.auth import get_current_user as get_local_development_user
from api.database import get_db
from api.errors import ServiceErrorRoute
from api.models import Explanation, MediaDeletion, SavedExplanation, User, VoiceNote, VoiceNoteExplanation
from api.personal_storage import drain_deletions, explanation_response, media_path, snapshot
from api.security import enforce_allowed_origin, local_transport
from api.voice_notes import save_voice_note
from common.timeutil import utcnow

# The /me/saved-library endpoints live in api/routers/library.py.
router = APIRouter(prefix="/me", tags=["personal-storage"], route_class=ServiceErrorRoute,
                   dependencies=[Depends(enforce_allowed_origin), Depends(local_transport)])


class SaveRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    explanation_id: int


def owned(db, user, identity):
    row = db.query(SavedExplanation).filter_by(id=identity, user_id=user.id).one_or_none()
    if row is None:
        raise HTTPException(404, "Saved explanation not found.")
    return row


@router.post("/saved-explanations")
def save(body: SaveRequest, db: Session = Depends(get_db), user: User = Depends(get_local_development_user)):
    explanation = db.get(Explanation, body.explanation_id)
    if explanation is None:
        raise HTTPException(404, "Explanation not found.")
    row = snapshot(db, explanation, user.id)
    db.commit()
    db.refresh(row)
    return explanation_response(row)


@router.get("/saved-explanations")
def list_saved(kind: str = Query("recent", pattern="^(recent|bookmarks)$"),
               db: Session = Depends(get_db), user: User = Depends(get_local_development_user)):
    query = db.query(SavedExplanation).filter_by(user_id=user.id)
    if kind == "bookmarks":
        query = query.filter(SavedExplanation.bookmarked_at.isnot(None)).order_by(SavedExplanation.bookmarked_at.desc())
    else:
        query = query.filter(SavedExplanation.viewed_at >= utcnow() - timedelta(days=30)).order_by(SavedExplanation.viewed_at.desc())
    return [explanation_response(row) for row in query.order_by(SavedExplanation.id).all()]


@router.get("/saved-explanations/{identity}")
def get_saved(identity: str, db: Session = Depends(get_db), user: User = Depends(get_local_development_user)):
    return explanation_response(owned(db, user, identity))


@router.get("/saved-lectures/{video_id}")
def saved_lecture(video_id: str, db: Session = Depends(get_db), user: User = Depends(get_local_development_user)):
    return [explanation_response(row) for row in db.query(SavedExplanation).filter_by(
        user_id=user.id, video_id=video_id).order_by(SavedExplanation.created_at.desc(), SavedExplanation.id).all()]


@router.put("/saved-explanations/{identity}/viewed")
def viewed(identity: str, db: Session = Depends(get_db), user: User = Depends(get_local_development_user)):
    row = owned(db, user, identity)
    row.viewed_at = utcnow()
    db.commit()
    return explanation_response(row)


@router.put("/saved-explanations/{identity}/bookmark")
def bookmark(identity: str, db: Session = Depends(get_db), user: User = Depends(get_local_development_user)):
    row = owned(db, user, identity)
    row.bookmarked_at = row.bookmarked_at or utcnow()
    db.commit()
    return explanation_response(row)


@router.delete("/saved-explanations/{identity}/bookmark", status_code=204)
def unbookmark(identity: str, db: Session = Depends(get_db), user: User = Depends(get_local_development_user)):
    owned(db, user, identity).bookmarked_at = None
    db.commit()
    return Response(status_code=204)


@router.get("/saved-explanations/{identity}/{asset}")
def asset(identity: str, asset: str, db: Session = Depends(get_db), user: User = Depends(get_local_development_user)):
    body = json.loads(owned(db, user, identity).payload)
    key = body.get({"audio": "audioKey", "frame": "frameKey"}.get(asset, ""))
    if not key or not media_path(key).is_file():
        raise HTTPException(404, "Saved media is unavailable.")
    return FileResponse(media_path(key), media_type="audio/mpeg" if asset == "audio" else None,
                        headers={"Cache-Control": "private, no-store"})


def note_response(db, row):
    body = json.loads(row.payload)
    links = db.query(SavedExplanation).join(VoiceNoteExplanation,
        VoiceNoteExplanation.explanation_id == SavedExplanation.id).filter(
            VoiceNoteExplanation.note_id == row.id, SavedExplanation.user_id == row.user_id).all()
    return {**body, "id": row.id, "operationId": row.operation_id, "durationMs": row.duration_ms,
            "mimeType": row.mime_type, "sizeBytes": row.size_bytes,
            "audioUrl": f"/me/voice-notes/{row.id}/audio",
            "explanations": [explanation_response(item) for item in links]}


@router.post("/voice-notes")
def upload(metadata: str = Form(..., max_length=4096), file: UploadFile = File(...),
           db: Session = Depends(get_db), user: User = Depends(get_local_development_user)):
    return note_response(db, save_voice_note(db, user.id, metadata, file.file))


@router.get("/voice-notes")
def notes(video_id: str | None = None, db: Session = Depends(get_db), user: User = Depends(get_local_development_user)):
    drain_deletions(db)
    query = db.query(VoiceNote).filter_by(user_id=user.id)
    if video_id:
        query = query.filter_by(video_id=video_id)
    return [note_response(db, row) for row in query.order_by(VoiceNote.created_at.desc(), VoiceNote.id).all()]


@router.get("/voice-notes/{identity}/audio")
def recording(identity: str, db: Session = Depends(get_db), user: User = Depends(get_local_development_user)):
    row = db.query(VoiceNote).filter_by(id=identity, user_id=user.id).one_or_none()
    if row is None or not media_path(row.media_key).is_file():
        raise HTTPException(404, "Recording not found.")
    return FileResponse(media_path(row.media_key), media_type=row.mime_type, headers={"Cache-Control": "private, no-store"})


@router.delete("/voice-notes/{identity}", status_code=204)
def delete_recording(identity: str, db: Session = Depends(get_db), user: User = Depends(get_local_development_user)):
    row = db.query(VoiceNote).filter_by(id=identity, user_id=user.id).one_or_none()
    if row:
        db.add(MediaDeletion(media_key=row.media_key))
        db.delete(row)
        db.commit()
        drain_deletions(db)
    return Response(status_code=204)
