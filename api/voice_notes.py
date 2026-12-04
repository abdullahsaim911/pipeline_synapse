"""Voice notes: validate, store and link a learner's recording to nearby explanations.

Framework-free: failures are ``ServiceError`` with the status codes and
messages the /me/voice-notes endpoint has always returned.
"""

import hashlib
import json
import uuid
from types import SimpleNamespace
from typing import BinaryIO

from pydantic import BaseModel, ConfigDict, Field
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from api.models import Explanation, Intervention, SavedExplanation, Video, VoiceNote, VoiceNoteExplanation
from api.personal_storage import MAX_RECORDING_BYTES, media_path, publish, snapshot, validate_recording
from common.errors import ServiceError


class NoteMetadata(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    id: str = Field(min_length=1, max_length=128)
    videoId: str = Field(min_length=1, max_length=128)
    lectureSeconds: float = Field(ge=0, le=172800)
    label: str = Field(default="", max_length=200)
    createdAt: int = Field(gt=0)
    silentWarning: bool = False


def save_voice_note(db: Session, user_id: str, metadata: str, stream: BinaryIO) -> VoiceNote:
    """Store one uploaded recording idempotently and return its row.

    Re-sending the same note (same operation id and content) returns the
    existing row; the same id with different content is a 409. Explanations
    within 60 seconds of the note are snapshotted and linked to it.
    """
    try:
        body = NoteMetadata.model_validate_json(metadata)
    except ValueError as exc:
        raise ServiceError(422, "Invalid note metadata.") from exc
    video = db.get(Video, body.videoId)
    if video is None:
        preserved = db.query(SavedExplanation).filter_by(user_id=user_id, video_id=body.videoId).first()
        if preserved:
            details = json.loads(preserved.payload)
            video = SimpleNamespace(id=body.videoId, title=details["videoTitle"],
                source_url=details["videoUrl"], duration_seconds=details.get("durationSeconds"))
    if not video:
        raise ServiceError(404, "Processed lecture not found. Your local recording is retained.")
    if video.duration_seconds and body.lectureSeconds > video.duration_seconds:
        raise ServiceError(422, "Note timestamp is beyond this lecture.")
    data = stream.read(MAX_RECORDING_BYTES + 1)
    fingerprint = hashlib.sha256(body.model_dump_json().encode() + data).hexdigest()
    existing = db.query(VoiceNote).filter_by(user_id=user_id, operation_id=body.id).one_or_none()
    if existing:
        if existing.fingerprint != fingerprint:
            raise ServiceError(409, "This recording ID already belongs to different content.")
        return existing
    mime, suffix, duration = validate_recording(data)
    identity = str(uuid.uuid4())
    key = publish(data, f"users/{user_id}/voice_notes/{identity}", suffix)
    payload = {**body.model_dump(), "videoTitle": video.title, "videoUrl": video.source_url,
               "timestampedVideoUrl": f"https://www.youtube.com/watch?v={video.id}&t={int(body.lectureSeconds)}s"}
    row = VoiceNote(id=identity, user_id=user_id, operation_id=body.id, fingerprint=fingerprint,
        video_id=video.id, lecture_seconds=body.lectureSeconds, duration_ms=duration, media_key=key,
        mime_type=mime, size_bytes=len(data), payload=json.dumps(payload))
    try:
        db.add(row)
        db.flush()
        for explanation in db.query(Explanation).join(Intervention).filter(
            Intervention.video_id == video.id,
            Intervention.timestamp >= max(0, body.lectureSeconds - 60),
            Intervention.timestamp <= body.lectureSeconds + 60).all():
            try:
                saved = snapshot(db, explanation, user_id)
                db.merge(VoiceNoteExplanation(note_id=identity, explanation_id=saved.id))
            except ServiceError as error:
                if error.status_code != 409:
                    raise
        for saved in db.query(SavedExplanation).filter_by(user_id=user_id, video_id=video.id).all():
            if abs(json.loads(saved.payload)["lectureSeconds"] - body.lectureSeconds) <= 60:
                db.merge(VoiceNoteExplanation(note_id=identity, explanation_id=saved.id))
        db.commit()
    except IntegrityError:
        db.rollback()
        media_path(key).unlink(missing_ok=True)
        existing = db.query(VoiceNote).filter_by(user_id=user_id, operation_id=body.id).one_or_none()
        if existing and existing.fingerprint == fingerprint:
            return existing
        raise ServiceError(409, "This recording ID already belongs to different content.")
    return row
