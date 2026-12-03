"""Database access for Ask a Question's current-moment context.

The Ask logic in ``qa/`` sits below the API layer and does not import the ORM
models; this module loads the rows and hands them to ``qa.moment.build_moment``.
"""

from typing import Sequence

from api.models import Explanation, Intervention
from qa.moment import InterventionNotFoundError, MomentContext, build_moment
from qa.transcript import DEFAULT_DATA_DIR, TranscriptSegment, is_valid_video_id


def load_moment(
    db,
    video_id: str,
    intervention_id: str,
    segments: Sequence[TranscriptSegment],
    data_dir: str = DEFAULT_DATA_DIR,
) -> MomentContext:
    """
    Load and sanitize context for one intervention.

    Raises:
        InterventionNotFoundError: unknown ID, or it belongs to another video.
    """
    if not is_valid_video_id(video_id):
        raise InterventionNotFoundError(intervention_id)

    intervention = (
        db.query(Intervention)
        .filter(Intervention.id == intervention_id, Intervention.video_id == video_id)
        .first()
    )
    if intervention is None:
        raise InterventionNotFoundError(intervention_id)

    explanations = db.query(Explanation).filter(Explanation.intervention_id == intervention.id).all()
    return build_moment(intervention, explanations, video_id, segments, data_dir)
