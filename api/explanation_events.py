"""Announce that an explanation was committed, without knowing who listens.

The explanation pipeline (``api.explanation_service``) calls
``notify_explanation_committed`` right after it commits a new explanation.
Features that keep data derived from explanations register a listener; today
that is personal storage, which copies the explanation into the Library of
learners who saved the lecture (``api.personal_storage``).

Each listener runs in the pipeline's database session, followed by its own
commit. A failing listener is rolled back and traced as
``<name> failed`` and never fails the explanation itself.
"""

from typing import Callable, Dict

from sqlalchemy.orm import Session

from stage_tracing import trace_stage

Listener = Callable[[Session, object], None]

# Keyed by name so re-importing a module cannot register a listener twice.
_listeners: Dict[str, Listener] = {}


def on_explanation_committed(name: str, listener: Listener) -> None:
    """Register ``listener(db, explanation_row)``; ``name`` labels its trace events."""
    _listeners[name] = listener


def notify_explanation_committed(db: Session, explanation) -> None:
    """Run every listener for a just-committed explanation row."""
    for name, listener in list(_listeners.items()):
        try:
            listener(db, explanation)
            db.commit()
        except Exception as error:
            # A listener failure must not turn completed inference into a
            # failed preparation. Personal storage retries preservation when
            # collections are read and reports failures to the learner.
            db.rollback()
            trace_stage(name, "failed", error_type=type(error).__name__)
