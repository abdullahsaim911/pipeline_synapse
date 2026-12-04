"""The explanation-committed hook that decouples the pipeline from personal storage."""

from unittest import mock

from api import explanation_events


def test_the_app_registers_personal_storage_as_a_listener():
    import api.main  # noqa: F401 - building the app must wire the listener

    assert "personal_snapshot" in explanation_events._listeners


def test_a_failing_listener_is_rolled_back_traced_and_never_raises():
    db = mock.Mock()
    calls = []

    def broken(_db, _row):
        raise OSError("disk busy")

    def healthy(_db, row):
        calls.append(row)

    with mock.patch.dict(explanation_events._listeners, {"broken": broken, "healthy": healthy}, clear=True), \
            mock.patch.object(explanation_events, "trace_stage") as trace:
        explanation_events.notify_explanation_committed(db, "row")

    db.rollback.assert_called_once()
    db.commit.assert_called_once()  # only the healthy listener commits
    trace.assert_called_once_with("broken", "failed", error_type="OSError")
    assert calls == ["row"]
