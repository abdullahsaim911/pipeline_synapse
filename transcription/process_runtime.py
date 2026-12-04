"""Persistent, restartable process for video transcription models."""

from __future__ import annotations

import sys
from typing import Optional

from common.worker_client import ProcessWorkerClient, serve_stdio

DEFAULT_CALL_TIMEOUT_SECONDS = 3600.0
DEFAULT_SHUTDOWN_TIMEOUT_SECONDS = 5.0


def _run_worker(receive, send) -> None:
    from transcription.transcriber import TranscriptionEngine

    engine: Optional[TranscriptionEngine] = None
    try:
        while True:
            command, payload = receive()
            try:
                if command == "warm":
                    engine = engine or TranscriptionEngine(whisper_model="base")
                    engine.whisper_runner.load_model()
                    result = {"ready": True}
                elif command == "transcribe":
                    engine = engine or TranscriptionEngine(whisper_model="base")
                    result = engine.transcribe(
                        payload["input"], video_id=payload.get("video_id")
                    ).to_dict()
                elif command == "shutdown":
                    send(("ok", None))
                    return
                else:
                    raise ValueError(f"Unknown transcription worker command: {command}")
                send(("ok", result))
            except Exception as exc:  # noqa: BLE001
                send(("error", type(exc).__name__))
    except (EOFError, BrokenPipeError):
        return


def _worker_main() -> None:
    serve_stdio(_run_worker)


class TranscriptionProcessRuntime(ProcessWorkerClient):
    """Own one warm transcription process and restart it after a crash."""

    worker_module = "transcription.process_runtime"
    python_env_var = "SYNAPSE_PIPELINE_PYTHON"
    reader_thread_name = "synapse-transcription-ipc"
    worker_label = "Transcription worker"
    failure_prefix = "Transcription operation failed"

    def __init__(
        self,
        call_timeout: float = DEFAULT_CALL_TIMEOUT_SECONDS,
        python_executable: Optional[str] = None,
    ) -> None:
        super().__init__(call_timeout, python_executable)

    def warm(self) -> None:
        self.call("warm")

    def transcribe(self, input_source: str, video_id: Optional[str] = None) -> dict:
        result = self.call("transcribe", {"input": input_source, "video_id": video_id})
        if result.get("error"):
            raise RuntimeError("Video transcription failed")
        return result


if __name__ == "__main__" and "--worker" in sys.argv:
    _worker_main()
