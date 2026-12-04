"""Owned process boundary for native Voice Control models on Windows."""

from __future__ import annotations

import sys
from typing import Any, Optional

from common.worker_client import ProcessWorkerClient, serve_stdio
from voice.catalog import ActionCatalog
from voice.schemas import InterpretRequest, InterpretResponse, TranscribeResponse
from voice.stt import AudioError
# Re-exported for tests that decode the frames this runtime writes.
from worker_protocol import read_frame as _read_frame  # noqa: F401

DEFAULT_CALL_TIMEOUT_SECONDS = 180.0
DEFAULT_SHUTDOWN_TIMEOUT_SECONDS = 5.0


def _as_dict(value: Any) -> dict:
    dump = getattr(value, "model_dump", None)
    return dump() if dump is not None else value.dict()


def _run_worker(receive, send) -> None:
    """Load and use native models on this child process's main thread."""
    from voice.interpret import Interpreter
    from voice.stt import Recognizer

    interpreter: Optional[Interpreter] = None
    recognizer: Optional[Recognizer] = None
    try:
        while True:
            command, payload = receive()
            try:
                if command == "warm_interpreter":
                    interpreter = interpreter or Interpreter()
                    interpreter.warm()
                    result = None
                elif command == "warm_recognizer":
                    recognizer = recognizer or Recognizer()
                    recognizer.warm()
                    result = None
                elif command == "transcribe":
                    recognizer = recognizer or Recognizer()
                    result = _as_dict(recognizer.transcribe(payload["data"], payload.get("language")))
                elif command == "interpret":
                    interpreter = interpreter or Interpreter()
                    result = _as_dict(interpreter.interpret(InterpretRequest(**payload)))
                elif command == "close_interpreter":
                    if interpreter is not None:
                        interpreter.close()
                        interpreter = None
                    result = None
                elif command == "close_recognizer":
                    if recognizer is not None:
                        recognizer.close()
                        recognizer = None
                    result = None
                elif command == "shutdown":
                    for model in (recognizer, interpreter):
                        if model is not None:
                            model.close()
                    send(("ok", None))
                    return
                else:
                    raise ValueError(f"Unknown voice worker command: {command}")
                send(("ok", result))
            except Exception as exc:  # noqa: BLE001
                send(("error", type(exc).__name__, str(exc)))
    except (EOFError, BrokenPipeError):
        return


def _stdio_worker_main() -> None:
    serve_stdio(_run_worker)


class VoiceProcessRuntime(ProcessWorkerClient):
    """One restartable, bounded child process shared by STT and interpretation."""

    worker_module = "voice.process_runtime"
    python_env_var = "SYNAPSE_VOICE_PYTHON"
    reader_thread_name = "synapse-voice-ipc"
    worker_label = "Voice model worker"
    failure_prefix = "Voice model operation failed"

    def __init__(
        self,
        call_timeout: float = DEFAULT_CALL_TIMEOUT_SECONDS,
        python_executable: Optional[str] = None,
    ) -> None:
        super().__init__(call_timeout, python_executable)

    def _error_from_response(self, response: tuple) -> Exception:
        # Audio validation messages are safe and shown to the learner.
        _, error_type, message = response
        if error_type == "AudioError":
            return AudioError(message)
        return super()._error_from_response(response)


class ProcessRecognizer:
    def __init__(self, runtime: VoiceProcessRuntime) -> None:
        self._runtime = runtime

    def warm(self) -> None:
        self._runtime.call("warm_recognizer")

    def transcribe(self, data: bytes, language: Optional[str] = None) -> TranscribeResponse:
        return TranscribeResponse(**self._runtime.call("transcribe", {"data": data, "language": language}))

    def close(self) -> None:
        self._runtime.call("close_recognizer")


class ProcessInterpreter:
    def __init__(self, runtime: VoiceProcessRuntime) -> None:
        self._runtime = runtime
        self.catalog = ActionCatalog.load()

    def warm(self) -> None:
        self._runtime.call("warm_interpreter")

    def interpret(self, request: InterpretRequest) -> InterpretResponse:
        return InterpretResponse(**self._runtime.call("interpret", _as_dict(request)))

    def close(self) -> None:
        self._runtime.call("close_interpreter")


if __name__ == "__main__" and "--worker" in sys.argv:
    _stdio_worker_main()
