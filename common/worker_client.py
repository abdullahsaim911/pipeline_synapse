"""Owned, restartable model-worker child processes.

The API keeps native model libraries (faster-whisper, sentence-transformers,
...) out of its own process: each feature runs one persistent child Python
started as ``python -m <worker_module> --worker`` and talks to it with the
framed pickle protocol in ``worker_protocol``. ``ProcessWorkerClient`` is the
parent side; ``serve_stdio`` is the child side.

Subclasses set the class attributes and add their typed operations, e.g.
``TranscriptionProcessRuntime.transcribe`` or ``VoiceProcessRuntime`` used by
``ProcessRecognizer``.
"""

from __future__ import annotations

import logging
import queue
import subprocess
import sys
import threading
from typing import Any, Callable, Optional

from runtime_interpreters import resolve_python
from worker_protocol import read_frame, write_frame

DEFAULT_SHUTDOWN_TIMEOUT_SECONDS = 5.0


def serve_stdio(run_worker: Callable[[Callable[[], Any], Callable[[Any], None]], None]) -> None:
    """Child-process entry point: serve framed commands on stdin/stdout.

    Ordinary prints from model libraries go to stderr so they cannot corrupt
    the protocol stream.
    """
    protocol_output = sys.stdout.buffer
    sys.stdout = sys.stderr
    run_worker(
        lambda: read_frame(sys.stdin.buffer),
        lambda value: write_frame(protocol_output, value),
    )


class ProcessWorkerClient:
    """One persistent child process; restarted on the next call after a crash."""

    #: ``python -m`` target that runs the child, e.g. "voice.process_runtime".
    worker_module: str = ""
    #: Environment variable naming the child's isolated Python interpreter.
    python_env_var: str = ""
    #: Name of the response-reader thread.
    reader_thread_name: str = "synapse-worker-ipc"
    #: Used in log lines and exception messages.
    worker_label: str = "Model worker"
    failure_prefix: str = "Model operation failed"

    def __init__(self, call_timeout: float, python_executable: Optional[str] = None) -> None:
        self._call_timeout = call_timeout
        self._python_executable = python_executable
        self._call_lock = threading.Lock()
        self._state_lock = threading.Lock()
        self._process: Optional[subprocess.Popen] = None
        self._responses: Optional[queue.Queue] = None
        self._reader: Optional[threading.Thread] = None

    @property
    def running(self) -> bool:
        with self._state_lock:
            return self._process is not None and self._process.poll() is None

    def start(self) -> None:
        """Start the child now (otherwise it starts on the first call)."""
        with self._call_lock, self._state_lock:
            self._start_locked()

    def _start_locked(self) -> None:
        if self._process is not None and self._process.poll() is None:
            return
        self._discard_locked()
        python_executable = self._python_executable or resolve_python(self.python_env_var)
        process = subprocess.Popen(
            [python_executable, "-m", self.worker_module, "--worker"],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=None,
            bufsize=0,
        )
        responses: queue.Queue = queue.Queue()
        reader = threading.Thread(
            target=self._read_responses,
            args=(process, responses),
            name=self.reader_thread_name,
            daemon=True,
        )
        reader.start()
        self._process, self._responses, self._reader = process, responses, reader

    @staticmethod
    def _read_responses(process: subprocess.Popen, responses: queue.Queue) -> None:
        try:
            while True:
                responses.put((True, read_frame(process.stdout)))
        except (EOFError, OSError) as exc:
            responses.put((False, exc))

    def _discard_locked(self) -> None:
        process = self._process
        if process is not None:
            for stream in (process.stdin, process.stdout):
                if stream is not None:
                    try:
                        stream.close()
                    except OSError:
                        pass
        reader = self._reader
        if reader is not None and reader is not threading.current_thread():
            reader.join(timeout=0.2)
        if process is not None:
            try:
                process.wait(timeout=0)  # reap an exited child; never blocks
            except subprocess.TimeoutExpired:
                pass
        self._process = self._responses = self._reader = None

    def _terminate_locked(self) -> None:
        process = self._process
        if process is not None and process.poll() is None:
            process.terminate()
            try:
                process.wait(timeout=DEFAULT_SHUTDOWN_TIMEOUT_SECONDS)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait(timeout=DEFAULT_SHUTDOWN_TIMEOUT_SECONDS)
        self._discard_locked()

    def _error_from_response(self, response: tuple) -> Exception:
        """Exception for an ("error", type_name, ...) frame; child details stay private."""
        return RuntimeError(f"{self.failure_prefix}: {response[1]}")

    def call(self, command: str, payload: Any = None) -> Any:
        with self._call_lock:
            with self._state_lock:
                self._start_locked()
                process, responses = self._process, self._responses
            assert process is not None and process.stdin is not None and responses is not None
            try:
                write_frame(process.stdin, (command, payload))
                valid, response = responses.get(timeout=self._call_timeout)
                if not valid:
                    raise response
            except (BrokenPipeError, EOFError, OSError, queue.Empty) as exc:
                exit_code = process.poll()
                with self._state_lock:
                    self._terminate_locked()
                # Log under the subclass's module (e.g. voice.process_runtime):
                # the console filter only passes known Synapse namespaces.
                logging.getLogger(type(self).__module__).warning(
                    "%s failed during %s (exit=%s)", self.worker_label, command, exit_code
                )
                raise RuntimeError(f"{self.worker_label} is unavailable") from exc
            if response[0] == "ok":
                return response[1]
            raise self._error_from_response(response)

    def stop(self, timeout: float = DEFAULT_SHUTDOWN_TIMEOUT_SECONDS) -> bool:
        """Ask the child to exit; terminate it if busy or unresponsive. True if clean."""
        acquired = self._call_lock.acquire(timeout=max(0.0, timeout))
        if not acquired:
            with self._state_lock:
                self._terminate_locked()
            return False
        try:
            with self._state_lock:
                process, responses = self._process, self._responses
                if process is None:
                    return True
                clean = True
                if process.poll() is None and process.stdin is not None and responses is not None:
                    try:
                        write_frame(process.stdin, ("shutdown", None))
                        valid, _ = responses.get(timeout=max(0.0, timeout))
                        clean = valid
                    except (BrokenPipeError, EOFError, OSError, queue.Empty):
                        clean = False
                try:
                    process.wait(timeout=max(0.0, timeout) if clean else 0)
                except subprocess.TimeoutExpired:
                    clean = False
                if process.poll() is None:
                    self._terminate_locked()
                else:
                    self._discard_locked()
                return clean
        finally:
            self._call_lock.release()
