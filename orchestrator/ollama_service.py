"""Shared Ollama lifecycle for the local backend.

One server is reused across explanations. A server Synapse did not start is
never stopped; a server Synapse did start lives until the backend shuts down.
Ollama itself unloads the model from VRAM after its keep-alive window, so an
idle server holds no GPU memory.
"""

from __future__ import annotations

import atexit
import logging
import os
import shutil
import subprocess
import threading
import time
from typing import Any, Callable, Optional

import requests
from llm_interface import OllamaClient

from synthesizer import TextSynthesisUnavailableError
from stage_tracing import trace_stage

logger = logging.getLogger(__name__)

DEFAULT_OLLAMA_URL = "http://localhost:11434"
DEFAULT_OLLAMA_MODEL = "mistral:latest"
DEFAULT_STARTUP_TIMEOUT_SECONDS = 30.0

_shared: Optional["OllamaService"] = None
_shared_lock = threading.Lock()


class OllamaUnavailableError(TextSynthesisUnavailableError):
    """Ollama is unreachable or does not have the configured model."""


class OllamaService:
    def __init__(
        self,
        *,
        start: Callable[[], Any],
        stop: Callable[[Any], None],
        base_url: str = DEFAULT_OLLAMA_URL,
        model: str = DEFAULT_OLLAMA_MODEL,
        startup_timeout: float = DEFAULT_STARTUP_TIMEOUT_SECONDS,
        poll_interval: float = 0.25,
    ) -> None:
        self._start = start
        self._stop = stop
        self._base_url = base_url.rstrip("/")
        self._model = model
        self._startup_timeout = startup_timeout
        self._poll_interval = poll_interval
        self._owned_process: Any = None
        self._model_confirmed = False
        self._model_warmed = False
        self._warm_thread: Optional[threading.Thread] = None
        self._lock = threading.Lock()

    @property
    def owns_process(self) -> bool:
        return self._owned_process is not None

    def _installed_models(self) -> Optional[list[str]]:
        """Return installed model names, or ``None`` if the server is unreachable."""
        try:
            response = requests.get(f"{self._base_url}/api/tags", timeout=3)
            if response.status_code != 200:
                return None
            payload = response.json()
        except (requests.exceptions.RequestException, ValueError):
            return None
        models = payload.get("models") if isinstance(payload, dict) else None
        if not isinstance(models, list):
            return None
        return [
            str(item.get("name") or item.get("model") or "")
            for item in models
            if isinstance(item, dict)
        ]

    def _process_exited(self) -> bool:
        poll = getattr(self._owned_process, "poll", None)
        return poll is not None and poll() is not None

    def _start_and_wait(self) -> list[str]:
        started_at = time.monotonic()
        if self._owned_process is None or self._process_exited():
            trace_stage("ollama_startup", "start")
            self._owned_process = self._start()
        deadline = time.monotonic() + self._startup_timeout
        while True:
            models = self._installed_models()
            if models is not None:
                # Losing a port race to another server is fine: it is not ours.
                if self._process_exited():
                    self._owned_process = None
                trace_stage(
                    "ollama_startup", "ready", started_at=started_at,
                    owns_process=self._owned_process is not None,
                )
                return models
            if self._process_exited():
                self._owned_process = None
                raise OllamaUnavailableError(
                    "The Ollama server exited during startup. Run 'ollama serve' "
                    "in a terminal to see the error."
                )
            if time.monotonic() >= deadline:
                raise OllamaUnavailableError(
                    f"Ollama did not respond at {self._base_url} within "
                    f"{self._startup_timeout:.0f} seconds."
                )
            time.sleep(self._poll_interval)

    def ensure_ready(self) -> None:
        """Reuse a running server or start one, and confirm the model exists."""
        with self._lock:
            models = self._installed_models()
            if models is None:
                self._model_confirmed = False
                models = self._start_and_wait()
            else:
                trace_stage(
                    "ollama_startup", "reused", owns_process=self.owns_process,
                )
            if self._model_confirmed:
                return
            if not any(
                name == self._model or name.startswith(f"{self._model}:")
                for name in models
            ):
                raise OllamaUnavailableError(
                    f"Ollama is running but model '{self._model}' is not installed. "
                    f"Install it with: ollama pull {self._model}"
                )
            self._model_confirmed = True
            trace_stage(
                "ollama_model", "ready", model=self._model,
                owns_process=self.owns_process,
            )

    @staticmethod
    def _configured_int(name: str, default: int, minimum: int) -> int:
        raw = os.environ.get(name, "").strip()
        try:
            value = int(raw) if raw else default
        except ValueError as exc:
            raise ValueError(f"{name} must be an integer") from exc
        if value < minimum:
            raise ValueError(f"{name} must be at least {minimum}")
        return value

    def warm_model(self) -> None:
        """Load Mistral with the same safe CPU/context policy used for inference."""
        self.ensure_ready()
        with self._lock:
            if self._model_warmed:
                return
            payload = {
                "model": self._model,
                "prompt": "",
                "stream": False,
                "keep_alive": os.environ.get("SYNAPSE_OLLAMA_KEEP_ALIVE", "5m"),
                "options": {
                    "num_batch": OllamaClient.DEFAULT_GENERATION_PARAMS["num_batch"],
                    "use_mmap": OllamaClient.DEFAULT_GENERATION_PARAMS["use_mmap"],
                    "num_gpu": self._configured_int("SYNAPSE_OLLAMA_NUM_GPU", 0, 0),
                    "num_ctx": self._configured_int("SYNAPSE_OLLAMA_NUM_CTX", 2048, 1),
                    "num_predict": 0,
                },
            }
            response = requests.post(
                f"{self._base_url}/api/generate",
                json=payload,
                timeout=(5, 120),
            )
            response.raise_for_status()
            self._model_warmed = True
        trace_stage(
            "ollama_model", "warmed", model=self._model,
            num_gpu=payload["options"]["num_gpu"],
            num_ctx=payload["options"]["num_ctx"],
        )

    def begin_warmup(self) -> None:
        """Start at most one best-effort predictive model load."""
        with self._lock:
            if self._model_warmed or (
                self._warm_thread is not None and self._warm_thread.is_alive()
            ):
                return
            thread = threading.Thread(
                target=self._warm_safely,
                name="synapse-mistral-warmup",
                daemon=True,
            )
            self._warm_thread = thread
            thread.start()

    def _warm_safely(self) -> None:
        try:
            self.warm_model()
        except Exception as exc:  # noqa: BLE001
            logger.warning("Predictive Mistral warm-up failed: %s", type(exc).__name__)
        finally:
            with self._lock:
                if self._warm_thread is threading.current_thread():
                    self._warm_thread = None

    def shutdown(self) -> None:
        """Stop only a server this service started."""
        with self._lock:
            process, self._owned_process = self._owned_process, None
            self._model_confirmed = False
            self._model_warmed = False
        if process is not None:
            self._stop(process)


def shared_ollama_service(
    start: Callable[[], Any], stop: Callable[[Any], None]
) -> OllamaService:
    """Return the process-wide service, creating it on first use."""
    global _shared
    with _shared_lock:
        if _shared is None:
            _shared = OllamaService(start=start, stop=stop)
            atexit.register(_shared.shutdown)
        return _shared


def shutdown_shared_ollama() -> None:
    with _shared_lock:
        service = _shared
    if service is not None:
        service.shutdown()


# ============================================================================
# Ollama process management (moved from orchestrator.py)
# ============================================================================

OLLAMA_PATH_ENV_VAR = "SYNAPSE_OLLAMA_PATH"


def resolve_ollama_executable() -> str:
    """Resolve Ollama without requiring its install directory on ``PATH``.

    An explicit configuration is authoritative: a bad ``SYNAPSE_OLLAMA_PATH``
    fails clearly instead of silently selecting a different installation.
    Otherwise use normal command discovery, followed by Ollama's standard
    per-user Windows install locations.
    """
    configured = os.environ.get(OLLAMA_PATH_ENV_VAR, "").strip().strip('"')
    if configured:
        configured = os.path.abspath(os.path.expanduser(os.path.expandvars(configured)))
        if os.path.isfile(configured):
            return configured
        raise RuntimeError(
            f"{OLLAMA_PATH_ENV_VAR} does not point to an Ollama executable: "
            f"{configured}"
        )

    discovered = shutil.which("ollama")
    if discovered:
        return discovered

    if os.name == "nt":
        local_app_data = os.environ.get("LOCALAPPDATA", "").strip()
        program_files = os.environ.get("ProgramFiles", "").strip()
        candidates = []
        if local_app_data:
            candidates.extend([
                os.path.join(local_app_data, "Programs", "Ollama", "ollama.exe"),
                os.path.join(local_app_data, "Ollama", "ollama.exe"),
            ])
        if program_files:
            candidates.append(os.path.join(program_files, "Ollama", "ollama.exe"))
        for candidate in candidates:
            if os.path.isfile(candidate):
                return candidate

    raise RuntimeError(
        "Ollama executable was not found. Set SYNAPSE_OLLAMA_PATH to the full "
        "executable path or install Ollama with: winget install Ollama.Ollama"
    )


def start_ollama():
    """
    Start an Ollama server owned by this backend.

    Returns:
        subprocess.Popen: Ollama process handle
    """
    logger.debug("[Ollama] Starting Ollama server...")
    try:
        executable = resolve_ollama_executable()
        process = subprocess.Popen(
            [executable, "serve"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            creationflags=subprocess.CREATE_NO_WINDOW if os.name == 'nt' else 0
        )
        logger.debug("[Ollama] Server started (PID: {})".format(process.pid))
        return process
    except RuntimeError:
        raise
    except FileNotFoundError as e:
        raise RuntimeError(f"Resolved Ollama executable could not be started: {e}") from e
    except Exception as e:
        raise RuntimeError(f"Failed to start Ollama: {e}")


def stop_ollama(process):
    """
    Stop an Ollama server this backend started, including its model runners.

    Only the given process tree is touched, so an Ollama started independently
    by the user keeps running.

    Args:
        process: subprocess.Popen handle from start_ollama()
    """
    if process is None:
        return

    logger.debug("[Ollama] Stopping Ollama server (PID: {})...".format(process.pid))

    try:
        if os.name == 'nt':
            subprocess.run(
                ["taskkill", "/F", "/T", "/PID", str(process.pid)],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL
            )
        else:
            process.terminate()
        try:
            process.wait(timeout=5)
            logger.debug("[Ollama] Server stopped")
        except subprocess.TimeoutExpired:
            logger.debug("[Ollama] Force killing server...")
            process.kill()
            process.wait()
            logger.debug("[Ollama] Server killed")

    except Exception as e:
        logger.debug(f"[Ollama] Error stopping server: {e}")


def get_ollama_service() -> OllamaService:
    """Return the process-wide Ollama service."""
    return shared_ollama_service(
        start=lambda: start_ollama(),
        stop=lambda process: stop_ollama(process),
    )
