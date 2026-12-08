"""Ollama lifecycle management (dissertation Section 5.1.1).

- Health check through the HTTP API (``GET /api/tags``), with a ``psutil``
  process check as fallback while the server is still starting.
- Automatic ``ollama serve`` when no server is running.
- Verification that the required models are pulled.
- Clean shutdown registered exactly once, and only for a server process that
  this application started itself (a user-managed Ollama is never killed).
"""

from __future__ import annotations

import atexit
import json
import logging
import os
import shutil
import subprocess
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field

import psutil

from src import config

logger = logging.getLogger(__name__)

REQUIRED_MODELS = (config.LLM_MODEL, config.EMBEDDING_MODEL)

# Module-level state survives Streamlit reruns (modules are imported once).
_started_process: subprocess.Popen | None = None
_shutdown_registered = False


@dataclass
class OllamaStatus:
    api_available: bool
    process_running: bool
    models: list[str] = field(default_factory=list)
    missing_models: list[str] = field(default_factory=list)
    started_by_app: bool = False
    error: str | None = None

    @property
    def ready(self) -> bool:
        return self.api_available and not self.missing_models

    def has_model(self, name: str) -> bool:
        return self.api_available and not find_missing_models(self.models, [name])


def _canonical_model_name(name: str) -> str:
    return name if ":" in name else f"{name}:latest"


def find_missing_models(available: list[str], required: list[str] | tuple[str, ...]) -> list[str]:
    """Return the required models that are not in ``available`` ("x" == "x:latest")."""
    have = {_canonical_model_name(m) for m in available if m}
    return [m for m in required if _canonical_model_name(m) not in have]


def list_models(base_url: str = config.OLLAMA_BASE_URL, timeout: float = 2.0) -> list[str]:
    """Return the names of the models pulled in the local Ollama server."""
    with urllib.request.urlopen(f"{base_url}/api/tags", timeout=timeout) as resp:
        payload = json.load(resp)
    return [m.get("name") or m.get("model") for m in payload.get("models", [])]


def is_api_available(base_url: str = config.OLLAMA_BASE_URL, timeout: float = 2.0) -> bool:
    try:
        list_models(base_url, timeout)
        return True
    except (urllib.error.URLError, OSError, ValueError):
        return False


def is_process_running() -> bool:
    """Fallback check: is any process named "ollama" alive?"""
    for proc in psutil.process_iter(["name"]):
        try:
            if "ollama" in (proc.info.get("name") or "").lower():
                return True
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            continue
    return False


def get_status(
    required: list[str] | tuple[str, ...] = REQUIRED_MODELS,
    base_url: str = config.OLLAMA_BASE_URL,
    timeout: float = 2.0,
) -> OllamaStatus:
    try:
        models = list_models(base_url, timeout)
    except (urllib.error.URLError, OSError, ValueError) as exc:
        return OllamaStatus(
            api_available=False,
            process_running=is_process_running(),
            missing_models=list(required),
            started_by_app=_started_process is not None,
            error=str(exc),
        )
    return OllamaStatus(
        api_available=True,
        process_running=True,
        models=models,
        missing_models=find_missing_models(models, required),
        started_by_app=_started_process is not None,
    )


def start_ollama() -> bool:
    """Launch ``ollama serve`` in the background. Returns False if not installed."""
    global _started_process
    if _started_process is not None and _started_process.poll() is None:
        return True
    executable = shutil.which("ollama")
    if not executable:
        logger.warning("Ollama executable not found in PATH.")
        return False
    creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0) if os.name == "nt" else 0
    # Keep the LLM and the embedding model loaded together (avoids reloading the
    # LLM after every query embedding on machines with little free RAM); values
    # already set by the user take precedence.
    env = {**os.environ}
    env.setdefault("OLLAMA_MAX_LOADED_MODELS", "2")
    env.setdefault("OLLAMA_KEEP_ALIVE", "15m")
    try:
        _started_process = subprocess.Popen(
            [executable, "serve"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            creationflags=creationflags,
            env=env,
        )
    except OSError as exc:
        logger.warning("Failed to start Ollama: %s", exc)
        return False
    _register_shutdown_once()
    return True


def _register_shutdown_once() -> None:
    global _shutdown_registered
    if not _shutdown_registered:
        atexit.register(stop_started_ollama)
        _shutdown_registered = True


def stop_started_ollama() -> None:
    """Terminate only the Ollama server process started by this application."""
    global _started_process
    proc = _started_process
    _started_process = None
    if proc is None or proc.poll() is not None:
        return
    try:
        proc.terminate()
        proc.wait(timeout=10)
    except Exception:  # noqa: BLE001 - best effort on shutdown
        proc.kill()


def ensure_ollama_running(wait_s: float = 20.0, base_url: str = config.OLLAMA_BASE_URL) -> OllamaStatus:
    """Make sure the Ollama API answers, starting the server if necessary."""
    if not is_api_available(base_url):
        if not is_process_running():
            start_ollama()
        deadline = time.monotonic() + wait_s
        while time.monotonic() < deadline and not is_api_available(base_url):
            time.sleep(0.5)
    return get_status(base_url=base_url)
