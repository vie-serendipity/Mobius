"""vLLM inference server — Ray actor wrapping OpenAI-compatible API server."""

from __future__ import annotations

import abc
import logging
import signal
import subprocess
import sys
import time

import httpx
import ray

logger = logging.getLogger(__name__)


class AbstractInferenceServer(abc.ABC):
    @abc.abstractmethod
    def get_url(self) -> str: ...

    @abc.abstractmethod
    def stop(self) -> None: ...

    @abc.abstractmethod
    def ready(self) -> bool: ...


@ray.remote(num_gpus=1)
class VLLMServer(AbstractInferenceServer):
    """Ray actor that starts a vLLM OpenAI-compatible server."""

    def __init__(self, model: str, host: str = "0.0.0.0", port: int = 8000):
        self.model = model
        self.host = host
        self.port = port
        self.process: subprocess.Popen | None = None
        self._start(model)

    def _start(self, model: str) -> None:
        cmd = [
            sys.executable,
            "-m",
            "vllm.entrypoints.openai.api_server",
            "--model",
            model,
            "--host",
            self.host,
            "--port",
            str(self.port),
            "--max-model-len",
            "8192",
        ]
        logger.info("Starting vLLM: %s", " ".join(cmd))
        self.process = subprocess.Popen(cmd, start_new_session=True)

    def get_url(self) -> str:
        ip = ray.util.get_node_ip_address()
        return f"http://{ip}:{self.port}"

    def ready(self, timeout: float = 300, interval: float = 2) -> bool:
        """Block until vLLM is ready or timeout."""
        url = f"http://localhost:{self.port}/health"
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            try:
                resp = httpx.get(url, timeout=5)
                if resp.status_code == 200:
                    logger.info("vLLM ready on port %d", self.port)
                    return True
            except httpx.ConnectError:
                pass
            time.sleep(interval)
        raise TimeoutError(f"vLLM not ready after {timeout}s")

    def stop(self) -> None:
        """Gracefully stop vLLM."""
        if not self.process:
            return
        pgid = self.process.pid
        try:
            import os

            os.killpg(pgid, signal.SIGTERM)
            self.process.wait(timeout=15)
            logger.info("vLLM stopped (pid=%d)", pgid)
        except (ProcessLookupError, ChildProcessError):
            pass
        except subprocess.TimeoutExpired:
            import os

            os.killpg(pgid, signal.SIGKILL)
            self.process.wait(timeout=5)
        finally:
            self.process = None

    def __del__(self):
        self.stop()

    def load_model(self, model: str, model_registry_actor: str | None = None) -> bool:
        """Replace the currently loaded model."""
        logger.info("Replacing model: %s -> %s", self.model, model)

        # Resolve model path from registry
        model_path = model
        if model_registry_actor:
            try:
                registry = ray.get_actor(model_registry_actor)
                model_path_from_registry = ray.get(registry.get_path.remote(model))
                if model_path_from_registry:
                    model_path = model_path_from_registry
                    logger.info("Resolved %s -> %s from registry", model, model_path)
            except Exception:
                pass

        self.stop()
        self.model = model
        self._start(model_path)

        try:
            self.ready()
            logger.info("Model %s loaded", model)
            return True
        except TimeoutError:
            logger.error("Failed to load model %s (timeout)", model)
            return False
