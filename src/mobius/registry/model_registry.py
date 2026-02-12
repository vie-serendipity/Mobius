"""ModelRegistry — metadata index for trained models."""

from __future__ import annotations

import logging
import time

import ray

logger = logging.getLogger(__name__)


def _safe_model_dir(model_name: str) -> str:
    """Convert model name to safe directory name."""
    return model_name.replace("/", "--")


@ray.remote
class ModelRegistry:
    """Metadata index for trained models stored on shared NFS."""

    def __init__(self, store_path: str):
        self._store_path = store_path
        self._models: dict[str, dict] = {}

    def register(
        self,
        model_id: str,
        path: str,
        metadata: dict | None = None,
    ) -> None:
        """Register a trained model."""
        self._models[model_id] = {
            "model_id": model_id,
            "path": path,
            "registered_at": time.time(),
            **(metadata or {}),
        }
        logger.info("Registered model: %s -> %s", model_id, path)

    def get(self, model_id: str) -> dict | None:
        """Return metadata for a specific model."""
        return self._models.get(model_id)

    def get_path(self, model_id: str) -> str | None:
        """Return the storage path for a specific model."""
        entry = self._models.get(model_id)
        return entry.get("path") if entry else None

    def get_latest(self, base_model: str) -> dict | None:
        """Return the most recently registered model for a base model."""
        models = self.list_models(base_model=base_model)
        return models[0] if models else None

    def get_latest_path(self, base_model: str) -> str | None:
        """Return the storage path of the most recently registered model."""
        latest = self.get_latest(base_model=base_model)
        return latest.get("path") if latest else None

    def list_models(self, base_model: str | None = None) -> list[dict]:
        """Return all registered models, newest first."""
        entries = list(self._models.values())
        if base_model:
            safe_name = _safe_model_dir(base_model)
            entries = [e for e in entries if e.get("base_model") == safe_name]
        entries.sort(key=lambda e: e["registered_at"], reverse=True)
        return entries

    def list_model_ids(self, base_model: str | None = None) -> list[str]:
        """Return all registered model IDs, newest first."""
        return [e["model_id"] for e in self.list_models(base_model=base_model)]
