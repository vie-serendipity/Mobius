"""Trainer — abstract base for model fine-tuning."""

from __future__ import annotations

import abc
import logging

import ray

logger = logging.getLogger(__name__)


class TrainingContext(dict):
    """Training context containing model info and samples."""

    def model_name(self) -> str:
        name = self.get("model_name")
        if not name:
            raise ValueError("model_name required")
        return name

    def model_store_path(self) -> str | None:
        return self.get("model_store_path")

    def samples(self) -> list[dict] | None:
        return self.get("samples")


class Trainer(abc.ABC):
    """Abstract trainer."""

    def __init__(self, context: TrainingContext):
        self._context = context
        self._model = None
        self._tokenizer = None

    def load_model(self) -> None:
        """Load model and tokenizer from registry or ModelScope."""
        if self._model is not None:
            return

        from transformers import AutoModelForCausalLM, AutoTokenizer

        model_path = self._resolve_model_path()
        logger.info("Loading model from: %s", model_path)

        self._tokenizer = AutoTokenizer.from_pretrained(
            model_path, trust_remote_code=True
        )
        if self._tokenizer.pad_token is None:
            self._tokenizer.pad_token = self._tokenizer.eos_token

        self._model = AutoModelForCausalLM.from_pretrained(
            model_path,
            trust_remote_code=True,
            torch_dtype="auto",
            device_map="auto",
        )

    def _resolve_model_path(self) -> str:
        """Find model path: registry first, then ModelScope."""
        model_name = self._context.model_name()

        try:
            registry = ray.get_actor("model_registry")
            latest_path = ray.get(
                registry.get_latest_path.remote(base_model=model_name)
            )
            if latest_path:
                return latest_path
        except Exception:
            pass

        from modelscope import snapshot_download

        logger.info("Downloading from ModelScope: %s", model_name)
        return snapshot_download(model_name)

    @abc.abstractmethod
    async def train(self) -> str:
        """Train and return model_id."""
        ...
