"""Orchestrator — collects conversations, judges consistency, generates training samples."""

from __future__ import annotations

import json
import logging
from collections import defaultdict

import httpx
import ray

from mobius.orchestrator.parser import RequestResponsePair, build_messages
from mobius.orchestrator.prompts import CONSISTENCY_JUDGMENT, SFT_SAMPLE_GENERATION

logger = logging.getLogger(__name__)


@ray.remote(max_concurrency=10)
class Orchestrator:
    """Central orchestrator actor.

    Collects (req, resp) pairs grouped by conversation, then:
      1. Judges each conversation for consistency.
      2. Generates training samples from inconsistent conversations.
      3. Triggers training with accumulated samples.
    """

    def __init__(
        self,
        inference_url: str | None = None,
        model: str | None = None,
        model_store_path: str | None = None,
    ) -> None:
        self._pairs: list[RequestResponsePair] = []
        self._conversations: dict[str, list[RequestResponsePair]] = defaultdict(list)
        self._training_samples: list[dict[str, str]] = []
        self._inference_url = inference_url
        self._model = model
        self._model_store_path = model_store_path
        self._http: httpx.AsyncClient | None = None

    # ── Collection ──────────────────────────────────────────────────────

    def on_request_response(self, pair: RequestResponsePair) -> None:
        """Called by TeeMiddleware after each completed request."""
        if not pair.path.endswith("/chat/completions"):
            return
        self._pairs.append(pair)
        if pair.conversation_id:
            self._conversations[pair.conversation_id].append(pair)

    # ── Queries ──────────────────────────────────────────────────────────

    def get_pair_count(self) -> int:
        return len(self._pairs)

    def get_conversation_count(self) -> int:
        return len(self._conversations)

    def get_training_samples(self) -> list[dict[str, str]]:
        return list(self._training_samples)

    # ── Analysis Pipeline ────────────────────────────────────────────────

    # TODO: Processing and training should be automated (e.g., triggered at night or by sample threshold)
    async def analyze_conversations(self, method: str = "sft") -> dict:
        """Judge consistency and generate training samples."""
        logger.info(
            "Analyzing %d conversations...",
            len(self._conversations),
        )

        results = {
            "total_conversations": len(self._conversations),
            "consistent": 0,
            "inconsistent": 0,
            "samples_generated": 0,
        }

        for conv_id, pairs in self._conversations.items():
            messages = build_messages(pairs)
            if not messages:
                continue

            conv_text = "\n".join(
                f"{m['role'].upper()}: {m['content']}" for m in messages
            )

            # Judge consistency
            raw = await self._llm_complete(
                CONSISTENCY_JUDGMENT.format(conversation=conv_text),
                max_tokens=256,
            )
            if not raw:
                continue

            try:
                judgment = json.loads(raw.strip())
            except json.JSONDecodeError:
                continue

            is_consistent = judgment.get("is_consistent", True) is True
            if is_consistent:
                results["consistent"] += 1
                continue

            results["inconsistent"] += 1

            # Generate training samples
            raw = await self._llm_complete(
                SFT_SAMPLE_GENERATION.format(conversation=conv_text)
            )
            if not raw:
                continue

            try:
                samples = json.loads(raw.strip())
            except json.JSONDecodeError:
                continue

            if isinstance(samples, dict):
                samples = [samples]
            if not isinstance(samples, list):
                continue

            for s in samples:
                if "prompt" in s and "completion" in s:
                    self._training_samples.append(s)
                    results["samples_generated"] += 1

        self._pairs.clear()
        self._conversations.clear()
        return results

    # ── Training ──────────────────────────────────────────────────────────

    async def train(self) -> dict[str, str]:
        """Run training with accumulated samples."""
        samples = self.get_training_samples()
        if not samples:
            return {"success": "False", "message": "No training samples available"}

        from mobius.trainer.sft import SFTTrainer
        from mobius.trainer.trainer import TrainingContext

        context = TrainingContext(
            model_name=self._model,
            samples=samples,
            model_store_path=self._model_store_path,
        )

        trainer = SFTTrainer.remote(context=context)
        try:
            model_id = await trainer.train.remote()
            return {
                "success": "True",
                "model_id": model_id,
            }
        except Exception as e:
            logger.exception("Training failed: %s", e)
            return {"success": "False", "message": str(e)}

    # ── LLM helpers ───────────────────────────────────────────────────────

    async def _llm_complete(self, prompt: str, max_tokens: int = 1024) -> str | None:
        """Single-turn completion via the inference service."""
        if not self._inference_url:
            return None
        if self._http is None:
            self._http = httpx.AsyncClient(timeout=60.0)
        try:
            resp = await self._http.post(
                f"{self._inference_url}/v1/chat/completions",
                json={
                    "model": self._model,
                    "messages": [{"role": "user", "content": prompt}],
                    "max_tokens": max_tokens,
                },
            )
            resp.raise_for_status()
            return resp.json()["choices"][0]["message"]["content"]
        except Exception:
            logger.exception("LLM call failed")
            return None
