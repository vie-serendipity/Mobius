"""SFT Trainer — supervised fine-tuning."""

from __future__ import annotations

import logging
import os
import time

import ray

from mobius.registry.model_registry import _safe_model_dir
from mobius.trainer.trainer import Trainer, TrainingContext

logger = logging.getLogger(__name__)


@ray.remote(num_gpus=1)
class SFTTrainer(Trainer):
    """Supervised fine-tuning with prompt+completion pairs."""

    def __init__(self, context: TrainingContext):
        super().__init__(context)

    async def train(self) -> str:
        samples = self._context.samples()
        if not samples:
            raise ValueError("No samples provided")

        self.load_model()

        from datasets import Dataset
        from trl import SFTConfig
        from trl import SFTTrainer as TRLSFTTrainer

        def format_sample(sample: dict) -> dict:
            if "messages" in sample:
                text = self._tokenizer.apply_chat_template(
                    sample["messages"], tokenize=False
                )
            else:
                text = f"{sample['prompt']}\n{sample.get('completion', '')}"
            return {"text": text}

        formatted = [format_sample(s) for s in samples]
        dataset = Dataset.from_list(formatted)

        # Build output path
        base_model = self._context.model_name()
        safe_name = _safe_model_dir(base_model)
        timestamp = int(time.time())
        model_id = f"{safe_name}_sft_{timestamp}"
        output_dir = os.path.join(
            self._context.model_store_path() or "/tmp/models",
            safe_name,
            f"sft_{timestamp}",
        )
        os.makedirs(output_dir, exist_ok=True)

        sft_config = SFTConfig(
            output_dir=output_dir,
            num_train_epochs=3,
            per_device_train_batch_size=4,
            gradient_accumulation_steps=4,
            max_seq_length=2048,
            learning_rate=2e-4,
            logging_steps=1,
            save_strategy="no",
            bf16=True,
        )

        trainer = TRLSFTTrainer(
            model=self._model,
            args=sft_config,
            train_dataset=dataset,
            processing_class=self._tokenizer,
        )

        trainer.train()

        # Save model
        self._model.save_pretrained(output_dir)
        self._tokenizer.save_pretrained(output_dir)

        # Register with model registry
        registry = ray.get_actor("model_registry")
        ray.get(
            registry.register.remote(
                model_id=model_id,
                path=output_dir,
                metadata={
                    "base_model": safe_name,
                    "method": "sft",
                    "num_samples": len(samples),
                },
            )
        )

        logger.info("Training complete: %s", model_id)
        return model_id
