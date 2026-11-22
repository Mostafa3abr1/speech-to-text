"""Cohere Transcribe STT engine via HuggingFace Transformers.

This engine wraps Cohere's Arabic-specialised ASR model and provides
excellent accuracy for Egyptian Arabic and Arabic-English code-switching.

.. warning::
    This engine requires ``trust_remote_code=True`` because Cohere's model
    includes custom modelling code hosted on HuggingFace. Only use model IDs
    from sources you trust (e.g. the official CohereLabs organisation).
"""
import logging

import numpy as np

from .base import STTEngine

logger = logging.getLogger(__name__)

SR = 16000


class CohereEngine(STTEngine):
    """Cohere Transcribe — best for Egyptian Arabic + English code-switching.

    Uses the HuggingFace ``automatic-speech-recognition`` pipeline with batched
    inference. Does NOT provide word-level timestamps, so SRT timing is per
    speech chunk only.
    """

    name = "cohere"

    def __init__(self, model_id: str, device: str = "cuda", batch_size: int = 8) -> None:
        import torch
        from transformers import pipeline

        self.batch_size = batch_size
        dtype = torch.float16 if device == "cuda" else torch.float32
        device_id = 0 if device == "cuda" else -1

        logger.info("Loading Cohere model '%s' on %s...", model_id, device)
        try:
            self.pipe = pipeline(
                "automatic-speech-recognition",
                model=model_id,
                device=device_id,
                torch_dtype=dtype,
                # SECURITY NOTE: trust_remote_code is required by Cohere's model
                # architecture. Only use model IDs from trusted sources.
                trust_remote_code=True,
            )
        except Exception as exc:
            raise RuntimeError(
                f"Failed to load Cohere model '{model_id}' on {device}: {exc}"
            ) from exc
        logger.info("Cohere model loaded successfully.")

    def transcribe_chunks(
        self,
        chunks: list[np.ndarray],
        language: str | None = None,
        prompt: str | None = None,
    ) -> list[str]:
        """Transcribe audio chunks in batches using the HuggingFace pipeline."""
        if not chunks:
            return []

        inputs = [{"raw": c, "sampling_rate": SR} for c in chunks]
        logger.debug("Cohere: transcribing %d chunks (batch_size=%d)", len(inputs), self.batch_size)

        try:
            out = self.pipe(inputs, batch_size=self.batch_size)
            return [o["text"].strip() for o in out]
        except Exception as exc:
            logger.error("Cohere batch transcription failed: %s", exc)
            # Fall back to one-by-one so partial results are still returned
            logger.info("Retrying chunks individually...")
            texts: list[str] = []
            for i, inp in enumerate(inputs, 1):
                try:
                    result = self.pipe([inp], batch_size=1)
                    texts.append(result[0]["text"].strip())
                except Exception as chunk_exc:
                    logger.error("Cohere failed on chunk %d: %s", i, chunk_exc)
                    texts.append("")
            return texts
