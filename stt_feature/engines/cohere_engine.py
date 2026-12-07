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

    Uses the HuggingFace ``automatic-speech-recognition`` pipeline with
    length-sorted batched inference under ``torch.inference_mode()``.
    """

    name = "cohere"

    def __init__(self, model_id: str, device: str = "cuda", batch_size: int = 8) -> None:
        import torch
        from transformers import pipeline

        self.batch_size = max(1, batch_size)
        self._torch = torch
        dtype = torch.float16 if device == "cuda" else torch.float32
        device_id = 0 if device == "cuda" else -1

        logger.info(
            "Loading Cohere model '%s' on %s (batch_size=%d)...",
            model_id,
            device,
            self.batch_size,
        )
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
        """Transcribe audio chunks in length-sorted batches to minimise padding waste."""
        if not chunks:
            return []

        # Sort chunks by sample length when batching so similar lengths share batches
        if len(chunks) > 1 and self.batch_size > 1:
            order = sorted(range(len(chunks)), key=lambda idx: len(chunks[idx]))
        else:
            order = list(range(len(chunks)))

        sorted_inputs = [{"raw": chunks[idx], "sampling_rate": SR} for idx in order]
        logger.debug(
            "Cohere: transcribing %d chunks (batch_size=%d)",
            len(sorted_inputs),
            self.batch_size,
        )

        with self._torch.inference_mode():
            try:
                out = self.pipe(sorted_inputs, batch_size=self.batch_size)
                results = [""] * len(chunks)
                for orig_idx, item in zip(order, out):
                    results[orig_idx] = item["text"].strip()
                return results
            except Exception as exc:
                logger.error("Cohere batch transcription failed: %s", exc)
                logger.info("Retrying chunks individually...")
                texts: list[str] = []
                for i, c in enumerate(chunks, 1):
                    try:
                        res = self.pipe([{"raw": c, "sampling_rate": SR}], batch_size=1)
                        texts.append(res[0]["text"].strip())
                    except Exception as chunk_exc:
                        logger.error("Cohere failed on chunk %d: %s", i, chunk_exc)
                        texts.append("")
                return texts
