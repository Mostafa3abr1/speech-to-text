"""Whisper-based STT engine using faster-whisper (CTranslate2).

This engine provides fast, accurate transcription using OpenAI's Whisper model
optimised with CTranslate2. Supports all Whisper model sizes and both CPU and GPU.
"""
import logging

import numpy as np

from .base import STTEngine

logger = logging.getLogger(__name__)


class WhisperEngine(STTEngine):
    """faster-whisper engine — good baseline for many languages.

    Uses CTranslate2 under the hood for up to 4× faster inference than vanilla Whisper.
    Supports word-level timestamps and language detection.
    """

    name = "whisper"

    def __init__(self, model_id: str = "large-v3", device: str = "cuda") -> None:
        from faster_whisper import WhisperModel

        compute = "float16" if device == "cuda" else "int8"
        logger.info("Loading Whisper model '%s' on %s (%s)...", model_id, device, compute)
        try:
            self.model = WhisperModel(model_id, device=device, compute_type=compute)
        except Exception as exc:
            raise RuntimeError(
                f"Failed to load Whisper model '{model_id}' on {device}: {exc}"
            ) from exc
        logger.info("Whisper model loaded successfully.")

    def transcribe_chunks(
        self,
        chunks: list[np.ndarray],
        language: str | None = None,
        prompt: str | None = None,
    ) -> list[str]:
        """Transcribe audio chunks sequentially with Whisper.

        Note: faster-whisper does not support batch inference natively,
        so chunks are processed one at a time.
        """
        texts: list[str] = []
        for i, c in enumerate(chunks, 1):
            logger.debug("Whisper: transcribing chunk %d/%d (%.1f s)", i, len(chunks), len(c) / 16000)
            try:
                segs, _ = self.model.transcribe(
                    c,
                    language=language,
                    beam_size=5,
                    initial_prompt=prompt,
                    condition_on_previous_text=False,
                    vad_filter=False,  # we already did VAD upstream
                )
                texts.append(" ".join(s.text.strip() for s in segs).strip())
            except Exception as exc:
                logger.error("Whisper failed on chunk %d: %s", i, exc)
                texts.append("")  # don't crash the whole pipeline for one bad chunk
        return texts
