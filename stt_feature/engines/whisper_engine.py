"""Whisper-based STT engine using faster-whisper (CTranslate2).

This engine provides fast, accurate transcription using OpenAI's Whisper model
optimised with CTranslate2. Defaults to ``large-v3-turbo`` for 3-6x lower latency.
"""
import logging

import numpy as np

from .base import STTEngine

logger = logging.getLogger(__name__)

# Single 30-second Whisper context window at 16 kHz
_WHISPER_WINDOW_SAMPLES = 30 * 16000


class WhisperEngine(STTEngine):
    """faster-whisper engine — fast multilingual transcription via CTranslate2."""

    name = "whisper"

    def __init__(
        self,
        model_id: str = "large-v3-turbo",
        device: str = "cuda",
        beam_size: int = 2,
        cpu_threads: int = 4,
    ) -> None:
        from faster_whisper import WhisperModel

        self.beam_size = max(1, beam_size)
        compute = "float16" if device == "cuda" else "int8"
        threads = max(1, cpu_threads) if device == "cpu" else 0

        logger.info(
            "Loading Whisper model '%s' on %s (%s, beam_size=%d)...",
            model_id,
            device,
            compute,
            self.beam_size,
        )
        try:
            self.model = WhisperModel(
                model_id,
                device=device,
                compute_type=compute,
                cpu_threads=threads,
            )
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
        """Transcribe pre-segmented VAD audio chunks with minimal decoding overhead."""
        if not chunks:
            return []

        texts: list[str] = []
        for i, c in enumerate(chunks, 1):
            logger.debug("Whisper: transcribing chunk %d/%d (%.1f s)", i, len(chunks), len(c) / 16000)
            try:
                segs, _ = self.model.transcribe(
                    c,
                    language=language,
                    beam_size=self.beam_size,
                    initial_prompt=prompt,
                    condition_on_previous_text=False,
                    vad_filter=False,  # VAD already performed upstream
                    # Skip generating internal timestamp tokens when chunk fits one 30s window
                    without_timestamps=(len(c) <= _WHISPER_WINDOW_SAMPLES),
                )
                texts.append(" ".join(s.text.strip() for s in segs).strip())
            except Exception as exc:
                logger.error("Whisper failed on chunk %d: %s", i, exc)
                texts.append("")  # don't crash the whole pipeline for one bad chunk
        return texts
