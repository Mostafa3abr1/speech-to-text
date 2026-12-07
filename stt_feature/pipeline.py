"""Entry points for the feature: transcribe(path) and transcribe_bytes(data)."""
import logging
import time

import numpy as np

from audio import cut, load_audio, load_audio_bytes, split_speech, validate_audio_bytes, validate_audio_file
from config import Config
from engines import build_engine
from engines.base import Result, Segment, STTEngine
from postprocess import clean, load_glossary

logger = logging.getLogger(__name__)


def _transcribe_waveform(
    audio: np.ndarray,
    source_name: str,
    cfg: Config,
    engine: STTEngine | None,
    t0: float,
) -> Result:
    """Shared VAD -> STT engine -> postprocess pipeline for loaded 16 kHz mono audio."""
    engine = engine or build_engine(cfg)
    glossary = load_glossary(cfg.glossary_path)

    spans = split_speech(audio, cfg.max_chunk_s, cfg.min_speech_ms, cfg.pad_s)
    if not spans:
        logger.warning("No speech detected in '%s'", source_name)
        return Result(engine=engine.name, segments=[])

    logger.info("Transcribing %d speech segments...", len(spans))
    texts = engine.transcribe_chunks(
        [cut(audio, s) for s in spans],
        language=cfg.language,
        prompt=cfg.initial_prompt,
    )

    segments: list[Segment] = []
    for (start, end), text in zip(spans, texts):
        cleaned = clean(text, glossary)
        if cleaned:
            segments.append(Segment(start, end, cleaned))

    elapsed = time.perf_counter() - t0
    logger.info(
        "Transcription complete: %d segments, %d chars, %.2f s elapsed",
        len(segments),
        sum(len(s.text) for s in segments),
        elapsed,
    )
    return Result(engine=engine.name, segments=segments)


def transcribe(
    path: str,
    cfg: Config | None = None,
    engine: STTEngine | None = None,
) -> Result:
    """Full transcription pipeline from a file path on disk."""
    cfg = cfg or Config()
    cfg.validate()

    validate_audio_file(path)
    logger.info("Starting transcription of '%s' with engine '%s'", path, cfg.engine)
    t0 = time.perf_counter()

    audio = load_audio(path)
    return _transcribe_waveform(audio, path, cfg, engine, t0)


def transcribe_bytes(
    data: bytes,
    filename: str = "audio.wav",
    cfg: Config | None = None,
    engine: STTEngine | None = None,
) -> Result:
    """Full transcription pipeline directly from in-memory bytes (zero temp-file I/O)."""
    cfg = cfg or Config()
    cfg.validate()

    validate_audio_bytes(data, filename)
    logger.info("Starting in-memory transcription of '%s' with engine '%s'", filename, cfg.engine)
    t0 = time.perf_counter()

    audio = load_audio_bytes(data, filename)
    return _transcribe_waveform(audio, filename, cfg, engine, t0)
