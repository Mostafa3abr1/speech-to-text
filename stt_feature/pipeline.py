"""The single entry point for the feature: transcribe(path) → Result."""
import logging
import time

from audio import cut, load_audio, split_speech, validate_audio_file
from config import Config
from engines import build_engine
from engines.base import Result, Segment, STTEngine
from postprocess import clean, load_glossary

logger = logging.getLogger(__name__)


def transcribe(
    path: str,
    cfg: Config | None = None,
    engine: STTEngine | None = None,
) -> Result:
    """Full transcription pipeline: validate → load → VAD → engine → postprocess.

    Args:
        path: Path to the audio file.
        cfg: Configuration object (created with defaults if not provided).
        engine: Pre-built engine instance (built from config if not provided).

    Returns:
        A Result containing the engine name and timed transcript segments.

    Raises:
        FileNotFoundError: If the audio file does not exist.
        ValueError: If the audio format is unsupported or the file is too large.
        RuntimeError: If the audio cannot be decoded or the engine fails.
    """
    cfg = cfg or Config()
    cfg.validate()

    # Step 1: Validate input file
    validate_audio_file(path)
    logger.info("Starting transcription of '%s' with engine '%s'", path, cfg.engine)
    t0 = time.perf_counter()

    # Step 2: Build engine (lazy, so the model loads only when needed)
    engine = engine or build_engine(cfg)
    glossary = load_glossary(cfg.glossary_path)

    # Step 3: Load and chunk audio
    audio = load_audio(path)
    spans = split_speech(audio, cfg.max_chunk_s, cfg.min_speech_ms, cfg.pad_s)

    if not spans:
        logger.warning("No speech detected in '%s'", path)
        return Result(engine=engine.name, segments=[])

    # Step 4: Transcribe chunks
    logger.info("Transcribing %d speech segments...", len(spans))
    texts = engine.transcribe_chunks(
        [cut(audio, s) for s in spans], language=cfg.language
    )

    # Step 5: Post-process and assemble result
    segments: list[Segment] = []
    for (start, end), text in zip(spans, texts):
        text = clean(text, glossary)
        if text:
            segments.append(Segment(start, end, text))

    elapsed = time.perf_counter() - t0
    logger.info(
        "Transcription complete: %d segments, %d chars, %.1f s elapsed",
        len(segments),
        sum(len(s.text) for s in segments),
        elapsed,
    )
    return Result(engine=engine.name, segments=segments)
