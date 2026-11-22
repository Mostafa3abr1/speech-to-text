"""Load audio as 16 kHz mono and split it at silences (VAD)."""
import logging
import threading
from pathlib import Path

import librosa
import numpy as np
import torch
from silero_vad import get_speech_timestamps, load_silero_vad

from config import SUPPORTED_FORMATS, MAX_FILE_SIZE_MB

logger = logging.getLogger(__name__)

SR = 16000

# Thread-safe lazy loading of the VAD model
_vad_lock = threading.Lock()
_vad = None


def _get_vad():
    """Return the Silero VAD model, loading it once in a thread-safe manner."""
    global _vad
    if _vad is None:
        with _vad_lock:
            if _vad is None:  # double-check after acquiring lock
                logger.info("Loading Silero VAD model...")
                _vad = load_silero_vad()
                logger.info("Silero VAD model loaded.")
    return _vad


def validate_audio_file(path: str) -> Path:
    """Validate that the audio file exists, has a supported format, and is not too large.

    Returns the resolved Path on success; raises FileNotFoundError or ValueError otherwise.
    """
    p = Path(path).resolve()
    if not p.exists():
        raise FileNotFoundError(f"Audio file not found: {p}")
    if p.suffix.lower() not in SUPPORTED_FORMATS:
        raise ValueError(
            f"Unsupported audio format '{p.suffix}'. "
            f"Supported: {', '.join(sorted(SUPPORTED_FORMATS))}"
        )
    size_mb = p.stat().st_size / (1024 * 1024)
    if size_mb > MAX_FILE_SIZE_MB:
        raise ValueError(
            f"File is too large ({size_mb:.1f} MB). Maximum allowed: {MAX_FILE_SIZE_MB} MB."
        )
    return p


def _load_with_av(path: str, target_sr: int = 16000) -> np.ndarray:
    """Decode audio using PyAV (supports webm, opus, mp3, etc. without external ffmpeg)."""
    import av

    with av.open(path) as container:
        if not container.streams.audio:
            raise ValueError("No audio streams found in file.")
        stream = container.streams.audio[0]
        resampler = av.AudioResampler(format="fltp", layout="mono", rate=target_sr)
        chunks = []
        for frame in container.decode(stream):
            resampled = resampler.resample(frame)
            if resampled:
                for r_frame in resampled:
                    chunks.append(r_frame.to_ndarray()[0])
        flushed = resampler.resample(None)
        if flushed:
            for r_frame in flushed:
                chunks.append(r_frame.to_ndarray()[0])
        if not chunks:
            return np.array([], dtype=np.float32)
        return np.concatenate(chunks).astype(np.float32)


def load_audio(path: str) -> np.ndarray:
    """Load an audio file as a 16 kHz mono float32 numpy array.

    Uses PyAV first (supports webm, opus, m4a, mp3, wav without external ffmpeg),
    falling back to librosa/soundfile.

    Raises FileNotFoundError if the file doesn't exist, ValueError for unsupported formats,
    and RuntimeError if the audio cannot be decoded.
    """
    validated = validate_audio_file(path)
    audio = None
    last_err = None

    # Method 1: PyAV (built-in FFmpeg decoders, handles browser webm/opus reliably)
    try:
        audio = _load_with_av(str(validated), target_sr=SR)
    except Exception as exc:
        last_err = exc
        logger.debug("PyAV decode failed for '%s': %s", validated.name, exc)

    # Method 2: librosa fallback
    if audio is None:
        try:
            audio, _ = librosa.load(str(validated), sr=SR, mono=True)
            audio = audio.astype(np.float32)
        except Exception as exc:
            err_msg = str(exc) or str(last_err) or "No suitable decoder available"
            raise RuntimeError(f"Failed to decode audio file '{validated.name}': {err_msg}") from exc

    if audio.size == 0:
        raise ValueError(f"Audio file '{validated.name}' is empty (0 samples after loading).")

    duration = len(audio) / SR
    logger.info("Loaded '%s': %.1f s, %d samples", validated.name, duration, len(audio))
    return audio


def split_speech(
    audio: np.ndarray,
    max_chunk_s: float = 25.0,
    min_speech_ms: int = 250,
    pad_s: float = 0.25,
) -> list[tuple[float, float]]:
    """Return (start_s, end_s) spans that contain speech, each <= max_chunk_s.

    Uses Silero VAD for voice activity detection, then merges neighbouring
    short spans so chunks carry enough context for accurate transcription.
    """
    vad = _get_vad()

    spans = get_speech_timestamps(
        torch.from_numpy(audio),
        vad,
        sampling_rate=SR,
        return_seconds=True,
        min_speech_duration_ms=min_speech_ms,
        max_speech_duration_s=max_chunk_s,
    )

    if not spans:
        logger.warning("VAD detected no speech in the audio.")
        return []

    # Merge neighbouring short spans so chunks are not tiny (more context = better accuracy)
    merged: list[list[float]] = []
    for s in spans:
        if merged and s["start"] - merged[-1][1] <= 0.6 and s["end"] - merged[-1][0] <= max_chunk_s:
            merged[-1][1] = s["end"]
        else:
            merged.append([s["start"], s["end"]])

    total = len(audio) / SR
    result = [(max(0.0, a - pad_s), min(total, b + pad_s)) for a, b in merged]
    logger.info("VAD found %d speech segments (from %d raw spans)", len(result), len(spans))
    return result


def cut(audio: np.ndarray, span: tuple[float, float]) -> np.ndarray:
    """Extract a time span from an audio array."""
    return audio[int(span[0] * SR) : int(span[1] * SR)]
