"""Load audio as 16 kHz mono and split it at silences (VAD)."""
import io
import logging
import threading
from pathlib import Path
from typing import BinaryIO

import librosa
import numpy as np
import soundfile as sf
import torch
from silero_vad import get_speech_timestamps, load_silero_vad

from config import SUPPORTED_FORMATS, MAX_FILE_SIZE_MB

logger = logging.getLogger(__name__)

SR = 16000
_FAST_SF_EXTS = {".wav", ".flac", ".ogg"}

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


def validate_audio_bytes(data: bytes, filename: str = "audio.wav") -> str:
    """Validate in-memory audio payload format and size. Returns normalized suffix."""
    suffix = Path(filename or "audio.wav").suffix.lower()
    if suffix not in SUPPORTED_FORMATS:
        raise ValueError(
            f"Unsupported audio format '{suffix}'. "
            f"Supported: {', '.join(sorted(SUPPORTED_FORMATS))}"
        )
    size_mb = len(data) / (1024 * 1024)
    if size_mb > MAX_FILE_SIZE_MB:
        raise ValueError(
            f"File is too large ({size_mb:.1f} MB). Maximum allowed: {MAX_FILE_SIZE_MB} MB."
        )
    if not data:
        raise ValueError(f"Audio payload '{filename}' is empty (0 bytes).")
    return suffix


def _try_fast_soundfile(source: str | BinaryIO, suffix: str, target_sr: int = SR) -> np.ndarray | None:
    """Fast-path for uncompressed/libsndfile formats already at target_sr (e.g. 16 kHz mic WAV).

    Reads the whole buffer in a single C call with zero resampler setup.
    Returns None if resampling or another decoder is needed.
    """
    if suffix not in _FAST_SF_EXTS:
        return None
    try:
        info = sf.info(source)
        if info.samplerate != target_sr:
            return None
        if hasattr(source, "seek"):
            source.seek(0)
        audio, _ = sf.read(source, dtype="float32", always_2d=False)
        if audio.ndim == 2:
            audio = audio.mean(axis=1, dtype=np.float32)
        return np.ascontiguousarray(audio, dtype=np.float32)
    except Exception as exc:
        logger.debug("Fast soundfile read skipped: %s", exc)
        if hasattr(source, "seek"):
            source.seek(0)
        return None


def _load_with_av(source: str | BinaryIO, target_sr: int = SR) -> np.ndarray:
    """Decode & resample audio using PyAV (built-in FFmpeg C libraries)."""
    import av

    if hasattr(source, "seek"):
        source.seek(0)

    with av.open(source) as container:
        if not container.streams.audio:
            raise ValueError("No audio streams found in file.")
        stream = container.streams.audio[0]
        resampler = av.AudioResampler(format="fltp", layout="mono", rate=target_sr)
        chunks: list[np.ndarray] = []
        for frame in container.decode(stream):
            resampled = resampler.resample(frame)
            if resampled:
                chunks.extend(r_frame.to_ndarray()[0] for r_frame in resampled)
        flushed = resampler.resample(None)
        if flushed:
            chunks.extend(r_frame.to_ndarray()[0] for r_frame in flushed)
        if not chunks:
            return np.array([], dtype=np.float32)
        return np.concatenate(chunks).astype(np.float32, copy=False)


def load_audio(path: str) -> np.ndarray:
    """Load an audio file from disk as a 16 kHz mono float32 numpy array."""
    validated = validate_audio_file(path)
    suffix = validated.suffix.lower()

    # Fast path: direct C read when WAV/FLAC/OGG is already at 16 kHz
    audio = _try_fast_soundfile(str(validated), suffix, target_sr=SR)
    last_err: Exception | None = None

    # Method 1: PyAV (built-in FFmpeg decoders + fast C swresample)
    if audio is None:
        try:
            audio = _load_with_av(str(validated), target_sr=SR)
        except Exception as exc:
            last_err = exc
            logger.debug("PyAV decode failed for '%s': %s", validated.name, exc)

    # Method 2: librosa fallback
    if audio is None:
        try:
            audio, _ = librosa.load(str(validated), sr=SR, mono=True)
            audio = audio.astype(np.float32, copy=False)
        except Exception as exc:
            err_msg = str(exc) or str(last_err) or "No suitable decoder available"
            raise RuntimeError(f"Failed to decode audio file '{validated.name}': {err_msg}") from exc

    if audio.size == 0:
        raise ValueError(f"Audio file '{validated.name}' is empty (0 samples after loading).")

    duration = len(audio) / SR
    logger.info("Loaded '%s': %.1f s, %d samples", validated.name, duration, len(audio))
    return audio


def load_audio_bytes(data: bytes, filename: str = "audio.wav") -> np.ndarray:
    """Decode in-memory audio bytes directly to 16 kHz mono float32 without temp files."""
    suffix = validate_audio_bytes(data, filename)
    buf = io.BytesIO(data)

    # Fast path: 16 kHz WAV directly from memory (browser mic recordings hit this in <1 ms)
    audio = _try_fast_soundfile(buf, suffix, target_sr=SR)
    last_err: Exception | None = None

    if audio is None:
        try:
            audio = _load_with_av(buf, target_sr=SR)
        except Exception as exc:
            last_err = exc
            logger.debug("PyAV in-memory decode failed for '%s': %s", filename, exc)

    if audio is None:
        try:
            buf.seek(0)
            audio, _ = librosa.load(buf, sr=SR, mono=True)
            audio = audio.astype(np.float32, copy=False)
        except Exception as exc:
            err_msg = str(exc) or str(last_err) or "No suitable decoder available"
            raise RuntimeError(f"Failed to decode audio '{filename}': {err_msg}") from exc

    if audio.size == 0:
        raise ValueError(f"Audio '{filename}' is empty (0 samples after loading).")

    duration = len(audio) / SR
    logger.info("Loaded in-memory '%s': %.1f s, %d samples", filename, duration, len(audio))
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

    with torch.inference_mode():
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
