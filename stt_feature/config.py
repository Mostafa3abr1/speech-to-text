"""Central settings. Change things here or via environment variables / .env file."""
import functools
import logging
import os
from dataclasses import dataclass, field
from pathlib import Path

logger = logging.getLogger(__name__)

# Resolve paths relative to this module, not the working directory
_MODULE_DIR = Path(__file__).resolve().parent


def _load_dotenv(env_path: Path) -> None:
    """Load simple KEY=VALUE pairs from .env if present (without overriding existing env vars)."""
    if not env_path.exists():
        return
    try:
        for raw_line in env_path.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, _, val = line.partition("=")
            key = key.strip()
            val = val.strip().strip('"').strip("'")
            if key:
                os.environ.setdefault(key, val)
    except OSError as exc:
        logger.warning("Could not read .env file '%s': %s", env_path, exc)


_load_dotenv(_MODULE_DIR / ".env")

# Supported audio extensions (includes .mp4, .mpeg, .aac for Safari / browser / mobile recordings)
SUPPORTED_FORMATS = {
    ".wav", ".mp3", ".mpeg", ".mp4", ".m4a", ".aac", ".ogg", ".flac", ".webm", ".opus", ".wma",
}
MAX_FILE_SIZE_MB = 500  # general UI/CLI max; ViewTec /v1/transcriptions enforces 25 MB


@functools.lru_cache(maxsize=1)
def _detect_device() -> str:
    """Auto-detect and cache the best available compute device (runs once per process)."""
    try:
        import torch
        if torch.cuda.is_available():
            gpu_name = torch.cuda.get_device_name(0)
            logger.info("CUDA GPU detected: %s", gpu_name)
            return "cuda"
    except ImportError:
        logger.debug("PyTorch not installed — falling back to CPU")
    except Exception as exc:
        logger.warning("CUDA detection failed (%s) — falling back to CPU", exc)
    logger.info("Using CPU for inference")
    return "cpu"


def _default_batch_size() -> int:
    """Larger batches saturate CUDA GPUs; smaller batches avoid padding waste on CPU."""
    return 8 if _detect_device() == "cuda" else 1


def _default_beam_size() -> int:
    """Greedy decoding on CPU for low latency; small beam on GPU for accuracy + speed."""
    return 2 if _detect_device() == "cuda" else 1


@dataclass
class Config:
    # Engine: "cohere" (primary on GPU) or "whisper" (fast multilingual; override with AI_STT_ENGINE)
    engine: str = field(default_factory=lambda: os.getenv("AI_STT_ENGINE", "cohere").strip().lower())
    cohere_model_id: str = field(
        default_factory=lambda: os.getenv(
            "AI_COHERE_MODEL", "CohereLabs/cohere-transcribe-arabic-07-2026"
        ).strip()
    )
    whisper_model_id: str = field(
        default_factory=lambda: os.getenv("AI_WHISPER_MODEL", "large-v3-turbo").strip()
    )

    device: str = field(default_factory=_detect_device)
    batch_size: int = field(default_factory=_default_batch_size)
    whisper_beam_size: int = field(default_factory=_default_beam_size)
    cpu_threads: int = field(default_factory=lambda: max(1, os.cpu_count() or 4))

    # Audio chunking (VAD) — keeps chunks short so the model does not drift or hallucinate
    max_chunk_s: float = 25.0
    min_speech_ms: int = 250
    pad_s: float = 0.25

    # Language hint. None = let the engine decide. For Whisper with Arabic+English mix use "ar".
    language: str | None = None
    initial_prompt: str | None = field(
        default_factory=lambda: os.getenv("AI_INITIAL_PROMPT", "").strip() or None
    )

    # Glossary — resolved relative to this module's directory
    glossary_path: str = field(default_factory=lambda: str(_MODULE_DIR / "glossary.json"))

    # Pre-warm VAD and default STT engine when FastAPI starts (disable with STT_WARMUP=0)
    warmup_on_startup: bool = field(
        default_factory=lambda: os.getenv("STT_WARMUP", "1").strip() not in ("0", "false", "False")
    )

    def validate(self) -> None:
        """Raise ValueError if config is inconsistent."""
        if self.engine not in ("cohere", "whisper"):
            raise ValueError(f"Unknown engine '{self.engine}'. Choose 'cohere' or 'whisper'.")
        if self.max_chunk_s <= 0:
            raise ValueError("max_chunk_s must be positive")
        if self.batch_size < 1:
            raise ValueError("batch_size must be >= 1")
        if self.whisper_beam_size < 1:
            raise ValueError("whisper_beam_size must be >= 1")
