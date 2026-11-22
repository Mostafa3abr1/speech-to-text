"""Central settings. Change things here, not inside the engines."""
import logging
from dataclasses import dataclass, field
from pathlib import Path

logger = logging.getLogger(__name__)

# Resolve paths relative to this module, not the working directory
_MODULE_DIR = Path(__file__).resolve().parent

# Supported audio extensions
SUPPORTED_FORMATS = {".wav", ".mp3", ".m4a", ".ogg", ".flac", ".webm", ".opus", ".wma"}
MAX_FILE_SIZE_MB = 500  # reject files larger than this


def _detect_device() -> str:
    """Auto-detect the best available compute device."""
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


@dataclass
class Config:
    # Engine: "cohere" (primary, best for Egyptian Arabic + English mix) or "whisper" (baseline)
    engine: str = "cohere"
    cohere_model_id: str = "CohereLabs/cohere-transcribe-arabic-07-2026"
    whisper_model_id: str = "large-v3"

    device: str = field(default_factory=_detect_device)
    batch_size: int = 8

    # Audio chunking (VAD) — keeps chunks short so the model does not drift or hallucinate
    max_chunk_s: float = 25.0
    min_speech_ms: int = 250
    pad_s: float = 0.25

    # Language hint. None = let the engine decide. For Whisper with Arabic+English mix use "ar".
    language: str | None = None

    # Glossary — resolved relative to this module's directory
    glossary_path: str = field(default_factory=lambda: str(_MODULE_DIR / "glossary.json"))

    def validate(self) -> None:
        """Raise ValueError if config is inconsistent."""
        if self.engine not in ("cohere", "whisper"):
            raise ValueError(f"Unknown engine '{self.engine}'. Choose 'cohere' or 'whisper'.")
        if self.max_chunk_s <= 0:
            raise ValueError("max_chunk_s must be positive")
        if self.batch_size < 1:
            raise ValueError("batch_size must be >= 1")
