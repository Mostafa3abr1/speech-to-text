"""Engine factory — build an STT engine from configuration."""
import logging

from config import Config
from .base import STTEngine

logger = logging.getLogger(__name__)


def build_engine(cfg: Config) -> STTEngine:
    """Instantiate and return the STT engine specified in *cfg*.

    Raises:
        ValueError: If the engine name is not recognised.
        RuntimeError: If the engine model fails to load.
    """
    cfg.validate()
    logger.info("Building '%s' engine...", cfg.engine)

    if cfg.engine == "cohere":
        from .cohere_engine import CohereEngine
        return CohereEngine(cfg.cohere_model_id, cfg.device, cfg.batch_size)

    if cfg.engine == "whisper":
        from .whisper_engine import WhisperEngine
        return WhisperEngine(
            cfg.whisper_model_id,
            cfg.device,
            beam_size=cfg.whisper_beam_size,
            cpu_threads=cfg.cpu_threads,
        )

    raise ValueError(f"Unknown engine: {cfg.engine}")
