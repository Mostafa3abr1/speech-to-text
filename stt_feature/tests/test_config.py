"""Unit tests for the config module."""
import pytest
from config import Config, SUPPORTED_FORMATS, _detect_device


class TestConfig:
    def test_default_engine_and_turbo_whisper(self):
        cfg = Config()
        assert cfg.engine in ("cohere", "whisper")
        assert cfg.whisper_model_id == "large-v3-turbo"

    def test_detect_device_cached(self):
        d1 = _detect_device()
        d2 = _detect_device()
        assert d1 == d2
        assert d1 in ("cuda", "cpu")
        assert _detect_device.cache_info().hits >= 1

    def test_validate_valid(self):
        cfg = Config(engine="cohere")
        cfg.validate()

    def test_validate_whisper(self):
        cfg = Config(engine="whisper")
        cfg.validate()

    def test_validate_unknown_engine(self):
        cfg = Config(engine="unknown")
        with pytest.raises(ValueError, match="Unknown engine"):
            cfg.validate()

    def test_validate_bad_chunk(self):
        cfg = Config(max_chunk_s=-1)
        with pytest.raises(ValueError, match="max_chunk_s"):
            cfg.validate()

    def test_validate_bad_batch(self):
        cfg = Config(batch_size=0)
        with pytest.raises(ValueError, match="batch_size"):
            cfg.validate()

    def test_validate_bad_beam(self):
        cfg = Config(whisper_beam_size=0)
        with pytest.raises(ValueError, match="whisper_beam_size"):
            cfg.validate()


class TestSupportedFormats:
    def test_common_formats_included(self):
        for ext in [".wav", ".mp3", ".m4a", ".ogg", ".flac", ".webm"]:
            assert ext in SUPPORTED_FORMATS
