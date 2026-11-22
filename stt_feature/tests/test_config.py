"""Unit tests for the config module."""
import pytest
from config import Config, SUPPORTED_FORMATS


class TestConfig:
    def test_default_engine(self):
        cfg = Config()
        assert cfg.engine in ("cohere", "whisper")

    def test_validate_valid(self):
        cfg = Config(engine="cohere")
        cfg.validate()  # should not raise

    def test_validate_whisper(self):
        cfg = Config(engine="whisper")
        cfg.validate()  # should not raise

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


class TestSupportedFormats:
    def test_common_formats_included(self):
        for ext in [".wav", ".mp3", ".m4a", ".ogg", ".flac", ".webm"]:
            assert ext in SUPPORTED_FORMATS
