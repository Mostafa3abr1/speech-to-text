"""Unit tests for the audio module (validation only — no model needed)."""
import numpy as np
import pytest

from audio import validate_audio_file, cut, SR
from config import SUPPORTED_FORMATS


class TestValidateAudioFile:
    def test_nonexistent_file(self):
        with pytest.raises(FileNotFoundError, match="not found"):
            validate_audio_file("nonexistent_file_xyz.wav")

    def test_unsupported_format(self, tmp_path):
        p = tmp_path / "file.txt"
        p.write_text("not audio")
        with pytest.raises(ValueError, match="Unsupported audio format"):
            validate_audio_file(str(p))

    def test_valid_wav(self, tmp_path):
        p = tmp_path / "test.wav"
        p.write_bytes(b"\x00" * 100)
        result = validate_audio_file(str(p))
        assert result.exists()


class TestCut:
    def test_basic_cut(self):
        # 2 seconds of audio at 16kHz
        audio = np.zeros(SR * 2, dtype=np.float32)
        chunk = cut(audio, (0.5, 1.5))
        assert len(chunk) == SR  # exactly 1 second

    def test_full_range(self):
        audio = np.ones(SR * 3, dtype=np.float32)
        chunk = cut(audio, (0.0, 3.0))
        assert len(chunk) == SR * 3
