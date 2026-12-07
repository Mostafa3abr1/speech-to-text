"""Unit tests for the audio module (validation, fast soundfile path, and in-memory decoding)."""
import io

import numpy as np
import pytest
import soundfile as sf

from audio import SR, cut, load_audio, load_audio_bytes, validate_audio_bytes, validate_audio_file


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


class TestInMemoryAndFastPathAudio:
    def test_validate_empty_bytes_raises(self):
        with pytest.raises(ValueError, match="empty"):
            validate_audio_bytes(b"", "clip.wav")

    def test_load_audio_bytes_16khz_mono_fast_path(self):
        t = np.linspace(0, 0.5, SR // 2, endpoint=False, dtype=np.float32)
        tone = 0.25 * np.sin(2 * np.pi * 440 * t)
        buf = io.BytesIO()
        sf.write(buf, tone, SR, format="WAV", subtype="PCM_16")

        decoded = load_audio_bytes(buf.getvalue(), "recording.wav")
        assert decoded.dtype == np.float32
        assert decoded.shape == (SR // 2,)
        assert np.allclose(decoded, tone, atol=1e-3)

    def test_load_audio_bytes_resamples_44100_stereo(self):
        sr_in = 44100
        samples = np.zeros((sr_in, 2), dtype=np.float32)
        samples[:, 0] = 0.2
        samples[:, 1] = 0.4
        buf = io.BytesIO()
        sf.write(buf, samples, sr_in, format="WAV", subtype="PCM_16")

        decoded = load_audio_bytes(buf.getvalue(), "stereo44k.wav")
        assert decoded.dtype == np.float32
        assert decoded.ndim == 1
        assert abs(len(decoded) - SR) <= 64

    def test_load_audio_disk_16khz_fast_path(self, tmp_path):
        wav_path = tmp_path / "fast.wav"
        tone = np.ones(SR, dtype=np.float32) * 0.1
        sf.write(str(wav_path), tone, SR)

        decoded = load_audio(str(wav_path))
        assert decoded.dtype == np.float32
        assert len(decoded) == SR


class TestCut:
    def test_basic_cut(self):
        audio = np.zeros(SR * 2, dtype=np.float32)
        chunk = cut(audio, (0.5, 1.5))
        assert len(chunk) == SR

    def test_full_range(self):
        audio = np.ones(SR * 3, dtype=np.float32)
        chunk = cut(audio, (0.0, 3.0))
        assert len(chunk) == SR * 3
