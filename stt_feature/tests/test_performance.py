"""Unit tests for engine batching/decoding optimizations and non-blocking server endpoints."""
import io
import os
import types

import numpy as np
import soundfile as sf

os.environ["STT_WARMUP"] = "0"

from config import Config
from engines.base import STTEngine
from engines.cohere_engine import CohereEngine
from pipeline import transcribe_bytes


class DummyEngine(STTEngine):
    name = "dummy"

    def transcribe_chunks(self, chunks, language=None, prompt=None):
        return [f"chunk_{i}_{len(c)}" for i, c in enumerate(chunks)]


class TestCohereLengthSortedBatching:
    def test_preserves_original_order_after_length_sort(self):
        """Ensure CohereEngine sorts chunks by length for batching and restores exact original order."""
        import torch

        eng = CohereEngine.__new__(CohereEngine)
        eng.batch_size = 4
        eng._torch = torch

        observed_lengths: list[int] = []

        def fake_pipe(inputs, batch_size=1):
            for item in inputs:
                observed_lengths.append(len(item["raw"]))
                # Embed original value marker stored in first sample
                tag = int(round(float(item["raw"][0]) * 10))
                yield_val = f"seg_{tag}"
            return [{"text": f"seg_{int(round(float(inp['raw'][0]) * 10))}"} for inp in inputs]

        eng.pipe = fake_pipe

        c0 = np.full(32000, 0.0, dtype=np.float32)  # 2.0s (tag 0)
        c1 = np.full(4000, 0.1, dtype=np.float32)   # 0.25s (tag 1)
        c2 = np.full(16000, 0.2, dtype=np.float32)  # 1.0s (tag 2)

        out = eng.transcribe_chunks([c0, c1, c2])
        # Pipe received chunks sorted shortest -> longest
        assert observed_lengths == [4000, 16000, 32000]
        # Output order matches original input order [c0, c1, c2]
        assert out == ["seg_0", "seg_1", "seg_2"]


class TestTranscribeBytesPipeline:
    def test_transcribe_bytes_with_mocked_vad(self, monkeypatch):
        import pipeline

        monkeypatch.setattr(pipeline, "split_speech", lambda *a, **kw: [(0.0, 0.5), (0.5, 1.0)])

        buf = io.BytesIO()
        sf.write(buf, np.zeros(16000, dtype=np.float32), 16000, format="WAV")

        res = transcribe_bytes(buf.getvalue(), "clip.wav", Config(engine="whisper"), DummyEngine())
        assert res.engine == "dummy"
        assert len(res.segments) == 2
        assert res.segments[0].text == "chunk_0_8000"
        assert res.segments[1].text == "chunk_1_8000"


class TestServerNonBlocking:
    def test_health_and_transcribe_endpoint(self, monkeypatch):
        from fastapi.testclient import TestClient
        import pipeline
        import server

        monkeypatch.setattr(server, "_get_engine", lambda cfg: DummyEngine())
        monkeypatch.setattr(pipeline, "split_speech", lambda *a, **kw: [(0.0, 0.5)])

        buf = io.BytesIO()
        sf.write(buf, np.zeros(8000, dtype=np.float32), 16000, format="WAV")

        with TestClient(server.app) as client:
            h = client.get("/health")
            assert h.status_code == 200
            assert h.json()["status"] == "ok"

            m = client.get("/api/models")
            assert m.status_code == 200
            assert m.json()["engines"]["whisper"]["model_id"] == "large-v3-turbo"

            resp = client.post(
                "/api/transcribe",
                files={"file": ("recording.wav", buf.getvalue(), "audio/wav")},
                data={"engine": "whisper", "format": "json"},
            )
            assert resp.status_code == 200
            body = resp.json()
            assert body["success"] is True
            assert body["text"] == "chunk_0_8000"
