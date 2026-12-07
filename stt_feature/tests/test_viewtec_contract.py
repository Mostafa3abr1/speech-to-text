"""Acceptance test suite covering Sections 5 & 8 of ai_team_requirements.md."""
import hashlib
import hmac
import io
import json
import os
import time
from unittest.mock import MagicMock

import numpy as np
import pytest
import soundfile as sf
from fastapi.testclient import TestClient

os.environ["STT_WARMUP"] = "0"

import pipeline
import server
from engines.base import STTEngine
from viewtec import (
    VIEWTEC_MAX_SIZE_BYTES,
    ViewTecValidationError,
    build_signed_webhook_request,
    compute_inbound_signature,
    deliver_webhook_sync,
    resolve_audio_extension,
    validate_callback_url,
    verify_inbound_signature,
)

TEST_SECRET = "test-secret"
TEST_ULID = "01JTESTULID0000000000000AB"
NGROK_CALLBACK = "https://demo-tunnel-123.ngrok-free.app/api/v1/webhooks/ai/transcriptions"


def _make_wav_bytes(duration_s: float = 1.0, sr: int = 16000) -> bytes:
    samples = np.full(int(duration_s * sr), 0.1, dtype=np.float32)
    buf = io.BytesIO()
    sf.write(buf, samples, sr, format="WAV", subtype="PCM_16")
    return buf.getvalue()


def _signed_headers(secret: str, ulid: str, callback_url: str, ts: int | None = None) -> dict[str, str]:
    ts_str = str(int(time.time()) if ts is None else ts)
    sig = compute_inbound_signature(secret.encode("utf-8"), ts_str, ulid, callback_url)
    return {
        "X-ViewTec-Timestamp": ts_str,
        "X-ViewTec-Signature": sig,
    }


class StubArabicEngine(STTEngine):
    name = "stub"

    def __init__(self, output_text: str = "نص التفريغ هنا Paracetamol 500mg") -> None:
        self.output_text = output_text
        self.calls = 0

    def transcribe_chunks(self, chunks, language=None, prompt=None):
        self.calls += 1
        return [self.output_text for _ in chunks]


class TestSection5TestVectors:
    def test_vector_a_inbound_signature_exact_match(self):
        """Section 5A: exact reproduction of inbound HMAC-SHA256 vector."""
        sig = compute_inbound_signature(
            b"test-secret",
            "1795000000",
            "01JTESTULID0000000000000AB",
            "https://api.example.com/api/v1/webhooks/ai/transcriptions",
        )
        assert sig == "434dcfbc22ef37ba24856f6bcdc8c8b5e27481887743d53dbf1638e7e8383870"

    def test_vector_b_webhook_signature_exact_match(self):
        """Section 5B: byte-for-byte JSON body and exact HMAC-SHA256 webhook signature."""
        payload = {
            "ulid": "01JTESTULID0000000000000AB",
            "status": "completed",
            "transcript": "hello",
            "request_id": "r1",
        }
        raw_body, headers = build_signed_webhook_request(b"test-secret", payload, 1795000000)
        assert (
            raw_body
            == b'{"ulid":"01JTESTULID0000000000000AB","status":"completed","transcript":"hello","request_id":"r1"}'
        )
        assert headers["X-ViewTec-Timestamp"] == "1795000000"
        assert (
            headers["X-ViewTec-Signature"]
            == "3cdf20375c35afb4a6a328103f98c3581363fce45dd83598fba377d9361df4e9"
        )
        assert headers["ngrok-skip-browser-warning"] == "1"


class TestSSRFAndNgrokAllowList:
    def test_allows_viewtec_and_ngrok_https_hosts(self):
        assert validate_callback_url("https://api.viewtec.com/api/v1/webhooks/ai/transcriptions")
        assert validate_callback_url("https://staging-api.viewtec.com/api/v1/webhooks/ai/transcriptions")
        assert validate_callback_url(NGROK_CALLBACK)
        assert validate_callback_url("https://my-dev.ngrok-free.dev/webhook")

    def test_blocks_http_ip_literals_and_untrusted_domains(self):
        for bad_url in [
            "http://api.viewtec.com/api/v1/webhooks/ai/transcriptions",
            "https://127.0.0.1/webhook",
            "https://169.254.169.254/latest/meta-data/",
            "https://attacker.example.com/webhook",
            "https://ngrok-free.app/webhook",  # bare suffix without subdomain blocked
        ]:
            with pytest.raises(ViewTecValidationError):
                validate_callback_url(bad_url)

    def test_accepted_mimes_including_codec_params(self):
        assert resolve_audio_extension("clip.webm", "audio/webm;codecs=opus") == ".webm"
        assert resolve_audio_extension("clip.mp4", "audio/mp4") == ".mp4"
        assert resolve_audio_extension("clip.mp4", "application/mp4") == ".mp4"
        assert resolve_audio_extension("clip.m4a", "video/mp4") == ".m4a"
        assert resolve_audio_extension("clip.m4a", "audio/aac") == ".m4a"
        assert resolve_audio_extension("clip.aac", "audio/x-aac") == ".aac"
        assert resolve_audio_extension("clip.aac", "audio/x-hx-aac-adts") == ".aac"
        assert resolve_audio_extension("clip.wav", "audio/wav") == ".wav"
        assert resolve_audio_extension("clip.mp3", "audio/mpeg") == ".mp3"
        assert resolve_audio_extension("clip.mp3", "audio/x-mp3") == ".mp3"
        assert resolve_audio_extension("clip.ogg", "audio/ogg") == ".ogg"
        with pytest.raises(ViewTecValidationError):
            resolve_audio_extension("notes.txt", "text/plain")

    def test_section12_callback_allowed_hosts_env_and_bare_domains(self, monkeypatch):
        monkeypatch.delenv("AI_CALLBACK_ALLOW_HOSTS", raising=False)
        monkeypatch.setenv("CALLBACK_ALLOWED_HOSTS", "ngrok-free.app,viewtec.com")
        assert validate_callback_url("https://9a1b-41-233-10-5.ngrok-free.app/api/v1/webhooks/ai/transcriptions")
        assert validate_callback_url("https://api.viewtec.com/api/v1/webhooks/ai/transcriptions")
        assert validate_callback_url("https://viewtec.com/api/v1/webhooks/ai/transcriptions")
        for blocked in [
            "https://ngrok-free.app/api/v1/webhooks/ai/transcriptions",
            "https://evilviewtec.com/api/v1/webhooks/ai/transcriptions",
        ]:
            with pytest.raises(ViewTecValidationError):
                validate_callback_url(blocked)


class TestSection9Q5AndSection11OphthalmologyGlossary:
    def test_western_digits_diacritics_and_section11_glossary(self):
        from config import Config
        from postprocess import clean, load_glossary

        glossary = load_glossary(Config().glossary_path)
        assert len(glossary) >= 40

        raw = "تَمَّ فَحْصُ جهاز زايس سيرس ٦٠٠٠ وجهاز fako surg في حالة fast مع مستويات ضغط ١٨"
        cleaned = clean(raw, glossary)
        # Diacritics stripped, Eastern digits -> Western 0-9, brands canonicalized, 'fast' untouched
        assert "تَمَّ" not in cleaned
        assert "6000" in cleaned
        assert "18" in cleaned
        assert "Zeiss" in cleaned
        assert "Cirrus" in cleaned
        assert "fast" in cleaned


class TestWebhookDeliveryAndRetries:
    def test_retries_after_503_with_fresh_timestamp_and_valid_utf8_arabic_sig(self):
        """Section 8: Arabic UTF-8 round-trips + 503 retry uses a strictly newer timestamp."""
        calls: list[tuple[bytes, dict[str, str]]] = []
        responses = [MagicMock(status_code=503), MagicMock(status_code=200)]

        def fake_post(url, data=b"", headers=None, timeout=15.0):
            calls.append((data, dict(headers or {})))
            return responses[len(calls) - 1]

        clock_vals = iter([1795000100.0, 1795000100.2])  # even within same second, ts advances!
        payload = {
            "ulid": TEST_ULID,
            "status": "completed",
            "transcript": "نص التفريغ هنا",
            "request_id": "req_1",
        }

        ok = deliver_webhook_sync(
            NGROK_CALLBACK,
            payload,
            secret=TEST_SECRET.encode("utf-8"),
            backoff_schedule=(0.0, 0.0),
            http_post=fake_post,
            clock=lambda: next(clock_vals),
            sleep_fn=lambda _: None,
        )
        assert ok is True
        assert len(calls) == 2

        body1, hdr1 = calls[0]
        body2, hdr2 = calls[1]
        assert int(hdr2["X-ViewTec-Timestamp"]) > int(hdr1["X-ViewTec-Timestamp"])
        assert hdr2["X-ViewTec-Signature"] != hdr1["X-ViewTec-Signature"]

        # Verify Laravel side can validate signature 2 and decode UTF-8 Arabic cleanly
        expected_sig2 = hmac.new(
            TEST_SECRET.encode("utf-8"),
            hdr2["X-ViewTec-Timestamp"].encode("ascii") + b"." + body2,
            hashlib.sha256,
        ).hexdigest()
        assert hmac.compare_digest(expected_sig2, hdr2["X-ViewTec-Signature"])
        assert json.loads(body2.decode("utf-8"))["transcript"] == "نص التفريغ هنا"

    def test_replay_409_treated_as_expected_not_retried(self):
        """Section 8: 409 replay is treated as expected and stops retrying."""
        attempts = 0

        def fake_post(url, data=b"", headers=None, timeout=15.0):
            nonlocal attempts
            attempts += 1
            return MagicMock(status_code=409)

        ok = deliver_webhook_sync(
            NGROK_CALLBACK,
            {"ulid": TEST_ULID, "status": "completed", "transcript": "ok", "request_id": "r1"},
            secret=TEST_SECRET.encode("utf-8"),
            backoff_schedule=(0.0, 0.0),
            http_post=fake_post,
            sleep_fn=lambda _: None,
        )
        assert ok is True
        assert attempts == 1


class TestSection8EndpointAcceptanceChecklist:
    @pytest.fixture(autouse=True)
    def _setup_env(self, monkeypatch):
        monkeypatch.setenv("AI_HMAC_SECRET", TEST_SECRET)
        monkeypatch.setenv("AI_DELIVERY_MODE", "async")
        server._idempotency_store.clear()

    def test_wrong_signature_returns_401_no_processing(self, monkeypatch):
        stub = StubArabicEngine()
        monkeypatch.setattr(server, "_get_engine", lambda cfg: stub)

        headers = {
            "X-ViewTec-Timestamp": str(int(time.time())),
            "X-ViewTec-Signature": "0" * 64,
        }
        with TestClient(server.app) as client:
            resp = client.post(
                "/v1/transcriptions",
                headers=headers,
                data={"ulid": TEST_ULID, "language": "ar", "callback_url": NGROK_CALLBACK},
                files={"audio": (f"{TEST_ULID}.wav", _make_wav_bytes(0.5), "audio/wav")},
            )
        assert resp.status_code == 401
        assert "message" in resp.json()
        assert stub.calls == 0

    def test_timestamp_10_minutes_old_returns_401(self, monkeypatch):
        stub = StubArabicEngine()
        monkeypatch.setattr(server, "_get_engine", lambda cfg: stub)

        old_ts = int(time.time()) - 600  # 10 minutes old
        headers = _signed_headers(TEST_SECRET, TEST_ULID, NGROK_CALLBACK, ts=old_ts)
        with TestClient(server.app) as client:
            resp = client.post(
                "/v1/transcriptions",
                headers=headers,
                data={"ulid": TEST_ULID, "language": "ar", "callback_url": NGROK_CALLBACK},
                files={"audio": (f"{TEST_ULID}.wav", _make_wav_bytes(0.5), "audio/wav")},
            )
        assert resp.status_code == 401
        assert "message" in resp.json()
        assert stub.calls == 0

    def test_dual_secret_rotation_accepts_previous_secret(self, monkeypatch):
        monkeypatch.setenv("AI_HMAC_SECRET", "brand-new-secret")
        monkeypatch.setenv("AI_HMAC_SECRET_PREVIOUS", "old-rollover-secret")
        ts = str(int(time.time()))
        sig_with_old = compute_inbound_signature(
            b"old-rollover-secret", ts, TEST_ULID, NGROK_CALLBACK
        )
        # Should not raise
        verify_inbound_signature(ts, TEST_ULID, NGROK_CALLBACK, sig_with_old)

    def test_same_ulid_submitted_twice_runs_one_job_and_one_callback(self, monkeypatch):
        stub = StubArabicEngine()
        monkeypatch.setattr(server, "_get_engine", lambda cfg: stub)
        monkeypatch.setattr(pipeline, "split_speech", lambda *a, **kw: [(0.0, 0.5)])

        delivered: list[dict] = []
        done_evt = server.threading.Event()

        def capture_webhook(callback_url, payload, **kwargs):
            delivered.append(payload)
            done_evt.set()
            return True

        monkeypatch.setattr(server, "deliver_webhook_sync", capture_webhook)

        wav_bytes = _make_wav_bytes(0.5)
        headers = _signed_headers(TEST_SECRET, TEST_ULID, NGROK_CALLBACK)

        with TestClient(server.app) as client:
            r1 = client.post(
                "/v1/transcriptions",
                headers=headers,
                data={"ulid": TEST_ULID, "language": "ar", "context": "visits.notes", "callback_url": NGROK_CALLBACK},
                files={"audio": (f"{TEST_ULID}.wav", wav_bytes, "audio/wav")},
            )
            r2 = client.post(
                "/v1/transcriptions",
                headers=headers,
                data={"ulid": TEST_ULID, "language": "ar", "context": "visits.notes", "callback_url": NGROK_CALLBACK},
                files={"audio": (f"{TEST_ULID}.wav", wav_bytes, "audio/wav")},
            )
            assert done_evt.wait(timeout=5.0)

        assert r1.status_code == 202
        assert r2.status_code == 202
        assert r1.json()["request_id"] == r2.json()["request_id"]
        assert stub.calls == 1
        assert len(delivered) == 1
        assert delivered[0]["ulid"] == TEST_ULID
        assert delivered[0]["status"] == "completed"
        assert "Paracetamol" in delivered[0]["transcript"]

    def test_unintelligible_audio_delivers_failed_callback(self, monkeypatch):
        ulid_silent = "01JSILENTULID0000000000001"
        stub = StubArabicEngine(output_text="")
        monkeypatch.setattr(server, "_get_engine", lambda cfg: stub)
        monkeypatch.setattr(pipeline, "split_speech", lambda *a, **kw: [])  # VAD finds no speech

        delivered: list[dict] = []
        done_evt = server.threading.Event()

        def capture_webhook(callback_url, payload, **kwargs):
            delivered.append(payload)
            done_evt.set()
            return True

        monkeypatch.setattr(server, "deliver_webhook_sync", capture_webhook)
        headers = _signed_headers(TEST_SECRET, ulid_silent, NGROK_CALLBACK)

        with TestClient(server.app) as client:
            resp = client.post(
                "/v1/transcriptions",
                headers=headers,
                data={"ulid": ulid_silent, "language": "ar", "callback_url": NGROK_CALLBACK},
                files={"audio": (f"{ulid_silent}.wav", _make_wav_bytes(0.5), "audio/wav")},
            )
            assert resp.status_code == 202
            assert done_evt.wait(timeout=5.0)

        assert len(delivered) == 1
        assert delivered[0]["ulid"] == ulid_silent
        assert delivered[0]["status"] == "failed"
        assert delivered[0].get("error")

    def test_boundary_120s_accepted_and_over_limits_return_422(self, monkeypatch):
        monkeypatch.setattr(server, "_get_engine", lambda cfg: StubArabicEngine())
        monkeypatch.setattr(pipeline, "split_speech", lambda *a, **kw: [(0.0, 1.0)])
        monkeypatch.setattr(server, "deliver_webhook_sync", lambda *a, **kw: True)

        with TestClient(server.app) as client:
            # 1. Exact 120.0s WAV accepted -> 202
            ulid_ok = "01JBOUNDARY120S00000000001"
            r_ok = client.post(
                "/v1/transcriptions",
                headers=_signed_headers(TEST_SECRET, ulid_ok, NGROK_CALLBACK),
                data={"ulid": ulid_ok, "language": "en", "callback_url": NGROK_CALLBACK},
                files={"audio": (f"{ulid_ok}.wav", _make_wav_bytes(120.0), "audio/wav")},
            )
            assert r_ok.status_code == 202

            # 2. Over 120s (121.0s WAV) rejected -> 422
            ulid_long = "01JOVERLIMIT121S0000000002"
            r_long = client.post(
                "/v1/transcriptions",
                headers=_signed_headers(TEST_SECRET, ulid_long, NGROK_CALLBACK),
                data={"ulid": ulid_long, "language": "en", "callback_url": NGROK_CALLBACK},
                files={"audio": (f"{ulid_long}.wav", _make_wav_bytes(121.0), "audio/wav")},
            )
            assert r_long.status_code == 422
            assert "message" in r_long.json()

            # 3. Over 25 MB rejected -> 422
            ulid_big = "01JOVERLIMIT25MB0000000003"
            oversize_bytes = b"\x00" * (VIEWTEC_MAX_SIZE_BYTES + 1)
            r_big = client.post(
                "/v1/transcriptions",
                headers=_signed_headers(TEST_SECRET, ulid_big, NGROK_CALLBACK),
                data={"ulid": ulid_big, "language": "en", "callback_url": NGROK_CALLBACK},
                files={"audio": (f"{ulid_big}.wav", oversize_bytes, "audio/wav")},
            )
            assert r_big.status_code == 422
            assert "25 MB" in r_big.json()["message"]

    def test_postman_collection_b_c_d_e_alignment(self, monkeypatch):
        """Simulate exact Postman Collection requests B & C -> webhook D/E with FieldOps glossary."""
        pm_secret = "test-shared-hmac-secret-12345"
        pm_base_url = "https://cd17-41-39-155-36.ngrok-free.app"
        pm_callback = f"{pm_base_url}/api/v1/webhooks/ai/transcriptions"
        pm_ulid = "01JPOSTMANTEST0000000000AB"

        monkeypatch.setenv("AI_HMAC_SECRET", pm_secret)

        # Simulate Arabic speech containing spoken medical brand terms ("نوفا فيجن", "او سي تي")
        stub = StubArabicEngine(
            output_text="تم فحص جهاز نوفا فيجن او سي تي والتأكد من سلامة المعايرة البصرية في مركز المغربي"
        )
        monkeypatch.setattr(server, "_get_engine", lambda cfg: stub)
        monkeypatch.setattr(pipeline, "split_speech", lambda *a, **kw: [(0.0, 1.0)])

        captured_http: list[tuple[str, bytes, dict[str, str]]] = []
        done_evt = server.threading.Event()

        def fake_webhook_post(url, data=b"", headers=None, timeout=15.0):
            captured_http.append((url, data, dict(headers or {})))
            done_evt.set()
            return MagicMock(status_code=200)

        orig_deliver = server.deliver_webhook_sync
        monkeypatch.setattr(
            server,
            "deliver_webhook_sync",
            lambda cb, pl: orig_deliver(cb, pl, http_post=fake_webhook_post, backoff_schedule=()),
        )

        with TestClient(server.app) as client:
            # Postman Request B: GET /health with ngrok-skip-browser-warning: 1
            rb = client.get("/health", headers={"Accept": "application/json", "ngrok-skip-browser-warning": "1"})
            assert rb.status_code == 200
            assert rb.json()["status"] == "ok"

            # Postman Request C: POST /v1/transcriptions
            ts = str(int(time.time()))
            sig = hmac.new(
                pm_secret.encode("utf-8"),
                f"{ts}.{pm_ulid}.{pm_callback}".encode("utf-8"),
                hashlib.sha256,
            ).hexdigest()

            rc = client.post(
                "/v1/transcriptions",
                headers={
                    "Accept": "application/json",
                    "ngrok-skip-browser-warning": "1",
                    "X-ViewTec-Timestamp": ts,
                    "X-ViewTec-Signature": sig,
                },
                data={
                    "ulid": pm_ulid,
                    "language": "ar",
                    "context": "visits.notes",
                    "callback_url": pm_callback,
                },
                files={"audio": ("visit_note.wav", _make_wav_bytes(1.0), "audio/wav")},
            )
            assert rc.status_code == 202
            req_id = rc.json()["request_id"]
            assert req_id.startswith("ai-req-")
            assert done_evt.wait(timeout=5.0)

        # Verify outgoing webhook matches Postman Request D expectations
        assert len(captured_http) == 1
        cb_url, raw_body, wh_headers = captured_http[0]
        assert cb_url == pm_callback
        assert wh_headers["ngrok-skip-browser-warning"] == "1"
        wh_ts = wh_headers["X-ViewTec-Timestamp"]
        expected_wh_sig = hmac.new(
            pm_secret.encode("utf-8"),
            wh_ts.encode("ascii") + b"." + raw_body,
            hashlib.sha256,
        ).hexdigest()
        assert wh_headers["X-ViewTec-Signature"] == expected_wh_sig

        parsed = json.loads(raw_body.decode("utf-8"))
        assert parsed["ulid"] == pm_ulid
        assert parsed["status"] == "completed"
        assert parsed["request_id"] == req_id
        # Glossary turned spoken Arabic brand names into Latin terms
        assert "NovaVision" in parsed["transcript"]
        assert "OCT" in parsed["transcript"]

