"""ViewTec ⇄ AI Service Integration Contract (ai_team_requirements.md + Postman Collection).

Implements:
- Constant-time HMAC-SHA256 verification with ±300s clock window and dual-secret rotation
- SSRF-safe callback_url validation (HTTPS + host/suffix allow-list including ngrok tunnels)
- Strict ViewTec audio constraints (MIME allow-list incl. browser/Postman variants, <= 25 MB, <= 120 s)
- Thread-safe ULID idempotency store with TTL (same ULID -> one job, one callback)
- Exact raw-byte UTF-8 webhook signing with 'ngrok-skip-browser-warning: 1' and exponential retries
"""
from __future__ import annotations

import hashlib
import hmac
import ipaddress
import json
import logging
import os
import re
import threading
import time
import uuid
from collections import OrderedDict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable
from urllib.parse import urlparse

import requests

logger = logging.getLogger("stt.viewtec")

# ---------------------------------------------------------------------------
# Constants from ViewTec Specification & Postman Collection
# ---------------------------------------------------------------------------
CLOCK_TOLERANCE_SECONDS = 300
VIEWTEC_MAX_SIZE_BYTES = 25 * 1024 * 1024  # 25 MB exact boundary
VIEWTEC_MAX_DURATION_S = 120.0
_DURATION_FRAME_EPSILON_S = 0.05  # 50 ms tolerance for Opus/AAC frame boundary padding

ULID_LENGTH = 26
_ULID_RE = re.compile(r"^[0-9A-Za-z]{26}$")
_HEX64_RE = re.compile(r"^[0-9a-fA-F]{64}$")

ALLOWED_LANGUAGES = {"ar", "en"}

# Accepted MIME types (Section 3 FIXED list + OS/Postman variants)
MIME_TO_EXT: dict[str, str] = {
    "audio/webm": ".webm",
    "video/webm": ".webm",
    "audio/mp4": ".mp4",
    "video/mp4": ".mp4",
    "application/mp4": ".mp4",
    "audio/m4a": ".m4a",
    "audio/x-m4a": ".m4a",
    "audio/aac": ".aac",
    "audio/x-aac": ".aac",
    "audio/x-hx-aac-adts": ".aac",
    "audio/mp4a-latm": ".m4a",
    "audio/wav": ".wav",
    "audio/x-wav": ".wav",
    "audio/wave": ".wav",
    "audio/vnd.wave": ".wav",
    "audio/mpeg": ".mp3",
    "audio/mp3": ".mp3",
    "audio/x-mp3": ".mp3",
    "audio/ogg": ".ogg",
    "application/ogg": ".ogg",
    "audio/opus": ".opus",
    "audio/flac": ".flac",
    "audio/x-flac": ".flac",
}

ALLOWED_EXTS = {".webm", ".mp4", ".m4a", ".aac", ".wav", ".mp3", ".mpeg", ".ogg", ".opus", ".flac"}

DEFAULT_CALLBACK_ALLOW_HOSTS = (
    "api.viewtec.com,"
    "staging-api.viewtec.com,"
    ".ngrok-free.app,"
    ".ngrok.app,"
    ".ngrok-free.dev,"
    ".ngrok.io"
)

# Default 5 retry delays (~10 min total window per Section 4: 2s -> 10s -> 30s -> 120s -> 300s)
DEFAULT_WEBHOOK_BACKOFF_S: tuple[float, ...] = (2.0, 10.0, 30.0, 120.0, 300.0)
DEFAULT_IDEMPOTENCY_TTL_S = 3600.0


class ViewTecAuthError(Exception):
    """Raised when HMAC headers are missing, malformed, expired, or invalid (HTTP 401)."""


class ViewTecValidationError(Exception):
    """Raised when multipart fields, callback_url, MIME, size, or duration are invalid (HTTP 422)."""


# ---------------------------------------------------------------------------
# Configuration helpers
# ---------------------------------------------------------------------------


def get_active_secrets() -> list[bytes]:
    """Return [active_secret, optional_previous_secret] as UTF-8 bytes."""
    primary = os.getenv("AI_HMAC_SECRET", "").strip()
    previous = os.getenv("AI_HMAC_SECRET_PREVIOUS", "").strip()
    return [s.encode("utf-8") for s in (primary, previous) if s]


def get_primary_secret() -> bytes:
    """Return the primary secret used to sign outgoing webhooks."""
    primary = os.getenv("AI_HMAC_SECRET", "").strip()
    if not primary:
        raise RuntimeError("AI_HMAC_SECRET is not configured on the AI service.")
    return primary.encode("utf-8")


def get_allowed_callback_hosts() -> list[str]:
    # Support both AI_CALLBACK_ALLOW_HOSTS and Section 12's CALLBACK_ALLOWED_HOSTS alias
    raw = (
        os.getenv("AI_CALLBACK_ALLOW_HOSTS")
        or os.getenv("CALLBACK_ALLOWED_HOSTS")
        or DEFAULT_CALLBACK_ALLOW_HOSTS
    )
    return [h.strip().lower() for h in raw.split(",") if h.strip()]


def get_delivery_mode() -> str:
    """Return 'async' (default, 202 + webhook) or 'sync' (200 + immediate transcript)."""
    mode = os.getenv("AI_DELIVERY_MODE", "async").strip().lower()
    return "sync" if mode == "sync" else "async"


# ---------------------------------------------------------------------------
# Cryptographic Signing & Verification (Test Vectors A & B + Postman C/D/E)
# ---------------------------------------------------------------------------


def compute_inbound_signature(secret: bytes, timestamp: str, ulid: str, callback_url: str) -> str:
    """Compute hex(HMAC_SHA256(secret, '{timestamp}.{ulid}.{callback_url}'))."""
    msg = f"{timestamp}.{ulid}.{callback_url}".encode("utf-8")
    return hmac.new(secret, msg, hashlib.sha256).hexdigest()


def verify_timestamp_header(
    timestamp_header: str | None,
    signature_header: str | None,
    now_s: float | None = None,
) -> tuple[str, str]:
    """Verify presence, format, and ±300s freshness BEFORE reading multipart body."""
    if not timestamp_header or not signature_header:
        raise ViewTecAuthError("Missing authentication headers.")

    ts_str = timestamp_header.strip()
    sig_str = signature_header.strip().lower()

    if not ts_str.isdigit() or not _HEX64_RE.match(sig_str):
        raise ViewTecAuthError("Malformed timestamp or signature header.")

    now = time.time() if now_s is None else now_s
    if abs(now - int(ts_str)) > CLOCK_TOLERANCE_SECONDS:
        raise ViewTecAuthError("Request timestamp is outside the ±300s window.")

    if not get_active_secrets():
        logger.error("AI_HMAC_SECRET is not configured; rejecting request.")
        raise ViewTecAuthError("Authentication is not configured.")

    return ts_str, sig_str


def verify_inbound_signature(
    timestamp: str,
    ulid: str,
    callback_url: str,
    provided_signature: str,
    secrets: list[bytes] | None = None,
) -> None:
    """Constant-time verification against active (and optional previous) HMAC secret."""
    candidates = secrets if secrets is not None else get_active_secrets()
    if not candidates:
        raise ViewTecAuthError("Authentication is not configured.")

    sig_lower = provided_signature.strip().lower()
    matched = False
    for sec in candidates:
        expected = compute_inbound_signature(sec, timestamp, ulid, callback_url)
        if hmac.compare_digest(expected, sig_lower):
            matched = True
    if not matched:
        raise ViewTecAuthError("Invalid request signature.")


def build_signed_webhook_request(
    secret: bytes,
    payload: dict[str, str],
    timestamp_s: int,
) -> tuple[bytes, dict[str, str]]:
    """Serialize compact UTF-8 JSON once and sign exact raw bytes (matches Test Vector B & Postman D/E)."""
    raw_body = json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    ts_str = str(int(timestamp_s))
    sig = hmac.new(secret, ts_str.encode("ascii") + b"." + raw_body, hashlib.sha256).hexdigest()
    headers = {
        "Content-Type": "application/json",
        "Accept": "application/json",
        "X-ViewTec-Timestamp": ts_str,
        "X-ViewTec-Signature": sig,
        "ngrok-skip-browser-warning": "1",
        "User-Agent": "ViewTec-AI-STT/1.2",
    }
    return raw_body, headers


# ---------------------------------------------------------------------------
# SSRF-Safe Callback URL & Multipart Field Validation
# ---------------------------------------------------------------------------


def validate_callback_url(callback_url: str, allowed_hosts: list[str] | None = None) -> str:
    """Enforce HTTPS and allow-listed hostname/suffix to prevent SSRF (Section 6.3)."""
    url = (callback_url or "").strip()
    if not url:
        raise ViewTecValidationError("Missing required field 'callback_url'.")

    parsed = urlparse(url)
    if parsed.scheme.lower() != "https" or not parsed.hostname:
        raise ViewTecValidationError("callback_url must use https and include a valid hostname.")

    host = parsed.hostname.lower()

    # Never allow raw IP literals (blocks 127.0.0.1, 169.254.169.254, RFC1918, IPv6 loopback)
    try:
        ipaddress.ip_address(host)
        raise ViewTecValidationError("callback_url hostname must not be an IP address.")
    except ValueError as exc:
        if "must not be an IP" in str(exc):
            raise

    _tunnel_roots = {"ngrok-free.app", "ngrok.app", "ngrok-free.dev", "ngrok.io"}
    patterns = allowed_hosts if allowed_hosts is not None else get_allowed_callback_hosts()
    for pat in patterns:
        clean_pat = pat.lstrip(".")
        if pat.startswith(".") or clean_pat in _tunnel_roots:
            # Tunnel domains always require a tenant subdomain (blocks bare 'https://ngrok-free.app')
            if host.endswith("." + clean_pat):
                return url
        else:
            # Exact domain or valid subdomain (e.g. 'viewtec.com' matches 'api.viewtec.com')
            if host == clean_pat or host.endswith("." + clean_pat):
                return url

    raise ViewTecValidationError(f"callback_url host '{host}' is not on the allowed list.")


def validate_ulid(ulid: str) -> str:
    val = (ulid or "").strip()
    if len(val) != ULID_LENGTH or not _ULID_RE.match(val):
        raise ViewTecValidationError("Field 'ulid' must be an exact 26-character ULID.")
    return val


def validate_language(language: str | None) -> str:
    lang = (language or "ar").strip().lower()
    if not lang:
        lang = "ar"
    # Normalize regional locale tags like 'ar-EG' / 'en-US' to base language code
    if "-" in lang or "_" in lang:
        lang = re.split(r"[-_]", lang, maxsplit=1)[0]
    if lang not in ALLOWED_LANGUAGES:
        raise ViewTecValidationError(f"Unsupported language '{lang}'. Allowed: ar, en.")
    return lang


def resolve_audio_extension(filename: str | None, content_type: str | None) -> str:
    """Validate MIME type / filename extension against ViewTec's accepted audio constraints."""
    base_mime = (content_type or "").split(";", 1)[0].strip().lower()
    ext = Path(filename or "").suffix.lower()

    if base_mime in MIME_TO_EXT:
        return ext if ext in ALLOWED_EXTS else MIME_TO_EXT[base_mime]

    if base_mime in ("", "application/octet-stream") and ext in ALLOWED_EXTS:
        return ext

    raise ViewTecValidationError(
        f"Unsupported audio MIME type '{base_mime or 'unknown'}' (filename '{filename or ''}')."
    )


# ---------------------------------------------------------------------------
# Thread-Safe ULID Idempotency Store
# ---------------------------------------------------------------------------


@dataclass
class JobRecord:
    ulid: str
    request_id: str
    status: str = "queued"  # queued | processing | completed | failed
    transcript: str | None = None
    error: str | None = None
    created_at: float = field(default_factory=time.time)


class IdempotencyStore:
    """Bounded thread-safe ULID registry with TTL ensuring one job/callback per ULID."""

    def __init__(self, max_entries: int = 10_000, ttl_seconds: float | None = None) -> None:
        self._max = max_entries
        self._ttl = (
            ttl_seconds
            if ttl_seconds is not None
            else float(os.getenv("AI_IDEMPOTENCY_TTL_S", str(DEFAULT_IDEMPOTENCY_TTL_S)))
        )
        self._lock = threading.Lock()
        self._records: OrderedDict[str, JobRecord] = OrderedDict()

    def _evict_expired_unlocked(self, now: float) -> None:
        if self._ttl <= 0:
            return
        while self._records:
            oldest_key, oldest_rec = next(iter(self._records.items()))
            if now - oldest_rec.created_at > self._ttl:
                self._records.pop(oldest_key, None)
            else:
                break

    def get(self, ulid: str) -> JobRecord | None:
        now = time.time()
        with self._lock:
            self._evict_expired_unlocked(now)
            rec = self._records.get(ulid)
            if rec is not None and self._ttl > 0 and (now - rec.created_at > self._ttl):
                self._records.pop(ulid, None)
                return None
            return rec

    def get_or_create(self, ulid: str) -> tuple[JobRecord, bool]:
        """Return (record, created_new). If created_new is False, caller must NOT re-process."""
        now = time.time()
        with self._lock:
            self._evict_expired_unlocked(now)
            existing = self._records.get(ulid)
            if existing is not None:
                self._records.move_to_end(ulid)
                return existing, False

            req_id = f"ai-req-{uuid.uuid4().hex[:16]}"
            rec = JobRecord(ulid=ulid, request_id=req_id, status="queued", created_at=now)
            self._records[ulid] = rec
            while len(self._records) > self._max:
                self._records.popitem(last=False)
            return rec, True

    def mark_processing(self, ulid: str) -> None:
        with self._lock:
            if ulid in self._records:
                self._records[ulid].status = "processing"

    def mark_completed(self, ulid: str, transcript: str) -> None:
        with self._lock:
            if ulid in self._records:
                rec = self._records[ulid]
                rec.status = "completed"
                rec.transcript = transcript

    def mark_failed(self, ulid: str, error: str) -> None:
        with self._lock:
            if ulid in self._records:
                rec = self._records[ulid]
                rec.status = "failed"
                rec.error = error[:2000]

    def clear(self) -> None:
        with self._lock:
            self._records.clear()


# ---------------------------------------------------------------------------
# Webhook Sender with Exponential Backoff & Fresh Timestamps
# ---------------------------------------------------------------------------


def deliver_webhook_sync(
    callback_url: str,
    payload: dict[str, str],
    secret: bytes | None = None,
    backoff_schedule: tuple[float, ...] = DEFAULT_WEBHOOK_BACKOFF_S,
    http_post: Callable[..., requests.Response] | None = None,
    clock: Callable[[], float] = time.time,
    sleep_fn: Callable[[float], None] = time.sleep,
    timeout_s: float = 15.0,
) -> bool:
    """Deliver signed webhook with at-least-once retry on 5xx/timeout and fresh timestamps."""
    signing_secret = secret if secret is not None else get_primary_secret()
    post_fn = http_post or requests.post
    ulid = payload.get("ulid", "")
    req_id = payload.get("request_id", "")
    status_val = payload.get("status", "")

    max_attempts = 1 + len(backoff_schedule)
    last_ts = 0

    for attempt in range(1, max_attempts + 1):
        now_ts = max(int(clock()), last_ts + 1)
        last_ts = now_ts

        raw_body, headers = build_signed_webhook_request(signing_secret, payload, now_ts)

        try:
            resp = post_fn(callback_url, data=raw_body, headers=headers, timeout=timeout_s)
            code = resp.status_code

            if 200 <= code < 300:
                logger.info(
                    "Webhook delivered: ulid=%s request_id=%s status=%s attempt=%d http=%d",
                    ulid, req_id, status_val, attempt, code,
                )
                return True

            if code == 409:
                logger.info(
                    "Webhook replay acknowledged (409): ulid=%s request_id=%s attempt=%d",
                    ulid, req_id, attempt,
                )
                return True

            if code == 404:
                logger.warning(
                    "Webhook returned 404 (unknown ulid=%s, request_id=%s); stopping retries.",
                    ulid, req_id,
                )
                return False

            if code in (401, 403, 422):
                logger.error(
                    "Webhook rejected with non-retryable HTTP %d for ulid=%s request_id=%s.",
                    code, ulid, req_id,
                )
                return False

            logger.warning(
                "Webhook attempt %d/%d got HTTP %d for ulid=%s request_id=%s.",
                attempt, max_attempts, code, ulid, req_id,
            )
        except Exception as exc:
            logger.warning(
                "Webhook attempt %d/%d network error for ulid=%s request_id=%s: %s",
                attempt, max_attempts, ulid, req_id, exc,
            )

        if attempt <= len(backoff_schedule):
            sleep_fn(backoff_schedule[attempt - 1])

    logger.error(
        "Webhook delivery exhausted %d attempts for ulid=%s request_id=%s.",
        max_attempts, ulid, req_id,
    )
    return False
