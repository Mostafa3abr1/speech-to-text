"""FastAPI web server for the STT feature + ViewTec Laravel Integration API.

Exposes:
- POST /v1/transcriptions : ViewTec HMAC-authenticated STT endpoint (sync or async + webhook)
- GET  /health            : Non-blocking readiness & health probe
- GET  /                  : Local interactive Web UI
- POST /api/transcribe    : Interactive Web UI transcription endpoint

Run:
    cd stt_feature
    uvicorn server:app --host 0.0.0.0 --port 8000
"""
import asyncio
import logging
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from pathlib import Path

import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from starlette.datastructures import UploadFile as StarletteUploadFile

from audio import SR, _get_vad, load_audio_bytes
from config import Config, MAX_FILE_SIZE_MB, SUPPORTED_FORMATS
from engines.base import Result, STTEngine
from exporters import EXPORTERS
from pipeline import _transcribe_waveform, transcribe_bytes
from postprocess import load_glossary
from viewtec import (
    IdempotencyStore,
    VIEWTEC_MAX_DURATION_S,
    VIEWTEC_MAX_SIZE_BYTES,
    ViewTecAuthError,
    ViewTecValidationError,
    _DURATION_FRAME_EPSILON_S,
    deliver_webhook_sync,
    get_delivery_mode,
    resolve_audio_extension,
    validate_callback_url,
    validate_language,
    validate_ulid,
    verify_inbound_signature,
    verify_timestamp_header,
)

# ---------------------------------------------------------------------------
# Logging (Privacy: never log secrets, signatures, or transcript text at INFO)
# ---------------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(name)s  %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("stt.server")

# ---------------------------------------------------------------------------
# Engine cache, ULID idempotency store, and dedicated worker pools
# ---------------------------------------------------------------------------
_STATIC_DIR = Path(__file__).resolve().parent / "static"

_engine_lock = threading.Lock()
_engine_cache: dict[str, STTEngine] = {}
_html_cache: tuple[int, str] | None = None
_warmup_done = False

# ULID idempotency registry for /v1/transcriptions
_idempotency_store = IdempotencyStore()

# Single-worker executor serialises heavy GPU/CPU model execution off the event loop
_inference_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="stt-worker")
# Separate pool for outbound webhook HTTP retries so backoff sleeps never block STT jobs
_webhook_executor = ThreadPoolExecutor(max_workers=8, thread_name_prefix="stt-webhook")


def _engine_cache_key(cfg: Config) -> str:
    model_id = cfg.cohere_model_id if cfg.engine == "cohere" else cfg.whisper_model_id
    return f"{cfg.engine}:{cfg.device}:{model_id}"


def _get_engine(cfg: Config) -> STTEngine:
    """Return a cached engine instance in a thread-safe manner."""
    key = _engine_cache_key(cfg)
    eng = _engine_cache.get(key)
    if eng is None:
        with _engine_lock:
            eng = _engine_cache.get(key)
            if eng is None:
                from engines import build_engine
                eng = build_engine(cfg)
                _engine_cache[key] = eng
    return eng


def _warmup_sync() -> None:
    """Pre-load Silero VAD, glossary, and the default STT engine in the background."""
    global _warmup_done
    try:
        cfg = Config()
        logger.info("Pre-warming VAD, glossary, and default '%s' engine...", cfg.engine)
        t0 = time.perf_counter()
        _get_vad()
        load_glossary(cfg.glossary_path)
        _get_engine(cfg)
        logger.info("Startup warmup finished in %.1f s.", time.perf_counter() - t0)
    except Exception as exc:
        logger.warning("Background warmup skipped/failed (%s); engines will load on demand.", exc)
    finally:
        _warmup_done = True


def _run_transcription_sync(content: bytes, filename: str, cfg: Config) -> Result:
    """Execute engine lookup + audio decoding + VAD + inference in worker thread."""
    eng = _get_engine(cfg)
    return transcribe_bytes(content, filename=filename, cfg=cfg, engine=eng)


def _run_waveform_sync(audio: np.ndarray, source_name: str, cfg: Config) -> Result:
    """Transcribe an already-decoded 16 kHz mono waveform on the inference worker."""
    eng = _get_engine(cfg)
    return _transcribe_waveform(audio, source_name, cfg, eng, time.perf_counter())


def _process_viewtec_async_job(
    audio: np.ndarray,
    ulid: str,
    request_id: str,
    language: str,
    callback_url: str,
) -> None:
    """Run STT on _inference_executor, then dispatch signed webhook on _webhook_executor."""
    _idempotency_store.mark_processing(ulid)
    t0 = time.perf_counter()
    try:
        base_cfg = Config()
        # Pass explicit language hint ("ar" or "en") to Whisper; Cohere auto-handles ar/en mix
        lang_hint = language if base_cfg.engine == "whisper" else language
        cfg = Config(engine=base_cfg.engine, language=lang_hint)
        result = _run_waveform_sync(audio, f"{ulid}.wav", cfg)
        transcript = result.text.strip()

        if not transcript:
            err_msg = "Audio unintelligible or silent"
            _idempotency_store.mark_failed(ulid, err_msg)
            payload = {
                "ulid": ulid,
                "status": "failed",
                "error": err_msg,
                "request_id": request_id,
            }
        else:
            _idempotency_store.mark_completed(ulid, transcript)
            payload = {
                "ulid": ulid,
                "status": "completed",
                "transcript": transcript,
                "request_id": request_id,
            }

        logger.info(
            "ViewTec job finished: ulid=%s request_id=%s status=%s chars=%d elapsed=%.2fs",
            ulid, request_id, payload["status"], len(transcript), time.perf_counter() - t0,
        )
    except Exception as exc:
        logger.error("ViewTec job failed: ulid=%s request_id=%s err=%s", ulid, request_id, exc)
        err_msg = "Transcription processing error"
        _idempotency_store.mark_failed(ulid, err_msg)
        payload = {
            "ulid": ulid,
            "status": "failed",
            "error": err_msg,
            "request_id": request_id,
        }
    finally:
        # Release audio reference immediately after processing (Section 6.4)
        del audio

    _webhook_executor.submit(deliver_webhook_sync, callback_url, payload)


@asynccontextmanager
async def lifespan(_app: FastAPI):
    cfg = Config()
    if cfg.warmup_on_startup:
        _inference_executor.submit(_warmup_sync)
    else:
        global _warmup_done
        _warmup_done = True
    yield


# ---------------------------------------------------------------------------
# App setup
# ---------------------------------------------------------------------------
app = FastAPI(
    title="STT Feature — ViewTec Voice to Text API",
    version="1.2.0",
    description="AI-powered Speech-to-Text service (ViewTec HMAC API + Interactive Web UI).",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

app.mount("/static", StaticFiles(directory=str(_STATIC_DIR)), name="static")


# ---------------------------------------------------------------------------
# ViewTec Production Contract Endpoint (Section 3 & 4)
# ---------------------------------------------------------------------------


@app.post("/v1/transcriptions")
async def viewtec_transcriptions(request: Request):
    """ViewTec Laravel -> AI Speech-to-Text endpoint (HMAC-SHA256 + ULID idempotent)."""
    # 1. Pre-check HMAC headers & ±300s timestamp window BEFORE parsing multipart body
    try:
        ts_str, sig_str = verify_timestamp_header(
            request.headers.get("X-ViewTec-Timestamp") or request.headers.get("X-Timestamp"),
            request.headers.get("X-ViewTec-Signature") or request.headers.get("X-Signature"),
        )
    except ViewTecAuthError as exc:
        return JSONResponse(status_code=401, content={"message": str(exc)})

    # Early Content-Length guard (allow 1 MB multipart framing overhead above 25 MB audio limit)
    cl_header = request.headers.get("content-length")
    if cl_header and cl_header.isdigit() and int(cl_header) > VIEWTEC_MAX_SIZE_BYTES + 1024 * 1024:
        return JSONResponse(
            status_code=422,
            content={"message": "Audio file exceeds maximum size of 25 MB."},
        )

    try:
        form = await request.form()
    except Exception:
        return JSONResponse(status_code=422, content={"message": "Invalid multipart/form-data payload."})

    try:
        raw_ulid = str(form.get("ulid") or "")
        raw_callback_url = str(form.get("callback_url") or "")

        # 2. Verify HMAC-SHA256 signature BEFORE reading audio or doing any work (Section 6.1)
        try:
            verify_inbound_signature(ts_str, raw_ulid, raw_callback_url, sig_str)
        except ViewTecAuthError as exc:
            return JSONResponse(status_code=401, content={"message": str(exc)})

        # 3. Validate ULID, SSRF-safe callback_url, language, and audio part
        try:
            ulid = validate_ulid(raw_ulid)
            callback_url = validate_callback_url(raw_callback_url)
            language = validate_language(str(form.get("language") or "ar"))
            _context = str(form.get("context") or "")

            audio_part = form.get("audio")
            if not isinstance(audio_part, (UploadFile, StarletteUploadFile)):
                raise ViewTecValidationError("Missing required file part 'audio'.")

            safe_ext = resolve_audio_extension(audio_part.filename, audio_part.content_type)
            raw_bytes = await audio_part.read()
        except ViewTecValidationError as exc:
            return JSONResponse(status_code=422, content={"message": str(exc)})

        if not raw_bytes:
            return JSONResponse(status_code=422, content={"message": "Audio file is empty."})

        if len(raw_bytes) > VIEWTEC_MAX_SIZE_BYTES:
            return JSONResponse(
                status_code=422,
                content={"message": "Audio file exceeds maximum size of 25 MB."},
            )

        # 4. Check ULID idempotency BEFORE decoding/enqueueing duplicate work (Section 3 & 8)
        mode = get_delivery_mode()
        existing_check = _idempotency_store.get(ulid)
        if existing_check is not None:
            if mode == "sync" and existing_check.status == "completed" and existing_check.transcript:
                return JSONResponse(
                    status_code=200,
                    content={"request_id": existing_check.request_id, "transcript": existing_check.transcript},
                )
            return JSONResponse(status_code=202, content={"request_id": existing_check.request_id})

        # 5. Decode audio in-memory & enforce <= 120s duration boundary synchronously (Section 3 & 8)
        loop = asyncio.get_running_loop()
        try:
            waveform = await asyncio.to_thread(load_audio_bytes, raw_bytes, f"{ulid}{safe_ext}")
        except Exception:
            return JSONResponse(status_code=422, content={"message": "Unsupported or corrupted audio file."})
        finally:
            del raw_bytes  # discard compressed bytes immediately

        duration_s = len(waveform) / SR
        if duration_s > VIEWTEC_MAX_DURATION_S + _DURATION_FRAME_EPSILON_S:
            del waveform
            return JSONResponse(
                status_code=422,
                content={"message": f"Audio duration ({duration_s:.1f}s) exceeds maximum of 120 seconds."},
            )

        # 6. Atomically register ULID job (guards concurrent duplicate submissions)
        job, created = _idempotency_store.get_or_create(ulid)
        if not created:
            del waveform
            if mode == "sync" and job.status == "completed" and job.transcript:
                return JSONResponse(
                    status_code=200,
                    content={"request_id": job.request_id, "transcript": job.transcript},
                )
            return JSONResponse(status_code=202, content={"request_id": job.request_id})

        logger.info(
            "Accepted ViewTec job: ulid=%s request_id=%s lang=%s duration=%.1fs mode=%s",
            ulid, job.request_id, language, duration_s, mode,
        )

        # 7a. Synchronous mode (optional, when AI_DELIVERY_MODE=sync)
        if mode == "sync":
            _idempotency_store.mark_processing(ulid)
            base_cfg = Config()
            cfg = Config(engine=base_cfg.engine, language=language)
            result = await loop.run_in_executor(
                _inference_executor,
                _run_waveform_sync,
                waveform,
                f"{ulid}{safe_ext}",
                cfg,
            )
            transcript = result.text.strip()
            if not transcript:
                _idempotency_store.mark_failed(ulid, "Audio unintelligible")
                return JSONResponse(status_code=422, content={"message": "Audio unintelligible."})
            _idempotency_store.mark_completed(ulid, transcript)
            return JSONResponse(
                status_code=200,
                content={"request_id": job.request_id, "transcript": transcript},
            )

        # 7b. Asynchronous mode (default): return 202 immediately, transcribe & webhook in background
        _inference_executor.submit(
            _process_viewtec_async_job,
            waveform,
            ulid,
            job.request_id,
            language,
            callback_url,
        )
        return JSONResponse(status_code=202, content={"request_id": job.request_id})
    finally:
        await form.close()


# ---------------------------------------------------------------------------
# Health & Interactive Web UI Routes
# ---------------------------------------------------------------------------


@app.get("/", response_class=HTMLResponse)
async def index():
    """Serve the web UI (mtime-cached in memory)."""
    global _html_cache
    html_path = _STATIC_DIR / "index.html"
    if not html_path.exists():
        raise HTTPException(500, "Web UI not found. Ensure static/index.html exists.")
    mtime_ns = html_path.stat().st_mtime_ns
    if _html_cache is None or _html_cache[0] != mtime_ns:
        _html_cache = (mtime_ns, html_path.read_text(encoding="utf-8"))
    return _html_cache[1]


@app.get("/health")
@app.get("/v1/health")
@app.get("/api/v1/ping")
async def health():
    """Health check endpoint (non-blocking even while transcribing)."""
    cfg = Config()
    return {
        "status": "ok",
        "ready": _warmup_done,
        "engine": cfg.engine,
        "delivery_mode": get_delivery_mode(),
        "loaded_engines": list(_engine_cache.keys()),
        "supported_formats": sorted(SUPPORTED_FORMATS),
        "max_file_size_mb": MAX_FILE_SIZE_MB,
        "engines": ["cohere", "whisper"],
    }


@app.get("/api/models")
async def list_models():
    """List available models and hardware info."""
    cfg = Config()
    return {
        "device": cfg.device,
        "batch_size": cfg.batch_size,
        "whisper_beam_size": cfg.whisper_beam_size,
        "engines": {
            "cohere": {
                "model_id": cfg.cohere_model_id,
                "description": "Best for Egyptian Arabic + English code-switching",
            },
            "whisper": {
                "model_id": cfg.whisper_model_id,
                "description": "Fast multilingual model (faster-whisper)",
            },
        },
    }


@app.post("/api/transcribe")
async def transcribe_audio(
    file: UploadFile = File(...),
    engine: str = Form("cohere"),
    language: str = Form(None),
    format: str = Form("json"),
):
    """Interactive UI endpoint: transcribe an uploaded audio file directly from memory."""
    if engine not in ("cohere", "whisper"):
        raise HTTPException(400, f"Unknown engine '{engine}'. Choose 'cohere' or 'whisper'.")

    if format not in EXPORTERS:
        raise HTTPException(400, f"Unknown format '{format}'. Choose from: {list(EXPORTERS.keys())}")

    filename = file.filename or "audio.wav"
    suffix = Path(filename).suffix.lower()
    if suffix not in SUPPORTED_FORMATS:
        raise HTTPException(
            400,
            f"Unsupported audio format '{suffix}'. Supported: {', '.join(sorted(SUPPORTED_FORMATS))}",
        )

    content = await file.read()
    if not content:
        raise HTTPException(400, "Uploaded audio file is empty.")

    size_mb = len(content) / (1024 * 1024)
    if size_mb > MAX_FILE_SIZE_MB:
        raise HTTPException(413, f"File too large ({size_mb:.1f} MB). Max: {MAX_FILE_SIZE_MB} MB.")

    logger.info("UI upload '%s' (%.2f MB), engine=%s, lang=%s", filename, size_mb, engine, language)

    try:
        t0 = time.perf_counter()
        cfg = Config(engine=engine, language=language or None)
        loop = asyncio.get_running_loop()
        result = await loop.run_in_executor(
            _inference_executor,
            _run_transcription_sync,
            content,
            filename,
            cfg,
        )
        elapsed = time.perf_counter() - t0

        return {
            "success": True,
            "engine": result.engine,
            "text": result.text,
            "duration": result.duration,
            "processing_time": round(elapsed, 2),
            "segments": [
                {"start": s.start, "end": s.end, "text": s.text}
                for s in result.segments
            ],
            "exported": EXPORTERS[format](result),
        }
    except (FileNotFoundError, ValueError) as exc:
        raise HTTPException(400, str(exc))
    except RuntimeError as exc:
        raise HTTPException(500, str(exc))
    except Exception as exc:
        logger.exception("Transcription failed: %s", exc)
        raise HTTPException(500, f"Transcription failed: {exc}")
