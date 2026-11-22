"""FastAPI web server for the STT feature.

Provides REST API endpoints for transcription and serves the web UI.

Run:
    cd stt_feature
    uvicorn server:app --host 0.0.0.0 --port 8000 --reload
"""
import logging
import tempfile
import time
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles

from config import Config, SUPPORTED_FORMATS, MAX_FILE_SIZE_MB
from engines.base import STTEngine
from exporters import EXPORTERS
from pipeline import transcribe

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(name)s  %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("stt.server")

# ---------------------------------------------------------------------------
# App setup
# ---------------------------------------------------------------------------
app = FastAPI(
    title="STT Feature — Voice to Text API",
    version="1.0.0",
    description="AI-powered Speech-to-Text with Egyptian Arabic & English support.",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# Serve the web UI
_STATIC_DIR = Path(__file__).resolve().parent / "static"
app.mount("/static", StaticFiles(directory=str(_STATIC_DIR)), name="static")

# Cache the engine so it loads only once
_engine_cache: dict[str, STTEngine] = {}


def _get_engine(cfg: Config) -> STTEngine:
    """Return a cached engine instance for the given config."""
    key = f"{cfg.engine}:{cfg.device}"
    if key not in _engine_cache:
        from engines import build_engine
        _engine_cache[key] = build_engine(cfg)
    return _engine_cache[key]


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------


@app.get("/", response_class=HTMLResponse)
async def index():
    """Serve the web UI."""
    html_path = _STATIC_DIR / "index.html"
    if not html_path.exists():
        raise HTTPException(500, "Web UI not found. Ensure static/index.html exists.")
    return html_path.read_text(encoding="utf-8")


@app.get("/health")
async def health():
    """Health check endpoint."""
    return {
        "status": "ok",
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
        "engines": {
            "cohere": {
                "model_id": cfg.cohere_model_id,
                "description": "Best for Egyptian Arabic + English code-switching",
            },
            "whisper": {
                "model_id": cfg.whisper_model_id,
                "description": "General-purpose multilingual baseline (faster-whisper)",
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
    """Transcribe an uploaded audio file.

    Args:
        file: The audio file (wav, mp3, m4a, ogg, flac, webm, opus).
        engine: STT engine — 'cohere' or 'whisper'.
        language: Language hint (e.g. 'ar', 'en') or empty for auto-detect.
        format: Output format — 'txt', 'json', or 'srt'.
    """
    # Validate engine
    if engine not in ("cohere", "whisper"):
        raise HTTPException(400, f"Unknown engine '{engine}'. Choose 'cohere' or 'whisper'.")

    # Validate output format
    if format not in EXPORTERS:
        raise HTTPException(400, f"Unknown format '{format}'. Choose from: {list(EXPORTERS.keys())}")

    # Validate file extension
    suffix = Path(file.filename or "audio.wav").suffix.lower()
    if suffix not in SUPPORTED_FORMATS:
        raise HTTPException(
            400,
            f"Unsupported audio format '{suffix}'. Supported: {', '.join(sorted(SUPPORTED_FORMATS))}",
        )

    # Read upload into a temp file
    content = await file.read()
    size_mb = len(content) / (1024 * 1024)
    if size_mb > MAX_FILE_SIZE_MB:
        raise HTTPException(413, f"File too large ({size_mb:.1f} MB). Max: {MAX_FILE_SIZE_MB} MB.")

    logger.info("Received '%s' (%.2f MB), engine=%s, lang=%s", file.filename, size_mb, engine, language)

    # Write to temp file and transcribe
    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
        tmp.write(content)
        tmp_path = tmp.name

    try:
        t0 = time.perf_counter()
        cfg = Config(engine=engine, language=language or None)
        eng = _get_engine(cfg)
        result = transcribe(tmp_path, cfg, eng)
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
    finally:
        Path(tmp_path).unlink(missing_ok=True)
