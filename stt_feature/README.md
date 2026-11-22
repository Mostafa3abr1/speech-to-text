# 🎙️ STT Feature — AI Voice to Text

> AI-powered Speech-to-Text with Egyptian Arabic & English support.
> Local, offline, GPU-accelerated — with a modern web interface.

## ✨ Features

- 🤖 **Dual engine support**: Cohere Transcribe (Arabic-specialist) + faster-whisper (multilingual baseline)
- 🎤 **Live microphone recording** via web browser
- 📁 **Audio file upload** with drag & drop (WAV, MP3, M4A, OGG, FLAC, WebM, Opus)
- 🌐 **Web dashboard** with real-time waveform, language selector, and instant results
- 🔁 **Post-processing**: repetition collapse, custom glossary correction
- 📊 **WER evaluation framework** for comparing engines on your own data
- 📤 **Export**: TXT, SRT subtitles, JSON
- 🔒 **100% local** — no data leaves your machine
- ⚡ **GPU accelerated** (NVIDIA CUDA) with automatic CPU fallback

## 🏗️ Architecture

```
audio file / mic ──► load & resample (16 kHz mono)
                         │
                         ▼
                  Silero VAD split (≤25s chunks)
                         │
                         ▼
              ┌──────────┴──────────┐
              │  Cohere Transcribe  │   OR   │  faster-whisper  │
              └──────────┬──────────┘        └────────┬─────────┘
                         │                            │
                         ▼                            ▼
                 Post-process (repetition + glossary)
                         │
                         ▼
                  Export (TXT / SRT / JSON)
```

## 🚀 Quick Start

### Option 1: One-Click (Windows)

Double-click **`run.bat`** — it creates a virtual environment, installs dependencies, and starts the web server.

### Option 2: Manual Setup

```bash
# 1. Install PyTorch with CUDA first (from https://pytorch.org)

# 2. Install dependencies
pip install -r requirements.txt

# 3a. Start the web server
uvicorn server:app --host 0.0.0.0 --port 8000

# 3b. Or use the CLI
python cli.py my_audio.wav --engine cohere --formats txt srt json
```

Then open **http://localhost:8000** in your browser.

## 📋 CLI Usage

```bash
python cli.py audio.wav                           # basic transcription
python cli.py audio.wav --engine whisper           # use Whisper engine
python cli.py audio.wav --language ar              # force Arabic
python cli.py audio.wav --formats txt srt json     # all export formats
python cli.py audio.wav --verbose                  # debug logging
```

## 🔌 API Endpoints

| Method | Endpoint           | Description                     |
|--------|--------------------|---------------------------------|
| GET    | `/`                | Web UI                          |
| GET    | `/health`          | Health check + supported formats|
| GET    | `/api/models`      | List engines & hardware info    |
| POST   | `/api/transcribe`  | Transcribe uploaded audio       |

### Transcribe Request (multipart/form-data)

| Field    | Type   | Default  | Description                           |
|----------|--------|----------|---------------------------------------|
| file     | File   | required | Audio file                            |
| engine   | string | cohere   | `cohere` or `whisper`                 |
| language | string | (auto)   | Language hint: `ar`, `en`, `fr`, etc. |
| format   | string | json     | Output format: `txt`, `json`, `srt`   |

## 🧪 Testing

```bash
pytest tests/ -v
```

## 📊 Evaluation

Put audio + ground-truth pairs in the `eval/` folder:
```
eval/
  call1.wav
  call1.txt    ← human-typed correct transcript
  call2.mp3
  call2.txt
```

Run:
```bash
python evaluate.py
```

Lower **WER** (Word Error Rate) = better.

## 📁 Project Structure

```
stt_feature/
├── __init__.py          # Package init + version
├── config.py            # Central configuration (auto GPU detection)
├── audio.py             # Audio loading, VAD chunking (thread-safe)
├── pipeline.py          # Main transcription pipeline
├── postprocess.py       # Text cleanup (repetition, glossary)
├── exporters.py         # Export to TXT / JSON / SRT
├── cli.py               # Command-line interface
├── server.py            # FastAPI web server
├── evaluate.py          # WER evaluation framework
├── glossary.json        # Custom term corrections
├── requirements.txt     # Python dependencies
├── run.bat              # One-click launcher (Windows)
├── engines/
│   ├── __init__.py      # Engine factory
│   ├── base.py          # Abstract base + data classes
│   ├── cohere_engine.py # Cohere Transcribe engine
│   └── whisper_engine.py# faster-whisper engine
├── static/
│   └── index.html       # Web UI (mic + upload + results)
├── tests/
│   ├── test_audio.py    # Audio validation tests
│   ├── test_config.py   # Config validation tests
│   ├── test_exporters.py# Export format tests
│   └── test_postprocess.py # Text cleanup tests
└── eval/                # Put audio + transcript pairs here
```

## ⚙️ Configuration

Edit `config.py` to change defaults. Add company-specific terms to `glossary.json`.

## ⚠️ Known Limits

- Cohere Transcribe does not provide word-level timestamps — SRT timing follows VAD segments
- No speaker diarization (can't tell WHO is speaking)
- `trust_remote_code=True` is required for Cohere's model — only use trusted model IDs
