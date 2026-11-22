"""Export transcription results to various formats (TXT, JSON, SRT)."""
import json

from engines.base import Result


def to_txt(r: Result) -> str:
    """Plain-text export — just the full transcript."""
    return r.text


def to_json(r: Result) -> str:
    """Structured JSON export with engine info, full text, and timed segments."""
    return json.dumps(
        {
            "engine": r.engine,
            "text": r.text,
            "duration": r.duration,
            "segments": [
                {"start": s.start, "end": s.end, "text": s.text}
                for s in r.segments
            ],
        },
        ensure_ascii=False,
        indent=2,
    )


def _ts(sec: float) -> str:
    """Convert seconds to SRT timestamp format (HH:MM:SS,mmm)."""
    ms = int(round(sec * 1000))
    h, ms = divmod(ms, 3_600_000)
    m, ms = divmod(ms, 60_000)
    s, ms = divmod(ms, 1000)
    return f"{h:02}:{m:02}:{s:02},{ms:03}"


def to_srt(r: Result) -> str:
    """SubRip subtitle export with per-segment timestamps.

    Note: Timing is per speech chunk. The Cohere engine does not provide
    word-level timestamps, so subtitle boundaries follow the VAD segments.
    """
    return "\n".join(
        f"{i}\n{_ts(s.start)} --> {_ts(s.end)}\n{s.text}\n"
        for i, s in enumerate(r.segments, 1)
    )


EXPORTERS = {"txt": to_txt, "json": to_json, "srt": to_srt}
