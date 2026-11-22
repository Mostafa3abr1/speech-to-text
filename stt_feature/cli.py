"""Command-line interface for the STT feature.

Usage:
    python cli.py my_audio.wav --engine cohere --formats txt srt json
"""
import argparse
import logging
import sys
from pathlib import Path

from config import Config, SUPPORTED_FORMATS
from exporters import EXPORTERS
from pipeline import transcribe


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Transcribe audio to text using AI (Cohere / Whisper).",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=f"Supported formats: {', '.join(sorted(SUPPORTED_FORMATS))}",
    )
    ap.add_argument("audio", help="Path to the audio file to transcribe")
    ap.add_argument("--engine", default="cohere", choices=["cohere", "whisper"],
                     help="STT engine to use (default: cohere)")
    ap.add_argument("--language", default=None,
                     help="Language hint, e.g. 'ar', 'en' (default: auto-detect)")
    ap.add_argument("--formats", nargs="+", default=["txt"], choices=list(EXPORTERS),
                     help="Output formats (default: txt)")
    ap.add_argument("--out", default="output", help="Output directory (default: output)")
    ap.add_argument("--verbose", "-v", action="store_true", help="Enable debug logging")
    args = ap.parse_args()

    # Configure logging
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s  %(levelname)-8s  %(name)s  %(message)s",
        datefmt="%H:%M:%S",
    )
    logger = logging.getLogger("stt")

    # Validate input
    audio_path = Path(args.audio)
    if not audio_path.exists():
        logger.error("File not found: %s", audio_path)
        sys.exit(1)

    try:
        cfg = Config(engine=args.engine, language=args.language)
        result = transcribe(str(audio_path), cfg)
    except (FileNotFoundError, ValueError) as exc:
        logger.error("Input error: %s", exc)
        sys.exit(1)
    except RuntimeError as exc:
        logger.error("Processing error: %s", exc)
        sys.exit(1)
    except Exception as exc:
        logger.exception("Unexpected error: %s", exc)
        sys.exit(1)

    # Write outputs
    out = Path(args.out)
    out.mkdir(exist_ok=True)
    stem = audio_path.stem
    for fmt in args.formats:
        out_file = out / f"{stem}.{fmt}"
        out_file.write_text(EXPORTERS[fmt](result), encoding="utf-8")
        logger.info("Saved %s → %s", fmt.upper(), out_file)

    # Print transcript to stdout
    print("\n" + "=" * 60)
    print("TRANSCRIPT")
    print("=" * 60)
    print(result.text)
    print("=" * 60 + "\n")


if __name__ == "__main__":
    main()
