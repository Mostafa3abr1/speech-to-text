"""Compare engines on YOUR audio.

Put pairs in eval/:  call1.wav + call1.txt  (txt = the correct text, typed by a human).
Also supports .mp3, .m4a, .ogg, .flac, .webm, .opus files.

Run:  python evaluate.py
Lower WER = better. This is the number that decides which model you ship.
"""
import logging
import re
from pathlib import Path

import jiwer

from config import Config, SUPPORTED_FORMATS
from engines import build_engine
from pipeline import transcribe

logger = logging.getLogger(__name__)

_DIAC = re.compile(r"[\u064B-\u0652\u0640]")

# Audio extensions to search for in the eval folder
_EVAL_AUDIO_EXTS = [f"*{ext}" for ext in SUPPORTED_FORMATS]


def normalize(t: str) -> str:
    """Normalise Arabic/English text for fair WER comparison."""
    t = _DIAC.sub("", t.lower())
    t = re.sub("[إأآا]", "ا", t)
    t = t.replace("ى", "ي").replace("ة", "ه")
    t = re.sub(r"[^\w\s]", " ", t)
    return re.sub(r"\s+", " ", t).strip()


def find_eval_pairs(folder: str) -> list[tuple[Path, Path]]:
    """Find all audio files in *folder* that have a matching .txt ground-truth file."""
    folder_path = Path(folder)
    if not folder_path.exists():
        logger.error("Eval folder not found: %s", folder)
        return []

    pairs: list[tuple[Path, Path]] = []
    for ext in _EVAL_AUDIO_EXTS:
        for audio_file in sorted(folder_path.glob(ext)):
            txt_file = audio_file.with_suffix(".txt")
            if txt_file.exists():
                pairs.append((audio_file, txt_file))

    return pairs


def main(folder: str = "eval", engines: tuple[str, ...] = ("cohere", "whisper")) -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s  %(levelname)-8s  %(message)s",
        datefmt="%H:%M:%S",
    )

    pairs = find_eval_pairs(folder)
    if not pairs:
        print(f"No audio + .txt pairs found in '{folder}/'")
        print(f"Supported audio extensions: {', '.join(sorted(SUPPORTED_FORMATS))}")
        return

    print(f"Found {len(pairs)} eval pair(s) in '{folder}/'")
    print()

    for name in engines:
        cfg = Config(engine=name, language="ar" if name == "whisper" else None)
        try:
            engine = build_engine(cfg)
        except Exception as exc:
            logger.error("Failed to load engine '%s': %s", name, exc)
            continue

        refs, hyps = [], []
        for wav, txt in pairs:
            try:
                hyp = transcribe(str(wav), cfg, engine).text
                ref = normalize(txt.read_text(encoding="utf-8"))
                hyp_norm = normalize(hyp)
                wer = jiwer.wer(ref, hyp_norm)
                refs.append(ref)
                hyps.append(hyp_norm)
                print(f"[{name}] {wav.name}: WER {wer:.1%}")
            except Exception as exc:
                logger.error("[%s] Failed on '%s': %s", name, wav.name, exc)

        if refs:
            overall = jiwer.wer(refs, hyps)
            print(f"==> {name}: overall WER {overall:.1%}\n")
        else:
            print(f"==> {name}: no files processed successfully\n")


if __name__ == "__main__":
    main()
