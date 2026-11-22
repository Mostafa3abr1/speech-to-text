"""Text cleanup: kill repetition loops, apply the custom glossary."""
import json
import logging
import re
from pathlib import Path

logger = logging.getLogger(__name__)

# Matches a phrase repeated 3+ times consecutively
_REPEAT = re.compile(r"(\b[\w\u0600-\u06FF]+(?:\s+[\w\u0600-\u06FF]+){0,5}?)(?:\s+\1){3,}", re.UNICODE)


def collapse_repetition(text: str) -> str:
    """Models sometimes loop ('شكرا شكرا شكرا شكرا ...'). Keep one copy."""
    result = _REPEAT.sub(r"\1", text)
    if result != text:
        logger.debug("Collapsed repetition: '%s' → '%s'", text[:80], result[:80])
    return result


def load_glossary(path: str) -> dict[str, str]:
    """Load glossary from a JSON file. Returns empty dict if the file doesn't exist."""
    p = Path(path)
    if not p.exists():
        logger.debug("No glossary file at '%s'", path)
        return {}
    try:
        glossary = json.loads(p.read_text(encoding="utf-8"))
        logger.info("Loaded glossary with %d entries from '%s'", len(glossary), p.name)
        return glossary
    except (json.JSONDecodeError, OSError) as exc:
        logger.warning("Failed to load glossary from '%s': %s", path, exc)
        return {}


def apply_glossary(text: str, glossary: dict[str, str]) -> str:
    """Replace known mistranscriptions using the glossary mapping."""
    for wrong, right in glossary.items():
        text = re.sub(re.escape(wrong), right, text, flags=re.IGNORECASE)
    return text


def clean(text: str, glossary: dict[str, str] | None = None) -> str:
    """Full text cleanup: normalise whitespace, collapse repetition, apply glossary."""
    text = re.sub(r"\s+", " ", text).strip()
    text = collapse_repetition(text)
    if glossary:
        text = apply_glossary(text, glossary)
    return text
