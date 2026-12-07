"""Text cleanup: strip diacritics, enforce Western digits (0-9), kill repetition, apply glossary."""
import functools
import json
import logging
import re
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

# Matches a phrase repeated 3+ times consecutively
_REPEAT = re.compile(r"(\b[\w\u0600-\u06FF]+(?:\s+[\w\u0600-\u06FF]+){0,5}?)(?:\s+\1){3,}", re.UNICODE)
_WHITESPACE = re.compile(r"\s+")
# Arabic tashkeel / diacritics (Section 9 Q5: no diacritics)
_ARABIC_DIACRITICS = re.compile(r"[\u064B-\u0652\u0670]")
# Arabic-Indic (٠-٩) & Extended Arabic-Indic (۰-۹) -> Western digits (0-9) (Section 9 Q5)
_DIGIT_TRANSLATION = str.maketrans(
    "٠١٢٣٤٥٦٧٨٩۰۱۲۳۴۵۶۷۸۹",
    "01234567890123456789",
)
_ASCII_TOKEN_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9 +.-]*[A-Za-z0-9]$|^[A-Za-z0-9]$")

# Cache loaded glossaries by resolved path -> (mtime_ns, flattened_glossary_dict)
_glossary_cache: dict[str, tuple[int, dict[str, str]]] = {}


def normalize_digits_and_diacritics(text: str) -> str:
    """Strip Arabic diacritics and convert Arabic-Indic numerals to Western 0-9 (Section 9 Q5)."""
    text = _ARABIC_DIACRITICS.sub("", text)
    return text.translate(_DIGIT_TRANSLATION)


def collapse_repetition(text: str) -> str:
    """Models sometimes loop ('شكرا شكرا شكرا شكرا ...'). Keep one copy."""
    result = _REPEAT.sub(r"\1", text)
    if result != text:
        logger.debug("Collapsed repetition: '%s' → '%s'", text[:80], result[:80])
    return result


def _flatten_structured_glossary(raw: dict[str, Any]) -> dict[str, str]:
    """Convert either a flat {wrong: right} dict OR Section 11's structured glossary into {wrong: right}."""
    # Flat dictionary case (e.g. {"foo": "bar"}): all values are strings and not structured metadata
    structured_keys = {
        "brands",
        "viewtec_products",
        "competitor_products",
        "medical_and_clinical_terms",
        "egypt_centers_and_hospitals",
        "replacements",
    }
    if not (structured_keys & raw.keys()):
        return {str(k): str(v) for k, v in raw.items() if isinstance(v, str) and k}

    mapping: dict[str, str] = {}

    def _add_canonical(term: str) -> None:
        t = term.strip()
        # Skip short 1-2 char abbreviations or parenthetical definitions from automatic case-mapping
        if len(t) < 3 or "(" in t or ")" in t:
            return
        mapping.setdefault(t.lower(), t)

    for brand in raw.get("brands", []):
        if isinstance(brand, str):
            _add_canonical(brand)

    for group_key in ("viewtec_products", "competitor_products"):
        for item in raw.get(group_key, []):
            if not isinstance(item, dict):
                continue
            for field_name in ("sku", "model", "brand"):
                val = item.get(field_name)
                if isinstance(val, str):
                    _add_canonical(val)
            for alias in item.get("aliases", []):
                if isinstance(alias, str):
                    _add_canonical(alias)

    for term in raw.get("medical_and_clinical_terms", []):
        if isinstance(term, str):
            _add_canonical(term)

    for center in raw.get("egypt_centers_and_hospitals", []):
        if isinstance(center, str):
            _add_canonical(center)

    # Explicit spoken/Arabic -> canonical replacements take highest priority
    replacements = raw.get("replacements", {})
    if isinstance(replacements, dict):
        for wrong, right in replacements.items():
            if wrong and isinstance(right, str):
                mapping[str(wrong)] = right

    return mapping


def load_glossary(path: str) -> dict[str, str]:
    """Load glossary from a JSON file (flat or Section 11 structured), cached by mtime."""
    p = Path(path)
    if not p.exists():
        logger.debug("No glossary file at '%s'", path)
        return {}

    try:
        resolved = str(p.resolve())
        mtime_ns = p.stat().st_mtime_ns
        cached = _glossary_cache.get(resolved)
        if cached is not None and cached[0] == mtime_ns:
            return cached[1]

        raw = json.loads(p.read_text(encoding="utf-8"))
        if not isinstance(raw, dict):
            logger.warning("Glossary at '%s' is not a JSON object; ignoring.", path)
            return {}
        glossary = _flatten_structured_glossary(raw)
        _glossary_cache[resolved] = (mtime_ns, glossary)
        logger.info("Loaded glossary with %d active rules from '%s'", len(glossary), p.name)
        return glossary
    except (json.JSONDecodeError, OSError) as exc:
        logger.warning("Failed to load glossary from '%s': %s", path, exc)
        return {}


@functools.lru_cache(maxsize=16)
def _compile_glossary(items: tuple[tuple[str, str], ...]) -> tuple[re.Pattern[str], dict[str, str]]:
    """Compile a single alternation regex with ASCII word boundaries to avoid partial-word corruption."""
    lookup = {wrong.lower(): right for wrong, right in items if wrong}
    ordered_keys = sorted((wrong for wrong, _ in items if wrong), key=len, reverse=True)

    parts: list[str] = []
    for k in ordered_keys:
        escaped = re.escape(k)
        if _ASCII_TOKEN_RE.match(k):
            parts.append(rf"(?<![A-Za-z0-9]){escaped}(?![A-Za-z0-9])")
        else:
            parts.append(escaped)

    pattern = re.compile("|".join(parts), flags=re.IGNORECASE)
    return pattern, lookup


def apply_glossary(text: str, glossary: dict[str, str]) -> str:
    """Replace known mistranscriptions in a single regex pass using the glossary mapping."""
    if not text or not glossary:
        return text
    items = tuple(glossary.items())
    if not any(k for k, _ in items):
        return text
    pattern, lookup = _compile_glossary(items)
    return pattern.sub(lambda m: lookup[m.group(0).lower()], text)


def clean(text: str, glossary: dict[str, str] | None = None) -> str:
    """Full text cleanup: strip diacritics, Western digits, collapse repetition, apply glossary."""
    if not text:
        return ""
    text = normalize_digits_and_diacritics(text)
    text = _WHITESPACE.sub(" ", text).strip()
    if not text:
        return ""
    text = collapse_repetition(text)
    if glossary:
        text = apply_glossary(text, glossary)
    return text
