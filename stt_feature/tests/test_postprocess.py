"""Unit tests for the postprocess module."""
import pytest
from postprocess import collapse_repetition, apply_glossary, clean, load_glossary


class TestCollapseRepetition:
    def test_no_repetition(self):
        assert collapse_repetition("hello world") == "hello world"

    def test_single_word_repeated(self):
        assert collapse_repetition("شكرا شكرا شكرا شكرا") == "شكرا"

    def test_phrase_repeated(self):
        text = "thank you thank you thank you thank you"
        result = collapse_repetition(text)
        assert result.count("thank you") == 1

    def test_two_repetitions_not_collapsed(self):
        """Two repetitions should NOT be collapsed (threshold is 3+)."""
        text = "hello hello"
        assert collapse_repetition(text) == "hello hello"

    def test_mixed_content_preserved(self):
        text = "before شكرا شكرا شكرا شكرا after"
        result = collapse_repetition(text)
        assert "before" in result
        assert "after" in result
        assert result.count("شكرا") == 1


class TestApplyGlossary:
    def test_simple_replacement(self):
        glossary = {"ماي اس كيو ال": "MySQL"}
        result = apply_glossary("نستخدم ماي اس كيو ال", glossary)
        assert "MySQL" in result

    def test_case_insensitive(self):
        glossary = {"mysql": "MySQL"}
        result = apply_glossary("we use MYSQL here", glossary)
        assert "MySQL" in result

    def test_empty_glossary(self):
        assert apply_glossary("hello", {}) == "hello"

    def test_no_match(self):
        glossary = {"xyz": "abc"}
        assert apply_glossary("hello world", glossary) == "hello world"


class TestClean:
    def test_whitespace_normalization(self):
        assert clean("  hello   world  ") == "hello world"

    def test_full_pipeline(self):
        glossary = {"ماي اس كيو ال": "MySQL"}
        text = "  نستخدم  ماي اس كيو ال  "
        result = clean(text, glossary)
        assert "MySQL" in result
        assert not result.startswith(" ")

    def test_empty_string(self):
        assert clean("") == ""

    def test_none_glossary(self):
        assert clean("hello world", None) == "hello world"


class TestLoadGlossary:
    def test_nonexistent_file(self):
        assert load_glossary("nonexistent_file_xyz.json") == {}

    def test_load_real_glossary(self, tmp_path):
        p = tmp_path / "test_glossary.json"
        p.write_text('{"foo": "bar"}', encoding="utf-8")
        result = load_glossary(str(p))
        assert result == {"foo": "bar"}

    def test_invalid_json(self, tmp_path):
        p = tmp_path / "bad.json"
        p.write_text("not valid json {{{", encoding="utf-8")
        result = load_glossary(str(p))
        assert result == {}
