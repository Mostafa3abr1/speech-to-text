"""Unit tests for the exporters module."""
import json

import pytest
from engines.base import Result, Segment
from exporters import to_txt, to_json, to_srt, _ts, EXPORTERS


@pytest.fixture
def sample_result() -> Result:
    return Result(
        engine="test",
        segments=[
            Segment(start=0.5, end=3.2, text="Hello world"),
            Segment(start=4.0, end=7.8, text="This is a test"),
            Segment(start=10.0, end=12.5, text="مرحبا بالعالم"),
        ],
    )


@pytest.fixture
def empty_result() -> Result:
    return Result(engine="test", segments=[])


class TestToTxt:
    def test_basic(self, sample_result):
        txt = to_txt(sample_result)
        assert "Hello world" in txt
        assert "This is a test" in txt
        assert "مرحبا بالعالم" in txt

    def test_empty(self, empty_result):
        assert to_txt(empty_result) == ""


class TestToJson:
    def test_valid_json(self, sample_result):
        output = to_json(sample_result)
        data = json.loads(output)
        assert data["engine"] == "test"
        assert len(data["segments"]) == 3
        assert data["segments"][0]["start"] == 0.5
        assert data["text"] == sample_result.text

    def test_arabic_not_escaped(self, sample_result):
        output = to_json(sample_result)
        assert "مرحبا" in output  # ensure_ascii=False

    def test_empty_result(self, empty_result):
        data = json.loads(to_json(empty_result))
        assert data["segments"] == []
        assert data["text"] == ""

    def test_has_duration(self, sample_result):
        data = json.loads(to_json(sample_result))
        assert "duration" in data
        assert data["duration"] > 0


class TestToSrt:
    def test_format(self, sample_result):
        srt = to_srt(sample_result)
        lines = srt.strip().split("\n")
        # First segment starts with index "1"
        assert lines[0] == "1"
        # Check timestamp arrow
        assert "-->" in lines[1]

    def test_all_segments_present(self, sample_result):
        srt = to_srt(sample_result)
        assert "Hello world" in srt
        assert "This is a test" in srt
        assert "مرحبا بالعالم" in srt

    def test_empty_result(self, empty_result):
        assert to_srt(empty_result) == ""


class TestTimestampFormatter:
    def test_zero(self):
        assert _ts(0.0) == "00:00:00,000"

    def test_basic(self):
        assert _ts(1.5) == "00:00:01,500"

    def test_minutes(self):
        assert _ts(90.0) == "00:01:30,000"

    def test_hours(self):
        assert _ts(3661.123) == "01:01:01,123"


class TestExportersRegistry:
    def test_all_formats_registered(self):
        assert set(EXPORTERS.keys()) == {"txt", "json", "srt"}
