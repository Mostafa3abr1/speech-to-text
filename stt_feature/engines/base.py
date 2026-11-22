"""Base classes and data structures for STT engines."""
from abc import ABC, abstractmethod
from dataclasses import dataclass, field

import numpy as np


@dataclass
class Segment:
    """A single transcribed segment with start/end timestamps (in seconds)."""
    start: float
    end: float
    text: str


@dataclass
class Result:
    """The complete transcription result for an audio file."""
    engine: str
    segments: list[Segment] = field(default_factory=list)

    @property
    def text(self) -> str:
        """Full transcript as a single string."""
        return " ".join(s.text for s in self.segments if s.text).strip()

    @property
    def duration(self) -> float:
        """Total duration covered by segments (in seconds)."""
        if not self.segments:
            return 0.0
        return self.segments[-1].end - self.segments[0].start


class STTEngine(ABC):
    """Abstract base class for speech-to-text engines.

    Every engine does one thing: audio chunks in, one text per chunk out.
    Subclasses must set ``name`` and implement ``transcribe_chunks``.
    """

    name: str = "base"

    @abstractmethod
    def transcribe_chunks(
        self,
        chunks: list[np.ndarray],
        language: str | None = None,
        prompt: str | None = None,
    ) -> list[str]:
        """Transcribe a list of audio chunks (float32 mono arrays at 16 kHz).

        Args:
            chunks: List of numpy arrays, each containing a speech segment.
            language: Optional BCP-47 language code hint (e.g. "ar", "en").
            prompt: Optional initial prompt / context for the model.

        Returns:
            A list of transcription strings, one per input chunk.
        """
