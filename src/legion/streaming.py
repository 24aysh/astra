"""Provider-independent streaming events."""

from dataclasses import dataclass, field
from typing import Literal

from .llm.models import LLMResponse


@dataclass(frozen=True, repr=False)
class StreamEvent:
    type: Literal["text_delta", "completed"]
    delta: str = field(default="", repr=False)
    response: LLMResponse | None = field(default=None, repr=False)

    def __repr__(self) -> str:
        return f"StreamEvent(type={self.type!r})"
