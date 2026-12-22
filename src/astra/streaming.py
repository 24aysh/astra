"""Provider-independent streaming events."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Literal

from .llm.models import LLMResponse, ToolCall

if TYPE_CHECKING:
    from .agent import AgentResult, ToolExecution


@dataclass(frozen=True, repr=False)
class StreamEvent:
    """One streamed event.

    ``text_delta`` carries ``delta``. Agent streams also yield ``tool_call`` (with
    ``tool_call``) before a tool runs and ``tool_result`` (with ``tool_call`` and
    ``tool_execution``) after it finishes. The final ``completed`` event carries the
    ``response`` and, for agent streams, the ``result``.
    """

    type: Literal["text_delta", "tool_call", "tool_result", "completed"]
    delta: str = field(default="", repr=False)
    response: LLMResponse | None = field(default=None, repr=False)
    tool_call: ToolCall | None = field(default=None, repr=False)
    tool_execution: ToolExecution | None = field(default=None, repr=False)
    result: AgentResult | None = field(default=None, repr=False)

    def __repr__(self) -> str:
        return f"StreamEvent(type={self.type!r})"
