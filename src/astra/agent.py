"""Bounded, one-run agent execution with explicit function tools."""

from __future__ import annotations

import hashlib
import json
import logging
import time
from collections.abc import AsyncGenerator, AsyncIterator, Generator, Iterator, Sequence
from contextlib import aclosing, closing
from copy import deepcopy
from dataclasses import dataclass
from enum import Enum
from math import ceil, floor
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, TypeAdapter, ValidationError

from .context import CompactionEvent, CompactionResult, ContextPolicy, Conversation
from .exceptions import (
    AgentConfigurationError,
    AgentError,
    ContextBudgetExceededError,
    DelegationError,
    DelegationLimitError,
    InvalidMessageError,
    MaxIterationsError,
    MaxToolCallsError,
    ToolCallError,
    ToolExecutionError,
)
from .llm import LLM, LLMResponse, Message, ToolCall, Usage
from .llm._openai import encode_messages
from .memory import EmbeddingUsage, MemoryHit, MemoryPolicy, MemoryUpdateResult
from .memory_runtime import arecall, aupdate_memory, recall, update_memory
from .streaming import StreamEvent
from .tools import Tool, tool

ToolErrorMode = Literal["return", "raise"]

DEFAULT_MAX_ITERATIONS = 50
DEFAULT_MAX_TOOL_CALLS = 150
_MAX_ERROR_CHARS = 2000
_PARTIAL_ATTRIBUTE = "_astra_partial_result"


@dataclass(repr=False)
class DelegationRecord:
    tool_call_id: str
    worker_role: str
    worker_goal: str
    instruction: str
    output: str | None
    result: AgentResult | None
    duration: float

    def __repr__(self) -> str:
        return "DelegationRecord()"


class ToolExecution(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid")
    tool_call_id: str = Field(repr=False)
    name: str = Field(repr=False)
    arguments: str = Field(repr=False)
    output: str = Field(repr=False)
    duration: float = Field(ge=0)
    error: bool = False


class Step(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid")
    response: LLMResponse = Field(repr=False)
    tool_executions: list[ToolExecution] = Field(repr=False)


class AgentResult(BaseModel):
    """Final or exception-attached partial data for one agent run."""

    model_config = ConfigDict(strict=True, extra="forbid", arbitrary_types_allowed=True)
    output: str = Field(repr=False)
    response: LLMResponse = Field(repr=False)
    messages: list[Message] = Field(repr=False)
    usage: Usage
    iterations: int = Field(ge=1)
    steps: list[Step] = Field(repr=False)
    conversation: Conversation | None = Field(default=None, repr=False)
    compactions: list[CompactionEvent] = Field(default_factory=list)
    input_token_counts: list[int] = Field(default_factory=list)
    request_items: list[dict[str, Any]] = Field(default_factory=list, repr=False)
    recalled: list[MemoryHit] = Field(default_factory=list, repr=False)
    memory_update: MemoryUpdateResult | None = Field(default=None, repr=False)
    memory_embedding_usage: EmbeddingUsage = Field(default_factory=EmbeddingUsage)
    delegations: list[DelegationRecord] = Field(default_factory=list, repr=False)
    worker_usage: Usage = Field(
        default_factory=lambda: Usage(prompt_tokens=0, completion_tokens=0, total_tokens=0)
    )

    @property
    def total_usage(self) -> Usage:
        return _sum_usage(self.usage, self.worker_usage)

    def __str__(self) -> str:
        return self.output


def partial_result(error: BaseException) -> AgentResult | None:
    """Return the work an agent run finished before ``error`` stopped it.

    Every exception that escapes ``Agent.run``, ``arun``, ``stream`` or ``astream`` after the
    first model response, including ``KeyboardInterrupt`` and task cancellation, carries a
    partial result. When the run was given a ``conversation``, the partial result's
    ``conversation`` holds everything the turn did, so the next turn can continue from it.
    """
    value = getattr(error, _PARTIAL_ATTRIBUTE, None)
    return value if isinstance(value, AgentResult) else None


def _attach_partial(error: BaseException, value: AgentResult | None) -> None:
    if value is None or isinstance(error, GeneratorExit):
        return
    try:
        setattr(error, _PARTIAL_ATTRIBUTE, value)
    except (AttributeError, TypeError):
        pass


def _own_partial(error: BaseException, state: _Run) -> AgentResult | None:
    """Reuse the partial result a run already attached to its own error, if any."""
    if isinstance(error, AgentError):
        for name in ("result", "partial_result"):
            existing = getattr(error, name, None)
            if isinstance(existing, AgentResult) and any(existing is item for item in state.issued):
                return existing
    return state.partial(_stop_reason(error))


def _positive_limit(value: int, name: str) -> int:
    if type(value) is not int or value < 1:
        raise AgentConfigurationError(f"{name} must be a positive integer.")
    return value


def _optional_text(value: str | None, name: str) -> str | None:
    if value is not None and (not isinstance(value, str) or not value.strip()):
        raise AgentConfigurationError(f"{name} must be a nonblank string when provided.")
    return value


def _sum_usage(left: Usage, right: Usage) -> Usage:
    return Usage(
        prompt_tokens=left.prompt_tokens + right.prompt_tokens,
        completion_tokens=left.completion_tokens + right.completion_tokens,
        total_tokens=left.total_tokens + right.total_tokens,
    )


def _delegation_usage(records: Sequence[DelegationRecord]) -> Usage:
    total = Usage(prompt_tokens=0, completion_tokens=0, total_tokens=0)
    for record in records:
        if record.result is not None:
            total = _sum_usage(total, record.result.usage)
    return total


def _serialize(value: Any) -> str:
    if isinstance(value, str):
        return value
    if value is not None and not isinstance(value, (bool, int, float, list, dict, Enum, BaseModel)):
        raise TypeError("Unsupported tool return type.")
    adapter: TypeAdapter[Any] = TypeAdapter(Any)
    normalized = adapter.dump_python(value, mode="json")
    return json.dumps(
        normalized, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False
    )


def _clip(text: str) -> str:
    if len(text) <= _MAX_ERROR_CHARS:
        return text
    return text[: _MAX_ERROR_CHARS - 15] + " …[truncated]"


def _error_output(error: BaseException) -> str:
    detail = str(error).strip()
    name = type(error).__name__
    return _clip(f"Error: {name}: {detail}" if detail else f"Error: {name}")


def _argument_problem(name: str, error: Exception) -> str:
    if isinstance(error, ValidationError):
        parts = []
        for issue in error.errors(include_url=False, include_input=False):
            location = ".".join(str(part) for part in issue.get("loc", ())) or "arguments"
            parts.append(f"{location}: {issue.get('msg', 'invalid value')}")
        detail = "; ".join(parts) or "invalid value"
    else:
        detail = str(error) or "arguments must be a JSON object"
    return _clip(f"Error: invalid arguments for tool {name!r}: {detail}")


def _text_size(value: Any) -> int:
    if isinstance(value, str):
        return len(value)
    if isinstance(value, dict):
        return sum(_text_size(item) for item in value.values())
    if isinstance(value, (list, tuple)):
        return sum(_text_size(item) for item in value)
    return 0


def _estimate_items(items: Sequence[dict[str, Any]]) -> int:
    """Rough, provider-free token estimate: about four characters per token."""
    return ceil(_text_size(list(items)) / 4) + 4 * len(items)


def _estimate_tools(tools: Sequence[Tool]) -> int:
    return sum(
        ceil(len(json.dumps(item.parameters)) / 4) + ceil(len(item.description) / 4) + 8
        for item in tools
    )


class _Run:
    """Mutable state for one agent run, shared by the run loop and partial results."""

    def __init__(
        self,
        agent: Agent,
        input: str,
        conversation: Conversation | None,
        history: list[dict[str, Any]],
        run_messages: list[Message],
        request_limit: int,
        tool_limit: int,
        effective_tools: tuple[Tool, ...],
        memory_query: str,
    ) -> None:
        self.agent = agent
        self.input = input
        self.conversation = conversation
        self.history = history
        self.run_messages = run_messages
        self.request_limit = request_limit
        self.tool_limit = tool_limit
        self.effective_tools = effective_tools
        self.memory_query = memory_query
        self.started = time.monotonic()
        self.delegations: list[DelegationRecord] = []
        self.recalled: list[MemoryHit] = []
        self.memory_usage = EmbeddingUsage()
        self.usage = Usage(prompt_tokens=0, completion_tokens=0, total_tokens=0)
        self.steps: list[Step] = []
        self.counts: list[int] = []
        self.events: list[CompactionEvent] = []
        self.executed = 0
        self.snapshot: list[Message] = []
        self.pending: LLMResponse | None = None
        self.last_input_tokens: int | None = None
        self.last_item_count = 0
        self.final: AgentResult | None = None
        self.issued: list[AgentResult] = []

    def record(self, response: LLMResponse, snapshot: list[Message]) -> Step:
        self.snapshot = snapshot
        self.usage = _sum_usage(self.usage, response.usage)
        if response.usage.prompt_tokens > 0:
            self.last_input_tokens = response.usage.prompt_tokens
            self.last_item_count = len(encode_messages(snapshot))
        else:
            self.last_input_tokens = None
        step = Step(response=response, tool_executions=[])
        self.steps.append(step)
        return step

    def partial(self, reason: str) -> AgentResult | None:
        if self.final is not None:
            return self.final
        if not self.steps:
            return None
        agent = self.agent
        try:
            result = agent._result(
                self.steps[-1].response,
                self.snapshot,
                self.usage,
                self.steps,
                compactions=self.events,
                input_token_counts=self.counts,
                delegations=self.delegations,
            )
            result.recalled = list(self.recalled)
            result.memory_embedding_usage = self.memory_usage
        except Exception:
            return None
        if self.conversation is not None:
            try:
                result.conversation = agent._partial_conversation(self, reason)
            except Exception:
                result.conversation = None
        self.issued.append(result)
        return result


def _stop_reason(error: BaseException) -> str:
    if isinstance(error, MaxIterationsError):
        return "the run reached its request limit before this call ran"
    if isinstance(error, MaxToolCallsError):
        return "the run reached its tool-call limit before this call ran"
    if isinstance(error, (KeyboardInterrupt, SystemExit)) or type(error).__name__ == (
        "CancelledError"
    ):
        return "the run was interrupted before this call finished"
    return "the run stopped with an error before this call finished"


class AgentStream:
    """Iterator over one streamed agent run.

    Yields ``text_delta``, ``tool_call``, ``tool_result`` and a final ``completed`` event.
    ``partial_result`` is available at any time, including after an exception or
    ``KeyboardInterrupt`` in the loop that consumes the stream.
    """

    __slots__ = ("_events", "_state")

    def __init__(self, events: Iterator[StreamEvent], state: _Run) -> None:
        self._events = events
        self._state = state

    def __repr__(self) -> str:
        return "AgentStream()"

    def __iter__(self) -> AgentStream:
        return self

    def __next__(self) -> StreamEvent:
        return next(self._events)

    def close(self) -> None:
        close = getattr(self._events, "close", None)
        if callable(close):
            close()

    @property
    def result(self) -> AgentResult | None:
        """The final result once the ``completed`` event has been yielded."""
        return self._state.final

    @property
    def partial_result(self) -> AgentResult | None:
        return self._state.partial("the run was interrupted before this call finished")


class AsyncAgentStream:
    """Async iterator over one streamed agent run; see ``AgentStream``."""

    __slots__ = ("_events", "_state")

    def __init__(self, events: AsyncIterator[StreamEvent], state: _Run) -> None:
        self._events = events
        self._state = state

    def __repr__(self) -> str:
        return "AsyncAgentStream()"

    def __aiter__(self) -> AsyncAgentStream:
        return self

    async def __anext__(self) -> StreamEvent:
        return await self._events.__anext__()

    async def aclose(self) -> None:
        close = getattr(self._events, "aclose", None)
        if callable(close):
            await close()

    @property
    def result(self) -> AgentResult | None:
        return self._state.final

    @property
    def partial_result(self) -> AgentResult | None:
        return self._state.partial("the run was interrupted before this call finished")


class Agent:
    """Reusable agent configuration; mutable execution state is per call."""

    __slots__ = (
        "_llm",
        "_role",
        "_goal",
        "_persona",
        "_instructions",
        "_system_prompt",
        "_tools",
        "_max_iterations",
        "_max_tool_calls",
        "_tool_errors",
        "_context",
        "_memory",
        "_delegation",
        "_max_workers",
    )

    def __init__(
        self,
        *,
        llm: LLM,
        role: str,
        goal: str,
        persona: str | None = None,
        instructions: str | None = None,
        system_prompt: str | None = None,
        tools: Sequence[Tool] | None = None,
        max_iterations: int = DEFAULT_MAX_ITERATIONS,
        max_tool_calls: int = DEFAULT_MAX_TOOL_CALLS,
        tool_errors: ToolErrorMode = "return",
        context: ContextPolicy | None = None,
        memory: MemoryPolicy | None = None,
        delegation: bool = False,
        max_workers: int = 2,
    ) -> None:
        if not isinstance(llm, LLM):
            raise AgentConfigurationError("llm must be an LLM instance.")
        for name, value in (("role", role), ("goal", goal)):
            if not isinstance(value, str) or not value.strip():
                raise AgentConfigurationError(f"{name} must be a nonblank string.")
        _optional_text(persona, "persona")
        _optional_text(instructions, "instructions")
        _optional_text(system_prompt, "system_prompt")
        if system_prompt is not None and (persona is not None or instructions is not None):
            raise AgentConfigurationError(
                "system_prompt replaces the generated prompt; do not combine it with "
                "persona or instructions."
            )
        if tool_errors not in ("return", "raise"):
            raise AgentConfigurationError("tool_errors must be 'return' or 'raise'.")
        if tools is None:
            selected: tuple[Tool, ...] = ()
        elif isinstance(tools, (str, bytes)) or not isinstance(tools, Sequence):
            raise AgentConfigurationError("tools must be a sequence of Tool objects.")
        else:
            selected = tuple(tools)
        if any(not isinstance(item, Tool) for item in selected):
            raise AgentConfigurationError("tools must contain only Tool objects.")
        if len({item.name for item in selected}) != len(selected):
            raise AgentConfigurationError("tool names must be unique.")
        if type(delegation) is not bool:
            raise AgentConfigurationError("delegation must be a bool.")
        if delegation and any(item.name == "delegate" for item in selected):
            raise AgentConfigurationError("delegate is reserved when delegation is enabled.")
        if len({item.is_async for item in selected}) > 1:
            raise AgentConfigurationError("sync and async tools cannot be mixed.")
        self._llm = llm
        self._role = role
        self._goal = goal
        self._persona = persona
        self._instructions = instructions
        self._tools = selected
        self._max_iterations = _positive_limit(max_iterations, "max_iterations")
        self._max_tool_calls = _positive_limit(max_tool_calls, "max_tool_calls")
        self._tool_errors: ToolErrorMode = tool_errors
        if context is not None and not isinstance(context, ContextPolicy):
            raise AgentConfigurationError("context must be a ContextPolicy.")
        self._context = context
        if memory is not None and not isinstance(memory, MemoryPolicy):
            raise AgentConfigurationError("memory must be a MemoryPolicy.")
        self._memory = memory
        self._delegation = delegation
        self._max_workers = _positive_limit(max_workers, "max_workers")
        if system_prompt is not None:
            self._system_prompt = system_prompt
        else:
            parts = [f"You are {role}.", f"Your goal: {goal}"]
            if persona is not None:
                parts.append(f"Persona: {persona}")
            if instructions is not None:
                parts.append(instructions)
            self._system_prompt = "\n\n".join(parts)

    def __repr__(self) -> str:
        return "Agent()"

    @property
    def llm(self) -> LLM:
        return self._llm

    @property
    def role(self) -> str:
        return self._role

    @property
    def goal(self) -> str:
        return self._goal

    @property
    def persona(self) -> str | None:
        return self._persona

    @property
    def instructions(self) -> str | None:
        return self._instructions

    @property
    def system_prompt(self) -> str:
        return self._system_prompt

    @property
    def tools(self) -> tuple[Tool, ...]:
        return self._tools

    @property
    def max_iterations(self) -> int:
        return self._max_iterations

    @property
    def max_tool_calls(self) -> int:
        return self._max_tool_calls

    @property
    def tool_errors(self) -> ToolErrorMode:
        return self._tool_errors

    @property
    def context(self) -> ContextPolicy | None:
        return self._context

    @property
    def memory(self) -> MemoryPolicy | None:
        return self._memory

    @property
    def delegation(self) -> bool:
        return self._delegation

    @property
    def max_workers(self) -> int:
        return self._max_workers

    def _effective_tools(self, async_mode: bool) -> tuple[Tool, ...]:
        if not self._delegation:
            return self._tools
        description = (
            "Create a non-delegating worker for a bounded subtask. Give it a role, goal, "
            "and self-contained instruction."
        )
        if async_mode:

            async def adelegate(role: str, goal: str, instruction: str) -> str:
                return ""

            delegate_tool = tool(name="delegate", description=description)(adelegate)
        else:

            def delegate(role: str, goal: str, instruction: str) -> str:
                return ""

            delegate_tool = tool(name="delegate", description=description)(delegate)
        return (*self._tools, delegate_tool)

    def _worker(self, arguments: dict[str, Any]) -> Agent:
        return Agent(
            llm=self._llm,
            role=arguments["role"],
            goal=arguments["goal"],
            max_iterations=1,
        )

    @staticmethod
    def _log_delegation(
        call_id: str, ordinal: int, duration: float, result: AgentResult | None
    ) -> None:
        logging.getLogger("astra").debug(
            "Delegation finished",
            extra={
                "tool_call_id": call_id,
                "worker_ordinal": ordinal,
                "duration": duration,
                "status": "completed" if result is not None else "failed",
                "usage": result.usage.model_dump() if result is not None else None,
            },
        )

    def _log_delegation_run(
        self, records: list[DelegationRecord], duration: float, usage: Usage
    ) -> None:
        if not self._delegation:
            return
        logging.getLogger("astra").debug(
            "Delegating agent run finished",
            extra={
                "model": self._llm._safe_model(),
                "delegation_count": len(records),
                "duration": duration,
                "usage": usage.model_dump(),
            },
        )

    def _prompt_digest(self) -> str:
        return hashlib.sha256(self._system_prompt.encode("utf-8")).hexdigest()

    def _history(self, conversation: Conversation | None) -> list[dict[str, Any]]:
        if conversation is None:
            return []
        if not isinstance(conversation, Conversation):
            raise AgentConfigurationError("conversation must be a Conversation.")
        items = list(conversation.items)
        if conversation.model is None or conversation.model == self._llm.model:
            return items
        # Another model wrote this history. Messages and tool calls carry over; reasoning
        # items and provider item ids are model-specific, so they are dropped.
        if any(item.get("type") == "compaction" for item in items):
            raise AgentConfigurationError(
                "Compacted conversations cannot move to another model; "
                "start a new Conversation or keep the original model."
            )
        carried = []
        for item in items:
            if item.get("type") == "reasoning":
                continue
            copied = dict(item)
            if copied.get("type") in ("function_call", "message") or copied.get("role"):
                copied.pop("id", None)
                copied.pop("status", None)
            carried.append(copied)
        return carried

    @staticmethod
    def _with_history(run_messages: list[Message], history: list[dict[str, Any]]) -> list[Message]:
        if not history:
            return run_messages
        carrier = Message(role="assistant", content="", response_items=deepcopy(history))
        return [run_messages[0], carrier, *run_messages[1:]]

    @staticmethod
    def _restore_input(items: list[dict[str, Any]], original_input: str | None) -> None:
        if original_input is None:
            return
        for item in reversed(items):
            if item.get("role") == "user":
                item["content"] = original_input
                break

    def _new_conversation(
        self,
        request_items: list[dict[str, Any]],
        response: LLMResponse,
        original_input: str | None = None,
    ) -> Conversation:
        stored = deepcopy(request_items[1:])
        self._restore_input(stored, original_input)
        return Conversation._from_items(
            stored + deepcopy(response.output_items),
            self._llm.model,
            self._prompt_digest(),
        )

    def _partial_conversation(self, state: _Run, reason: str) -> Conversation:
        messages = list(self._with_history(state.run_messages, state.history))
        if state.pending is not None:
            messages.append(self._assistant_message(state.pending))
        items = deepcopy(encode_messages(messages)[1:])
        self._restore_input(items, state.input if state.recalled else None)
        pending: list[str] = []
        for item in items:
            if item.get("type") == "function_call":
                pending.append(item["call_id"])
            elif item.get("type") == "function_call_output" and item.get("call_id") in pending:
                pending.remove(item["call_id"])
        for call_id in pending:
            items.append(
                {
                    "type": "function_call_output",
                    "call_id": call_id,
                    "output": f"No result: {reason}.",
                }
            )
        return Conversation._from_items(items, self._llm.model, self._prompt_digest())

    @staticmethod
    def _assistant_message(response: LLMResponse) -> Message:
        return Message(
            role="assistant",
            content=response.content,
            tool_calls=response.tool_calls or None,
            response_items=response.output_items or None,
        )

    def _compaction_event(self, before: int, after: int, old: int, new: int) -> CompactionEvent:
        event = CompactionEvent(before, after, old, new)
        logging.getLogger("astra").debug(
            "Conversation compacted",
            extra={
                "model": self._llm._safe_model(),
                "input_tokens_before": before,
                "input_tokens_after": after,
                "items_before": old,
                "items_after": new,
            },
        )
        return event

    def _uses_provider_counts(self) -> bool:
        return self._context is not None and self._context.token_counter == "provider"

    def _estimate(
        self,
        messages: list[Message],
        tools: tuple[Tool, ...],
        state: _Run | None = None,
    ) -> int:
        items = encode_messages(messages)
        if (
            state is not None
            and state.last_input_tokens is not None
            and state.last_item_count <= len(items)
        ):
            return state.last_input_tokens + _estimate_items(items[state.last_item_count :])
        return _estimate_items(items) + _estimate_tools(tools)

    def _count(
        self, messages: list[Message], tools: tuple[Tool, ...], state: _Run | None = None
    ) -> int:
        if self._uses_provider_counts():
            return self._llm.count_input_tokens(messages, tools=tools or None)
        return self._estimate(messages, tools, state)

    async def _acount(
        self, messages: list[Message], tools: tuple[Tool, ...], state: _Run | None = None
    ) -> int:
        if self._uses_provider_counts():
            return await self._llm.acount_input_tokens(messages, tools=tools or None)
        return self._estimate(messages, tools, state)

    def _preflight_context(self, state: _Run) -> None:
        policy = self._context
        if policy is None:
            return
        run_messages, history, tools = state.run_messages, state.history, state.effective_tools
        budget = policy.max_context_tokens - policy.output_reserve
        before = self._count(self._with_history(run_messages, history), tools, state)
        state.counts.append(before)
        threshold = max(1, floor(budget * policy.compact_at_ratio))
        if before >= threshold and history:
            history_count = self._count(
                [run_messages[0], self._with_history(run_messages, history)[1]], tools
            )
            if history_count > policy.max_context_tokens:
                raise ContextBudgetExceededError(history_count, policy.max_context_tokens)
            compacted = self._llm._compact_items(history)
            Conversation._from_items(compacted, self._llm.model, self._prompt_digest())
            state.last_input_tokens = None
            after = self._count(self._with_history(run_messages, compacted), tools)
            state.counts.append(after)
            state.events.append(self._compaction_event(before, after, len(history), len(compacted)))
            state.history = compacted
            before = after
        if before > budget:
            raise ContextBudgetExceededError(before, budget)

    async def _apreflight_context(self, state: _Run) -> None:
        policy = self._context
        if policy is None:
            return
        run_messages, history, tools = state.run_messages, state.history, state.effective_tools
        budget = policy.max_context_tokens - policy.output_reserve
        before = await self._acount(self._with_history(run_messages, history), tools, state)
        state.counts.append(before)
        threshold = max(1, floor(budget * policy.compact_at_ratio))
        if before >= threshold and history:
            history_count = await self._acount(
                [run_messages[0], self._with_history(run_messages, history)[1]], tools
            )
            if history_count > policy.max_context_tokens:
                raise ContextBudgetExceededError(history_count, policy.max_context_tokens)
            compacted = await self._llm._acompact_items(history)
            Conversation._from_items(compacted, self._llm.model, self._prompt_digest())
            state.last_input_tokens = None
            after = await self._acount(self._with_history(run_messages, compacted), tools)
            state.counts.append(after)
            state.events.append(self._compaction_event(before, after, len(history), len(compacted)))
            state.history = compacted
            before = after
        if before > budget:
            raise ContextBudgetExceededError(before, budget)

    def compact(self, conversation: Conversation) -> CompactionResult:
        history = self._history(conversation)
        if self._context is None or not history:
            raise AgentConfigurationError(
                "Compaction requires a bound, nonempty conversation and policy."
            )
        system = Message(role="system", content=self._system_prompt)
        effective_tools = self._effective_tools(False)
        before = self._count(self._with_history([system], history), effective_tools)
        if before > self._context.max_context_tokens:
            raise ContextBudgetExceededError(before, self._context.max_context_tokens)
        new_items = self._llm._compact_items(history)
        result = Conversation._from_items(new_items, self._llm.model, self._prompt_digest())
        after = self._count(self._with_history([system], new_items), effective_tools)
        return CompactionResult(
            result, self._compaction_event(before, after, len(history), len(new_items))
        )

    async def acompact(self, conversation: Conversation) -> CompactionResult:
        history = self._history(conversation)
        if self._context is None or not history:
            raise AgentConfigurationError(
                "Compaction requires a bound, nonempty conversation and policy."
            )
        system = Message(role="system", content=self._system_prompt)
        effective_tools = self._effective_tools(True)
        before = await self._acount(self._with_history([system], history), effective_tools)
        if before > self._context.max_context_tokens:
            raise ContextBudgetExceededError(before, self._context.max_context_tokens)
        new_items = await self._llm._acompact_items(history)
        result = Conversation._from_items(new_items, self._llm.model, self._prompt_digest())
        after = await self._acount(self._with_history([system], new_items), effective_tools)
        return CompactionResult(
            result, self._compaction_event(before, after, len(history), len(new_items))
        )

    def _prepare(
        self,
        input: str,
        conversation: Conversation | None,
        async_mode: bool,
        max_iterations: int | None,
        max_tool_calls: int | None,
        memory_query: str | None,
    ) -> _Run:
        history = self._history(conversation)
        if not isinstance(input, str) or not input.strip():
            raise InvalidMessageError("Agent input must be a nonblank string.")
        if memory_query is not None and (
            not isinstance(memory_query, str) or not memory_query.strip()
        ):
            raise InvalidMessageError("memory_query must be a nonblank string when provided.")
        requests = (
            self._max_iterations
            if max_iterations is None
            else _positive_limit(max_iterations, "max_iterations")
        )
        calls = (
            self._max_tool_calls
            if max_tool_calls is None
            else _positive_limit(max_tool_calls, "max_tool_calls")
        )
        if self._tools and self._tools[0].is_async != async_mode:
            raise AgentConfigurationError("Tool mode is incompatible with this run method.")
        run_messages = [
            Message(role="system", content=self._system_prompt),
            Message(role="user", content=input),
        ]
        return _Run(
            self,
            input,
            conversation,
            history,
            run_messages,
            requests,
            calls,
            self._effective_tools(async_mode),
            memory_query if memory_query is not None else input,
        )

    def _preflight(
        self, response: LLMResponse, effective_tools: tuple[Tool, ...]
    ) -> list[tuple[ToolCall, Tool | None, dict[str, Any], str | None]]:
        """Validate every call before any runs; problems become model-visible errors."""
        available = {item.name: item for item in effective_tools}
        seen: set[str] = set()
        prepared: list[tuple[ToolCall, Tool | None, dict[str, Any], str | None]] = []
        for call in response.tool_calls:
            if call.id in seen:
                raise ToolCallError(call.id, "invalid_arguments", response=response)
            seen.add(call.id)
            selected = available.get(call.name)
            if selected is None:
                if self._tool_errors == "raise":
                    raise ToolCallError(call.id, "unknown_tool", response=response)
                names = ", ".join(sorted(available)) or "none"
                prepared.append(
                    (
                        call,
                        None,
                        {},
                        _clip(f"Error: no tool named {call.name!r}. Available tools: {names}."),
                    )
                )
                continue
            try:
                parsed = json.loads(call.arguments) if call.arguments.strip() else {}
                if not isinstance(parsed, dict):
                    raise ValueError("arguments must be a JSON object")
                arguments = selected._validate(parsed)
                if (
                    selected.name == "delegate"
                    and self._delegation
                    and any(not arguments[name].strip() for name in ("role", "goal", "instruction"))
                ):
                    raise ValueError("role, goal and instruction must be nonblank")
            except (ValueError, ValidationError, TypeError) as error:
                if self._tool_errors == "raise":
                    raise ToolCallError(call.id, "invalid_arguments", response=response) from None
                prepared.append((call, selected, {}, _argument_problem(call.name, error)))
                continue
            prepared.append((call, selected, arguments, None))
        return prepared

    def _result(
        self,
        response: LLMResponse,
        snapshot: list[Message],
        usage: Usage,
        steps: list[Step],
        conversation: Conversation | None = None,
        compactions: list[CompactionEvent] | None = None,
        input_token_counts: list[int] | None = None,
        original_input: str | None = None,
        delegations: list[DelegationRecord] | None = None,
    ) -> AgentResult:
        request_items = encode_messages(snapshot)
        return AgentResult(
            output=response.content,
            response=response,
            messages=[message.model_copy(deep=True) for message in snapshot],
            usage=usage,
            iterations=len(steps),
            steps=steps,
            conversation=(
                self._new_conversation(request_items, response, original_input)
                if conversation is not None
                else None
            ),
            compactions=list(compactions or []),
            input_token_counts=list(input_token_counts or []),
            request_items=deepcopy(request_items),
            delegations=list(delegations or []),
            worker_usage=_delegation_usage(delegations or []),
        )

    def _final_result(self, state: _Run, response: LLMResponse) -> AgentResult:
        result = self._result(
            response,
            state.snapshot,
            state.usage,
            state.steps,
            state.conversation,
            state.events,
            state.counts,
            state.input if state.recalled else None,
            state.delegations,
        )
        result.recalled = state.recalled
        result.memory_embedding_usage = state.memory_usage
        return result

    def _log_finish(self, state: _Run, result: AgentResult) -> None:
        if self._memory is not None:
            logging.getLogger("astra").debug(
                "Agent memory finished",
                extra={
                    "recalled_count": len(result.recalled),
                    "write_count": len(result.memory_update.writes)
                    if result.memory_update is not None
                    else 0,
                    "summary_calls": result.memory_update.summary_calls
                    if result.memory_update is not None
                    else 0,
                    "embedding_calls": result.memory_embedding_usage.calls,
                },
            )
        self._log_delegation_run(
            state.delegations, time.monotonic() - state.started, result.total_usage
        )

    def _check_response(self, state: _Run, response: LLMResponse) -> None:
        """Validate a tool-calling response and enforce the run's budgets."""
        if (
            response.finish_reason != "tool_calls"
            or not response.tool_calls
            or not state.effective_tools
        ):
            raise AgentError("Agent did not produce a complete response.", response=response)
        state.pending = response
        if len(state.steps) >= state.request_limit:
            raise MaxIterationsError(self._limit_partial(state, MaxIterationsError))
        if state.executed + len(response.tool_calls) > state.tool_limit:
            raise MaxToolCallsError(self._limit_partial(state, MaxToolCallsError))

    @staticmethod
    def _limit_partial(state: _Run, kind: type[AgentError]) -> AgentResult:
        reason = (
            "the run reached its request limit before this call ran"
            if kind is MaxIterationsError
            else "the run reached its tool-call limit before this call ran"
        )
        result = state.partial(reason)
        if result is None:  # pragma: no cover - a response always precedes a limit
            raise AgentError("Agent run state is inconsistent.")
        return result

    def _delegation_failed(
        self, state: _Run, call: ToolCall, arguments: dict[str, Any], started: float
    ) -> DelegationError:
        duration = time.monotonic() - started
        state.delegations.append(
            DelegationRecord(
                call.id,
                arguments["role"],
                arguments["goal"],
                arguments["instruction"],
                None,
                None,
                duration,
            )
        )
        self._log_delegation(call.id, len(state.delegations), duration, None)
        partial = state.partial("the run stopped with an error before this call finished")
        assert partial is not None
        return DelegationError(partial, call.id)

    def _delegation_done(
        self,
        state: _Run,
        call: ToolCall,
        arguments: dict[str, Any],
        started: float,
        worker_result: AgentResult,
    ) -> str:
        duration = time.monotonic() - started
        state.delegations.append(
            DelegationRecord(
                call.id,
                arguments["role"],
                arguments["goal"],
                arguments["instruction"],
                worker_result.output,
                worker_result,
                duration,
            )
        )
        self._log_delegation(call.id, len(state.delegations), duration, worker_result)
        return worker_result.output

    def _check_worker_budget(self, state: _Run) -> None:
        if len(state.delegations) >= self._max_workers:
            partial = state.partial("the run stopped with an error before this call finished")
            assert partial is not None
            raise DelegationLimitError(partial, self._max_workers)

    @staticmethod
    def _tool_done(
        state: _Run,
        step: Step,
        call: ToolCall,
        output: str,
        started: float,
        failed: bool,
    ) -> ToolExecution:
        execution = ToolExecution(
            tool_call_id=call.id,
            name=call.name,
            arguments=call.arguments,
            output=output,
            duration=time.monotonic() - started,
            error=failed,
        )
        step.tool_executions.append(execution)
        state.run_messages.append(Message(role="tool", tool_call_id=call.id, content=output))
        state.executed += 1
        return execution

    # -- synchronous run loop -------------------------------------------------------------

    def _events(
        self, state: _Run, stream: bool, overrides: dict[str, Any]
    ) -> Generator[StreamEvent, None, None]:
        try:
            yield from self._loop(state, stream, overrides)
        except BaseException as error:
            _attach_partial(error, _own_partial(error, state))
            raise

    def _loop(
        self, state: _Run, stream: bool, overrides: dict[str, Any]
    ) -> Generator[StreamEvent, None, None]:
        if self._memory is not None:
            state.recalled, augmented, state.memory_usage = recall(self._memory, state.memory_query)
            if state.recalled:
                augmented = state.input + augmented[len(state.memory_query) :]
            state.run_messages[1] = Message(role="user", content=augmented)
        tools = state.effective_tools
        while True:
            self._preflight_context(state)
            messages = self._with_history(state.run_messages, state.history)
            snapshot = [message.model_copy(deep=True) for message in messages]
            if stream:
                response: LLMResponse | None = None
                with closing(
                    self._llm._stream(
                        self._llm._stream_request(snapshot, tools or None, overrides),
                        len(snapshot),
                    )
                ) as events:
                    for event in events:
                        if event.type == "completed":
                            response = event.response
                        else:
                            yield event
                assert response is not None
            else:
                response = self._llm.complete(snapshot, tools=tools or None, **overrides)
            step = state.record(response, snapshot)
            if response.finish_reason == "stop" and not response.tool_calls:
                result = self._final_result(state, response)
                state.final = result
                if self._memory is not None and self._memory.auto_update:
                    result.memory_update = update_memory(
                        result, state.input, state.conversation, self._memory, self._role, self._llm
                    )
                    result.memory_embedding_usage = state.memory_usage.plus(
                        result.memory_update.embedding_usage
                    )
                self._log_finish(state, result)
                yield StreamEvent("completed", response=response, result=result)
                return
            self._check_response(state, response)
            prepared = self._preflight(response, tools)
            state.run_messages.append(self._assistant_message(response))
            state.pending = None
            for call, selected, arguments, problem in prepared:
                yield StreamEvent("tool_call", tool_call=call)
                started = time.monotonic()
                failed = problem is not None
                if problem is not None:
                    output = problem
                elif self._delegation and call.name == "delegate":
                    self._check_worker_budget(state)
                    try:
                        worker_result = self._worker(arguments).run(arguments["instruction"])
                    except Exception as error:
                        raise self._delegation_failed(state, call, arguments, started) from error
                    output = self._delegation_done(state, call, arguments, started, worker_result)
                else:
                    assert selected is not None
                    try:
                        output = _serialize(selected(**arguments))
                    except Exception as error:
                        if self._tool_errors == "raise":
                            raise ToolExecutionError(call.id, response=response) from error
                        output, failed = _error_output(error), True
                execution = self._tool_done(state, step, call, output, started, failed)
                yield StreamEvent("tool_result", tool_call=call, tool_execution=execution)

    def run(
        self,
        input: str,
        *,
        conversation: Conversation | None = None,
        max_iterations: int | None = None,
        max_tool_calls: int | None = None,
        memory_query: str | None = None,
    ) -> AgentResult:
        state = self._prepare(
            input, conversation, False, max_iterations, max_tool_calls, memory_query
        )
        with closing(self._events(state, False, {})) as events:
            for _ in events:
                pass
        assert state.final is not None
        return state.final

    def stream(
        self,
        input: str,
        *,
        conversation: Conversation | None = None,
        max_iterations: int | None = None,
        max_tool_calls: int | None = None,
        memory_query: str | None = None,
        **llm_overrides: Any,
    ) -> AgentStream:
        """Run the agent and yield text deltas and tool events as they happen."""
        state = self._prepare(
            input, conversation, False, max_iterations, max_tool_calls, memory_query
        )
        # Validate request options now so configuration errors surface at call time.
        self._llm._stream_request(state.run_messages, state.effective_tools or None, llm_overrides)
        return AgentStream(self._events(state, True, llm_overrides), state)

    # -- asynchronous run loop ------------------------------------------------------------

    async def _aevents(
        self, state: _Run, stream: bool, overrides: dict[str, Any]
    ) -> AsyncGenerator[StreamEvent, None]:
        try:
            async with aclosing(self._aloop(state, stream, overrides)) as events:
                async for event in events:
                    yield event
        except BaseException as error:
            _attach_partial(error, _own_partial(error, state))
            raise

    async def _aloop(
        self, state: _Run, stream: bool, overrides: dict[str, Any]
    ) -> AsyncGenerator[StreamEvent, None]:
        if self._memory is not None:
            state.recalled, augmented, state.memory_usage = await arecall(
                self._memory, state.memory_query
            )
            if state.recalled:
                augmented = state.input + augmented[len(state.memory_query) :]
            state.run_messages[1] = Message(role="user", content=augmented)
        tools = state.effective_tools
        while True:
            await self._apreflight_context(state)
            messages = self._with_history(state.run_messages, state.history)
            snapshot = [message.model_copy(deep=True) for message in messages]
            if stream:
                response: LLMResponse | None = None
                async with aclosing(
                    self._llm._astream(
                        self._llm._stream_request(snapshot, tools or None, overrides),
                        len(snapshot),
                    )
                ) as events:
                    async for event in events:
                        if event.type == "completed":
                            response = event.response
                        else:
                            yield event
                assert response is not None
            else:
                response = await self._llm.acomplete(snapshot, tools=tools or None, **overrides)
            step = state.record(response, snapshot)
            if response.finish_reason == "stop" and not response.tool_calls:
                result = self._final_result(state, response)
                state.final = result
                if self._memory is not None and self._memory.auto_update:
                    result.memory_update = await aupdate_memory(
                        result, state.input, state.conversation, self._memory, self._role, self._llm
                    )
                    result.memory_embedding_usage = state.memory_usage.plus(
                        result.memory_update.embedding_usage
                    )
                self._log_finish(state, result)
                yield StreamEvent("completed", response=response, result=result)
                return
            self._check_response(state, response)
            prepared = self._preflight(response, tools)
            state.run_messages.append(self._assistant_message(response))
            state.pending = None
            for call, selected, arguments, problem in prepared:
                yield StreamEvent("tool_call", tool_call=call)
                started = time.monotonic()
                failed = problem is not None
                if problem is not None:
                    output = problem
                elif self._delegation and call.name == "delegate":
                    self._check_worker_budget(state)
                    try:
                        worker_result = await self._worker(arguments).arun(arguments["instruction"])
                    except Exception as error:
                        raise self._delegation_failed(state, call, arguments, started) from error
                    output = self._delegation_done(state, call, arguments, started, worker_result)
                else:
                    assert selected is not None
                    try:
                        output = _serialize(await selected(**arguments))
                    except Exception as error:
                        if self._tool_errors == "raise":
                            raise ToolExecutionError(call.id, response=response) from error
                        output, failed = _error_output(error), True
                execution = self._tool_done(state, step, call, output, started, failed)
                yield StreamEvent("tool_result", tool_call=call, tool_execution=execution)

    async def arun(
        self,
        input: str,
        *,
        conversation: Conversation | None = None,
        max_iterations: int | None = None,
        max_tool_calls: int | None = None,
        memory_query: str | None = None,
    ) -> AgentResult:
        state = self._prepare(
            input, conversation, True, max_iterations, max_tool_calls, memory_query
        )
        async with aclosing(self._aevents(state, False, {})) as events:
            async for _ in events:
                pass
        assert state.final is not None
        return state.final

    def astream(
        self,
        input: str,
        *,
        conversation: Conversation | None = None,
        max_iterations: int | None = None,
        max_tool_calls: int | None = None,
        memory_query: str | None = None,
        **llm_overrides: Any,
    ) -> AsyncAgentStream:
        state = self._prepare(
            input, conversation, True, max_iterations, max_tool_calls, memory_query
        )
        self._llm._stream_request(state.run_messages, state.effective_tools or None, llm_overrides)
        return AsyncAgentStream(self._aevents(state, True, llm_overrides), state)
