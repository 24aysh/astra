from __future__ import annotations

import asyncio
from collections.abc import Iterator
from types import SimpleNamespace
from typing import Any

import httpx
import openai
import pytest

from legion import (
    LLM,
    Agent,
    AgentConfigurationError,
    ContextLengthExceededError,
    InvalidMessageError,
    LLMTimeoutError,
    Message,
    RateLimitError,
    RetryPolicy,
    StreamInterruptedError,
    tool,
)


def completed_response() -> SimpleNamespace:
    return SimpleNamespace(
        id="stream-1",
        model="reported-model",
        status="completed",
        output=[
            SimpleNamespace(
                type="message",
                content=[SimpleNamespace(type="output_text", text="hello")],
            )
        ],
        usage=SimpleNamespace(input_tokens=2, output_tokens=1, total_tokens=3),
    )


class SyncStream:
    def __init__(self, events: list[Any]) -> None:
        self.events = events
        self.closed = False

    def __iter__(self) -> Iterator[Any]:
        return iter(self.events)

    def close(self) -> None:
        self.closed = True


class AsyncStream:
    def __init__(self, events: list[Any]) -> None:
        self.events = events
        self.closed = False

    def __aiter__(self) -> AsyncStream:
        self.iterator = iter(self.events)
        return self

    async def __anext__(self) -> Any:
        if event := next(self.iterator, None):
            return event
        raise StopAsyncIteration

    async def aclose(self) -> None:
        self.closed = True


def stream_client(stream: Any) -> SimpleNamespace:
    def create(**kwargs: Any) -> Any:
        assert kwargs["stream"] is True
        return stream

    return SimpleNamespace(responses=SimpleNamespace(create=create))


def async_stream_client(stream: Any) -> SimpleNamespace:
    async def create(**kwargs: Any) -> Any:
        assert kwargs["stream"] is True
        return stream

    return SimpleNamespace(responses=SimpleNamespace(create=create))


def test_stream_deltas_and_terminal_response() -> None:
    stream = SyncStream(
        [
            SimpleNamespace(type="response.output_text.delta", delta="hel"),
            SimpleNamespace(type="response.output_text.delta", delta="lo"),
            SimpleNamespace(type="response.completed", response=completed_response()),
        ]
    )
    events = list(
        LLM("m", client=stream_client(stream)).stream([Message(role="user", content="hi")])
    )
    assert [event.type for event in events] == ["text_delta", "text_delta", "completed"]
    assert [event.delta for event in events[:2]] == ["hel", "lo"]
    assert events[-1].response is not None
    assert events[-1].response.content == "hello"
    assert events[-1].response.usage.total_tokens == 3
    assert stream.closed
    assert repr(events[0]) == "StreamEvent(type='text_delta')"

    agent_stream = SyncStream(
        [
            SimpleNamespace(type="response.output_text.delta", delta="answer"),
            SimpleNamespace(type="response.completed", response=completed_response()),
        ]
    )
    agent = Agent(llm=LLM("m", client=stream_client(agent_stream)), role="Helper", goal="Answer")
    agent_events = list(agent.stream("question"))
    assert agent_events[0].delta == "answer"
    assert agent_events[-1].type == "completed"


def test_stream_incomplete_raises_and_closes() -> None:
    stream = SyncStream([SimpleNamespace(type="response.output_text.delta", delta="partial")])
    iterator = LLM("m", client=stream_client(stream)).stream([Message(role="user", content="hi")])
    assert next(iterator).delta == "partial"
    with pytest.raises(StreamInterruptedError):
        next(iterator)
    assert stream.closed


def test_closing_stream_closes_provider_stream() -> None:
    stream = SyncStream([SimpleNamespace(type="response.output_text.delta", delta="partial")])
    iterator = LLM("m", client=stream_client(stream)).stream([Message(role="user", content="hi")])
    next(iterator)
    iterator.close()
    assert stream.closed


def test_stream_retries_provider_failure_before_first_event() -> None:
    timeout = openai.APITimeoutError(request=httpx.Request("POST", "https://example.test"))
    attempts = 0

    def create(**kwargs: Any) -> Any:
        nonlocal attempts
        attempts += 1
        if attempts == 1:

            class FailingStream:
                def __iter__(self) -> Iterator[Any]:
                    raise timeout
                    yield None

                def close(self) -> None:
                    pass

            return FailingStream()
        return SyncStream(
            [SimpleNamespace(type="response.completed", response=completed_response())]
        )

    llm = LLM(
        "m",
        client=SimpleNamespace(responses=SimpleNamespace(create=create)),
        retry=RetryPolicy(max_attempts=2, base_delay=0.001, max_delay=0.001, jitter=0),
    )
    events = list(llm.stream([Message(role="user", content="hi")]))
    assert attempts == 2
    assert events[-1].type == "completed"


def test_stream_does_not_retry_after_text_was_yielded() -> None:
    timeout = openai.APITimeoutError(request=httpx.Request("POST", "https://example.test"))
    attempts = 0

    class FailingStream:
        def __iter__(self) -> Iterator[Any]:
            yield SimpleNamespace(type="response.output_text.delta", delta="partial")
            raise timeout

        def close(self) -> None:
            pass

    def create(**kwargs: Any) -> Any:
        nonlocal attempts
        attempts += 1
        return FailingStream()

    llm = LLM(
        "m",
        client=SimpleNamespace(responses=SimpleNamespace(create=create)),
        retry=RetryPolicy(max_attempts=3, base_delay=0.001, max_delay=0.001, jitter=0),
    )
    events = llm.stream([Message(role="user", content="hi")])
    assert next(events).delta == "partial"
    with pytest.raises(LLMTimeoutError):
        next(events)
    assert attempts == 1


async def test_async_stream_and_agent_stream() -> None:
    stream = AsyncStream(
        [
            SimpleNamespace(type="response.output_text.delta", delta="hello"),
            SimpleNamespace(type="response.completed", response=completed_response()),
        ]
    )
    llm = LLM("m", async_client=async_stream_client(stream))
    events = [event async for event in llm.astream([Message(role="user", content="hi")])]
    assert [event.type for event in events] == ["text_delta", "completed"]
    assert events[-1].response is not None and events[-1].response.content == "hello"
    assert stream.closed

    agent_stream = AsyncStream(
        [
            SimpleNamespace(type="response.output_text.delta", delta="answer"),
            SimpleNamespace(type="response.completed", response=completed_response()),
        ]
    )
    agent = Agent(
        llm=LLM("m", async_client=async_stream_client(agent_stream)),
        role="Helper",
        goal="Answer",
    )
    got = [event async for event in agent.astream("question")]
    assert got[0].delta == "answer"
    assert got[-1].type == "completed"


async def test_async_stream_retries_only_before_first_event() -> None:
    timeout = openai.APITimeoutError(request=httpx.Request("POST", "https://example.test"))
    attempts = 0

    class FailingAsyncStream:
        def __aiter__(self) -> FailingAsyncStream:
            return self

        async def __anext__(self) -> Any:
            raise timeout

        async def aclose(self) -> None:
            pass

    async def create(**kwargs: Any) -> Any:
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            return FailingAsyncStream()
        return AsyncStream(
            [SimpleNamespace(type="response.completed", response=completed_response())]
        )

    llm = LLM(
        "m",
        async_client=SimpleNamespace(responses=SimpleNamespace(create=create)),
        retry=RetryPolicy(max_attempts=2, base_delay=0.001, max_delay=0.001, jitter=0),
    )
    events = [event async for event in llm.astream([Message(role="user", content="hi")])]
    assert attempts == 2
    assert events[-1].type == "completed"


async def test_async_cancellation_closes_stream() -> None:
    entered = asyncio.Event()

    class Blocked(AsyncStream):
        async def __anext__(self):
            entered.set()
            await asyncio.Future()

    stream = Blocked([])
    iterator = LLM("m", async_client=async_stream_client(stream)).astream(
        [Message(role="user", content="hi")]
    )
    task = asyncio.create_task(anext(iterator))
    await entered.wait()
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    await iterator.aclose()
    assert stream.closed


def test_agent_stream_rejects_unsupported_configuration_before_call() -> None:
    @tool
    def add(a: int, b: int) -> int:
        """Add values."""
        return a + b

    client = stream_client(SyncStream([]))
    agent = Agent(llm=LLM("m", client=client), role="Calc", goal="Add", tools=[add])
    with pytest.raises(AgentConfigurationError):
        next(agent.stream("add"))


def test_incomplete_event_reports_reason() -> None:
    incomplete = SimpleNamespace(
        type="response.incomplete",
        response=SimpleNamespace(incomplete_details=SimpleNamespace(reason="max_output_tokens")),
    )
    stream = SyncStream([incomplete])
    with pytest.raises(StreamInterruptedError, match="max_output_tokens") as caught:
        list(LLM("m", client=stream_client(stream)).stream([Message(role="user", content="hi")]))
    assert caught.value.reason == "max_output_tokens"
    assert stream.closed


@pytest.mark.parametrize(
    ("event", "error"),
    [
        (
            SimpleNamespace(
                type="response.failed",
                response=SimpleNamespace(error=SimpleNamespace(code="rate_limit_exceeded")),
            ),
            RateLimitError,
        ),
        (SimpleNamespace(type="error", code="context_length_exceeded"), ContextLengthExceededError),
        (SimpleNamespace(type="error", code="server_error"), StreamInterruptedError),
    ],
)
def test_failed_stream_events_map_to_legion_errors(event: Any, error: type[Exception]) -> None:
    stream = SyncStream([event])
    with pytest.raises(error):
        list(LLM("m", client=stream_client(stream)).stream([Message(role="user", content="hi")]))


async def test_streams_validate_at_call_time() -> None:
    llm = LLM("m", client=stream_client(SyncStream([])))
    with pytest.raises(InvalidMessageError):
        llm.stream([])
    with pytest.raises(InvalidMessageError):
        llm.astream([])
    agent = Agent(llm=llm, role="Helper", goal="Answer")
    with pytest.raises(InvalidMessageError):
        agent.stream(" ")
    with pytest.raises(InvalidMessageError):
        agent.astream(" ")


async def test_closing_agent_async_stream_closes_provider_stream() -> None:
    stream = AsyncStream([SimpleNamespace(type="response.output_text.delta", delta="partial")])
    agent = Agent(
        llm=LLM("m", async_client=async_stream_client(stream)), role="Helper", goal="Answer"
    )
    iterator = agent.astream("question")
    assert (await anext(iterator)).delta == "partial"
    await iterator.aclose()
    assert stream.closed
