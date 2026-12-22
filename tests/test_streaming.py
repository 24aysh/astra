from __future__ import annotations

import asyncio
from collections.abc import Iterator
from types import SimpleNamespace
from typing import Any

import httpx
import openai
import pytest

from astra import (
    LLM,
    Agent,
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


def tool_call_response() -> SimpleNamespace:
    return SimpleNamespace(
        id="stream-0",
        model="reported-model",
        status="completed",
        output=[
            SimpleNamespace(
                type="function_call", call_id="c1", name="add", arguments='{"a":2,"b":3}'
            )
        ],
        usage=SimpleNamespace(input_tokens=4, output_tokens=2, total_tokens=6),
    )


def test_agent_stream_runs_tools_and_reports_progress() -> None:
    @tool
    def add(a: int, b: int) -> int:
        """Add values."""
        return a + b

    streams = [
        SyncStream([SimpleNamespace(type="response.completed", response=tool_call_response())]),
        SyncStream(
            [
                SimpleNamespace(type="response.output_text.delta", delta="hel"),
                SimpleNamespace(type="response.output_text.delta", delta="lo"),
                SimpleNamespace(type="response.completed", response=completed_response()),
            ]
        ),
    ]
    requests: list[dict[str, Any]] = []

    def create(**kwargs: Any) -> Any:
        requests.append(kwargs)
        return streams.pop(0)

    client = SimpleNamespace(responses=SimpleNamespace(create=create))
    agent = Agent(llm=LLM("m", client=client), role="Calc", goal="Add", tools=[add])
    run = agent.stream("add")
    events = list(run)
    assert [event.type for event in events] == [
        "tool_call",
        "tool_result",
        "text_delta",
        "text_delta",
        "completed",
    ]
    assert events[0].tool_call is not None and events[0].tool_call.name == "add"
    assert events[1].tool_execution is not None and events[1].tool_execution.output == "5"
    final = events[-1].result
    assert final is not None and final.output == "hello" and run.result is final
    assert final.steps[0].tool_executions[0].output == "5"
    assert requests[1]["input"][-1] == {
        "type": "function_call_output",
        "call_id": "c1",
        "output": "5",
    }
    assert all(request["stream"] is True for request in requests)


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
def test_failed_stream_events_map_to_astra_errors(event: Any, error: type[Exception]) -> None:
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
