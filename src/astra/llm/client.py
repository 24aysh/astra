"""Text completion facade with explicit per-call client ownership."""

import asyncio
import logging
import os
import time
from collections.abc import AsyncGenerator, AsyncIterator, Iterator, Sequence
from contextlib import aclosing
from copy import deepcopy
from typing import Any, cast

import openai

from astra.exceptions import (
    AstraError,
    ConfigurationError,
    ContextLengthExceededError,
    LLMError,
    LLMTimeoutError,
    RateLimitError,
    StreamInterruptedError,
)
from astra.reliability import (
    RetryPolicy,
    _client_failure,
    _delay,
    _eligible,
    request_async,
    request_sync,
)
from astra.tools import Tool

from ..streaming import StreamEvent
from ._openai import (
    RESERVED,
    check_keywords,
    encode_messages,
    normalize,
    translate_error,
    validate_options,
)
from .models import LLMResponse, Message

logger = logging.getLogger("astra")


def _endpoint(client: Any, *path: str) -> Any:
    """Look up ``client.responses.<path>``; a missing endpoint is a configuration error."""
    target = getattr(client, "responses", None)
    for name in path:
        target = getattr(target, name, None)
    if not callable(target):
        raise ConfigurationError(
            f"The client does not provide responses.{'.'.join(path)}; "
            "Astra needs an OpenAI Responses-compatible client."
        )
    return target


class LLM:
    def __init__(
        self,
        model: str,
        *,
        api_key: str | None = None,
        base_url: str | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
        top_p: float | None = None,
        stop: str | list[str] | None = None,
        seed: int | None = None,
        timeout: float | None = None,
        client: Any | None = None,
        async_client: Any | None = None,
        retry: RetryPolicy | None = None,
        **extra_params: Any,
    ) -> None:
        if retry is not None and not isinstance(retry, RetryPolicy):
            from astra.exceptions import RetryConfigurationError

            raise RetryConfigurationError("Invalid retry policy.")
        options = dict(
            model=model,
            temperature=temperature,
            max_tokens=max_tokens,
            top_p=top_p,
            stop=stop,
            seed=seed,
            timeout=timeout,
            **extra_params,
        )
        validate_options(options)
        self._options = deepcopy(options)
        self._api_key = api_key if api_key is not None else os.getenv("OPENAI_API_KEY")
        if self._api_key is not None and not self._api_key.strip():
            raise ConfigurationError("API key must be nonblank.")
        if not self._api_key and client is None and async_client is None:
            raise ConfigurationError("An API key or injected client is required.")
        self._base_url = base_url
        self._client = client
        self._async_client = async_client
        self._retry = retry

    def __repr__(self) -> str:
        return "LLM()"

    @property
    def model(self) -> str:
        return str(self._options["model"])

    @property
    def retry(self) -> RetryPolicy | None:
        return self._retry

    def _safe_model(self) -> str:
        return self.model.replace(self._api_key, "[REDACTED]") if self._api_key else self.model

    def _request(
        self, messages: Sequence[Message | dict[str, Any]], overrides: dict[str, Any]
    ) -> dict[str, Any]:
        payload = encode_messages(messages)
        if RESERVED.intersection(overrides):
            raise ConfigurationError("Transport options cannot be overridden per call.")
        options = validate_options({**deepcopy(self._options), **deepcopy(overrides)})
        return {**options, "input": payload, "store": False}

    def _client_options(self) -> dict[str, Any]:
        if not self._api_key:
            raise ConfigurationError("An API key is required for this completion path.")
        options: dict[str, Any] = {"api_key": self._api_key, "max_retries": 0}
        if self._base_url is not None:
            options["base_url"] = self._base_url
        return options

    def complete(
        self,
        messages: Sequence[Message | dict[str, Any]],
        *,
        tools: Sequence[Tool] | None = None,
        **overrides: Any,
    ) -> LLMResponse:
        request = self._request(messages, overrides)
        request.update(self._tool_request(tools))
        started = time.monotonic()
        if self._client is not None:
            create = _endpoint(self._client, "create")
            check_keywords(create, request)
            result = request_sync(
                lambda payload: normalize(create(**payload)), request, self._retry, owned=False
            )
        else:
            with openai.OpenAI(**self._client_options()) as client:
                create = client.responses.create
                check_keywords(create, request)
                result = request_sync(
                    lambda payload: normalize(create(**payload)), request, self._retry, owned=True
                )
        self._log(result, len(messages), started)
        return result

    async def acomplete(
        self,
        messages: Sequence[Message | dict[str, Any]],
        *,
        tools: Sequence[Tool] | None = None,
        **overrides: Any,
    ) -> LLMResponse:
        request = self._request(messages, overrides)
        request.update(self._tool_request(tools))
        started = time.monotonic()
        if self._async_client is not None:
            create = _endpoint(self._async_client, "create")
            check_keywords(create, request)
            result = await request_async(
                lambda payload: self._anormalize(create, payload),
                request,
                self._retry,
                owned=False,
            )
        else:
            async with openai.AsyncOpenAI(**self._client_options()) as client:
                create = client.responses.create
                check_keywords(create, request)
                result = await request_async(
                    lambda payload: self._anormalize(create, payload),
                    request,
                    self._retry,
                    owned=True,
                )
        self._log(result, len(messages), started)
        return result

    def stream(
        self,
        messages: Sequence[Message | dict[str, Any]],
        *,
        tools: Sequence[Tool] | None = None,
        **overrides: Any,
    ) -> Iterator[StreamEvent]:
        # Validate eagerly so configuration errors surface at call time, not first iteration.
        request = self._stream_request(messages, tools, overrides)
        return self._stream(request, len(messages))

    def astream(
        self,
        messages: Sequence[Message | dict[str, Any]],
        *,
        tools: Sequence[Tool] | None = None,
        **overrides: Any,
    ) -> AsyncIterator[StreamEvent]:
        request = self._stream_request(messages, tools, overrides)
        return self._astream(request, len(messages))

    def _stream_request(
        self,
        messages: Sequence[Message | dict[str, Any]],
        tools: Sequence[Tool] | None,
        overrides: dict[str, Any],
    ) -> dict[str, Any]:
        request = self._request(messages, overrides)
        request.update(self._tool_request(tools))
        request["stream"] = True
        return request

    def _stream(self, request: dict[str, Any], message_count: int) -> Iterator[StreamEvent]:
        started = time.monotonic()
        if self._client is not None:
            yield from self._stream_with_retries(
                self._client, request, message_count, started, owned=False
            )
            return
        with openai.OpenAI(**self._client_options()) as client:
            yield from self._stream_with_retries(
                client, request, message_count, started, owned=True
            )

    async def _astream(
        self, request: dict[str, Any], message_count: int
    ) -> AsyncGenerator[StreamEvent, None]:
        started = time.monotonic()
        if self._async_client is not None:
            async with aclosing(
                self._astream_with_retries(
                    self._async_client, request, message_count, started, owned=False
                )
            ) as events:
                async for event in events:
                    yield event
            return
        async with openai.AsyncOpenAI(**self._client_options()) as client:
            async with aclosing(
                self._astream_with_retries(client, request, message_count, started, owned=True)
            ) as events:
                async for event in events:
                    yield event

    def _stream_with_retries(
        self,
        client: Any,
        request: dict[str, Any],
        message_count: int,
        started: float,
        *,
        owned: bool,
    ) -> Iterator[StreamEvent]:
        retry_started = time.monotonic()
        attempts = self._retry.max_attempts if self._retry is not None else 1
        for attempt in range(1, attempts + 1):
            emitted = False
            try:
                stream = self._open_stream(
                    client, self._stream_payload(request, retry_started, owned)
                )
                for event in self._consume_stream(stream, message_count, started):
                    emitted = True
                    yield event
                return
            except AstraError:
                raise
            except openai.APIError as error:
                if emitted or not self._prepare_stream_retry(error, attempt, retry_started):
                    raise translate_error(error) from error
            except Exception as error:
                raise _client_failure(error) from error

    async def _astream_with_retries(
        self,
        client: Any,
        request: dict[str, Any],
        message_count: int,
        started: float,
        *,
        owned: bool,
    ) -> AsyncGenerator[StreamEvent, None]:
        retry_started = time.monotonic()
        attempts = self._retry.max_attempts if self._retry is not None else 1
        for attempt in range(1, attempts + 1):
            emitted = False
            try:
                stream = await self._aopen_stream(
                    client, self._stream_payload(request, retry_started, owned)
                )
                async with aclosing(
                    self._aconsume_stream(stream, message_count, started)
                ) as events:
                    async for event in events:
                        emitted = True
                        yield event
                return
            except AstraError:
                raise
            except openai.APIError as error:
                if emitted or not await self._aprepare_stream_retry(error, attempt, retry_started):
                    raise translate_error(error) from error
            except Exception as error:
                raise _client_failure(error) from error

    def _stream_payload(
        self, request: dict[str, Any], started: float, owned: bool
    ) -> dict[str, Any]:
        payload = deepcopy(request)
        policy = self._retry
        if policy is not None and owned:
            remaining = policy.max_elapsed - (time.monotonic() - started)
            if remaining <= 0:
                raise LLMTimeoutError("Provider request timed out.")
            payload["timeout"] = min(float(payload.get("timeout") or remaining), remaining)
        return payload

    def _prepare_stream_retry(self, error: openai.APIError, attempt: int, started: float) -> bool:
        policy = self._retry
        if policy is None or attempt >= policy.max_attempts or not _eligible(error):
            return False
        delay = _delay(policy, attempt, error)
        if time.monotonic() - started + delay >= policy.max_elapsed:
            return False
        time.sleep(delay)
        return True

    async def _aprepare_stream_retry(
        self, error: openai.APIError, attempt: int, started: float
    ) -> bool:
        policy = self._retry
        if policy is None or attempt >= policy.max_attempts or not _eligible(error):
            return False
        delay = _delay(policy, attempt, error)
        if time.monotonic() - started + delay >= policy.max_elapsed:
            return False
        await asyncio.sleep(delay)
        return True

    @staticmethod
    def _open_stream(client: Any, request: dict[str, Any]) -> Any:
        create = _endpoint(client, "create")
        check_keywords(create, request)
        return create(**request)

    @staticmethod
    async def _aopen_stream(client: Any, request: dict[str, Any]) -> Any:
        create = _endpoint(client, "create")
        check_keywords(create, request)
        return await create(**request)

    @staticmethod
    def _stream_event(event: Any) -> StreamEvent | LLMResponse | None:
        """Translate one provider event: a delta, the final response, or nothing."""
        event_type = getattr(event, "type", None)
        if event_type == "response.output_text.delta":
            delta = getattr(event, "delta", None)
            return (
                StreamEvent("text_delta", delta=delta) if isinstance(delta, str) and delta else None
            )
        if event_type == "response.completed":
            completed = normalize(event.response)
            if completed.tool_calls:
                raise LLMError("Streaming tool calls are unsupported.")
            return completed
        if event_type == "response.incomplete":
            details = getattr(getattr(event, "response", None), "incomplete_details", None)
            reason = getattr(details, "reason", None)
            reason = reason if isinstance(reason, str) else None
            hint = " Increase max_tokens." if reason == "max_output_tokens" else ""
            raise StreamInterruptedError(
                f"Provider stream is incomplete ({reason or 'unknown reason'}).{hint}", reason
            )
        if event_type in ("response.failed", "error"):
            source = event if event_type == "error" else getattr(event, "response", None)
            if event_type == "response.failed":
                source = getattr(source, "error", None)
            code = getattr(source, "code", None)
            code = code if isinstance(code, str) else None
            if code == "rate_limit_exceeded":
                raise RateLimitError("Provider rate limit reached.")
            if code == "context_length_exceeded":
                raise ContextLengthExceededError("Provider context length exceeded.")
            raise StreamInterruptedError(
                f"Provider stream failed ({code or 'unknown error'}).", code
            )
        return None

    def _finish_stream(
        self, completed: LLMResponse | None, message_count: int, started: float
    ) -> StreamEvent:
        if completed is None:
            raise StreamInterruptedError("Provider stream ended before completion.")
        self._log(completed, message_count, started)
        return StreamEvent("completed", response=completed)

    def _consume_stream(
        self, stream: Any, message_count: int, started: float
    ) -> Iterator[StreamEvent]:
        completed: LLMResponse | None = None
        try:
            for event in stream:
                item = self._stream_event(event)
                if isinstance(item, StreamEvent):
                    yield item
                elif item is not None:
                    completed = item
            yield self._finish_stream(completed, message_count, started)
        finally:
            close = getattr(stream, "close", None)
            if callable(close):
                close()

    async def _aconsume_stream(
        self, stream: Any, message_count: int, started: float
    ) -> AsyncGenerator[StreamEvent, None]:
        completed: LLMResponse | None = None
        try:
            async for event in stream:
                item = self._stream_event(event)
                if isinstance(item, StreamEvent):
                    yield item
                elif item is not None:
                    completed = item
            yield self._finish_stream(completed, message_count, started)
        finally:
            close = getattr(stream, "close", None)
            if not callable(close):
                close = getattr(stream, "aclose", None)
            if callable(close):
                result = close()
                if hasattr(result, "__await__"):
                    await result

    @staticmethod
    async def _anormalize(create: Any, payload: dict[str, Any]) -> LLMResponse:
        return normalize(await create(**payload))

    def _tool_request(self, tools: Sequence[Tool] | None) -> dict[str, Any]:
        if tools is None:
            return {}
        if isinstance(tools, (str, bytes)) or not isinstance(tools, Sequence):
            raise ConfigurationError("Tools must be a sequence of Tool objects.")
        if not tools:
            return {}
        if any(not isinstance(item, Tool) for item in tools):
            raise ConfigurationError("Tools must be Tool objects.")
        names = [item.name for item in tools]
        if len(names) != len(set(names)):
            raise ConfigurationError("Tool names must be unique.")
        return {
            "tools": [
                {
                    "type": "function",
                    "name": item.name,
                    "description": item.description,
                    "parameters": item.parameters,
                    "strict": False,
                }
                for item in tools
            ]
        }

    def _log(self, result: LLMResponse, count: int, started: float) -> None:
        model = result.model
        if self._api_key:
            model = model.replace(self._api_key, "[REDACTED]")
        logger.debug(
            "Completion finished",
            extra={
                "model": model,
                "message_count": count,
                "latency": time.monotonic() - started,
                "usage": result.usage.model_dump(),
            },
        )

    def _count_request(
        self, messages: Sequence[Message | dict[str, Any]], tools: Sequence[Tool] | None
    ) -> dict[str, Any]:
        request = {"model": self.model, "input": encode_messages(messages)}
        request.update(self._tool_request(tools))
        return request

    @staticmethod
    def _checked_count(response: Any) -> int:
        count = getattr(response, "input_tokens", None)
        if type(count) is not int or count < 0:
            raise LLMError("Invalid provider token count.")
        return count

    @staticmethod
    def _checked_compaction(response: Any) -> list[dict[str, Any]]:
        output = getattr(response, "output", None)
        if not isinstance(output, list) or not output:
            raise LLMError("Invalid provider compaction response.")
        items: list[dict[str, Any]] = []
        for item in output:
            if isinstance(item, dict):
                data = deepcopy(item)
            elif hasattr(item, "model_dump"):
                data = item.model_dump(exclude_none=True)
            else:
                raise LLMError("Invalid provider compaction response.")
            if not isinstance(data, dict) or data.get("role") in ("system", "developer"):
                raise LLMError("Invalid provider compaction response.")
            items.append(data)
        return items

    def count_input_tokens(
        self,
        messages: Sequence[Message | dict[str, Any]],
        *,
        tools: Sequence[Tool] | None = None,
    ) -> int:
        request = self._count_request(messages, tools)
        started = time.monotonic()
        if self._client is not None:
            count = _endpoint(self._client, "input_tokens", "count")
            check_keywords(count, request)
            response = request_sync(
                lambda payload: count(**payload), request, self._retry, owned=False
            )
        else:
            with openai.OpenAI(**self._client_options()) as client:
                count = client.responses.input_tokens.count
                check_keywords(count, request)
                response = request_sync(
                    lambda payload: count(**payload), request, self._retry, owned=True
                )
        result = self._checked_count(response)
        logger.debug(
            "Input tokens counted",
            extra={
                "model": self._safe_model(),
                "input_tokens": result,
                "latency": time.monotonic() - started,
            },
        )
        return result

    async def acount_input_tokens(
        self,
        messages: Sequence[Message | dict[str, Any]],
        *,
        tools: Sequence[Tool] | None = None,
    ) -> int:
        request = self._count_request(messages, tools)
        started = time.monotonic()
        if self._async_client is not None:
            count = _endpoint(self._async_client, "input_tokens", "count")
            check_keywords(count, request)
            response = await request_async(
                lambda payload: count(**payload), request, self._retry, owned=False
            )
        else:
            async with openai.AsyncOpenAI(**self._client_options()) as client:
                count = client.responses.input_tokens.count
                check_keywords(count, request)
                response = await request_async(
                    lambda payload: count(**payload), request, self._retry, owned=True
                )
        result = self._checked_count(response)
        logger.debug(
            "Input tokens counted",
            extra={
                "model": self._safe_model(),
                "input_tokens": result,
                "latency": time.monotonic() - started,
            },
        )
        return result

    def _compact_items(self, items: list[dict[str, Any]]) -> list[dict[str, Any]]:
        request = {"model": self.model, "input": deepcopy(items)}
        if self._client is not None:
            compact = _endpoint(self._client, "compact")
            check_keywords(compact, request)
            response = request_sync(
                lambda payload: compact(**payload), request, self._retry, owned=False
            )
        else:
            with openai.OpenAI(**self._client_options()) as client:
                compact = cast(Any, client.responses.compact)
                check_keywords(compact, request)
                response = request_sync(
                    lambda payload: compact(**payload), request, self._retry, owned=True
                )
        return self._checked_compaction(response)

    async def _acompact_items(self, items: list[dict[str, Any]]) -> list[dict[str, Any]]:
        request = {"model": self.model, "input": deepcopy(items)}
        if self._async_client is not None:
            compact = _endpoint(self._async_client, "compact")
            check_keywords(compact, request)
            response = await request_async(
                lambda payload: compact(**payload), request, self._retry, owned=False
            )
        else:
            async with openai.AsyncOpenAI(**self._client_options()) as client:
                compact = cast(Any, client.responses.compact)
                check_keywords(compact, request)
                response = await request_async(
                    lambda payload: compact(**payload), request, self._retry, owned=True
                )
        return self._checked_compaction(response)
