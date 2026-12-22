"""Live sync and async Responses streaming, including an agent that calls tools.

Run with: uv run --env-file .env python examples/streaming_live.py
"""

import asyncio
import os
from collections.abc import AsyncIterator, Iterable

from astra import LLM, Agent, Message, StreamEvent, tool


@tool
def word_count(text: str) -> int:
    """Count the words in a text."""
    return len(text.split())


def show(events: Iterable[StreamEvent]) -> None:
    final = None
    for event in events:
        if event.type == "text_delta":
            print(event.delta, end="", flush=True)
        elif event.type == "tool_call" and event.tool_call is not None:
            print(f"[running {event.tool_call.name}]", flush=True)
        elif event.type == "tool_result" and event.tool_execution is not None:
            status = "failed" if event.tool_execution.error else "done"
            print(f"[{event.tool_execution.name} {status}: {event.tool_execution.output}]")
        elif event.type == "completed":
            final = event.response
    print()
    if final is not None:
        print("Usage:", final.usage.total_tokens)


async def show_async(events: AsyncIterator[StreamEvent]) -> None:
    final = None
    async for event in events:
        if event.type == "text_delta":
            print(event.delta, end="", flush=True)
        elif event.type == "completed":
            final = event.response
    print()
    if final is not None:
        print("Usage:", final.usage.total_tokens)


async def main() -> None:
    # Reasoning models spend output tokens before any text; a tight limit ends the stream
    # as incomplete (StreamInterruptedError with reason "max_output_tokens").
    llm = LLM(os.getenv("ASTRA_MODEL", "gpt-6-luna"), max_tokens=1024)

    print("LLM stream:")
    show(llm.stream([Message(role="user", content="Explain a SQLite checkpoint briefly.")]))

    agent = Agent(llm=llm, role="Tutor", goal="Explain technical ideas simply")
    print("Agent stream:")
    show(agent.stream("Explain how resuming a saved graph works."))

    counter = Agent(llm=llm, role="Editor", goal="Answer questions about text", tools=[word_count])
    print("Agent stream with tools:")
    show(counter.stream('How many words are in "the quick brown fox jumps"?'))

    print("Async agent stream:")
    await show_async(agent.astream("Say one short sentence about state."))


if __name__ == "__main__":
    asyncio.run(main())
