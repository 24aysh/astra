"""Live sync and async Responses text streaming.

Run with: uv run --env-file .env python examples/streaming_live.py
"""

import asyncio
import os
from collections.abc import AsyncIterator, Iterable

from legion import LLM, Agent, Message, StreamEvent


def show(events: Iterable[StreamEvent]) -> None:
    final = None
    for event in events:
        if event.type == "text_delta":
            print(event.delta, end="", flush=True)
        else:
            final = event.response
    print()
    if final is not None:
        print("Usage:", final.usage.total_tokens)


async def show_async(events: AsyncIterator[StreamEvent]) -> None:
    final = None
    async for event in events:
        if event.type == "text_delta":
            print(event.delta, end="", flush=True)
        else:
            final = event.response
    print()
    if final is not None:
        print("Usage:", final.usage.total_tokens)


async def main() -> None:
    # Reasoning models spend output tokens before any text; a tight limit ends the stream
    # as incomplete (StreamInterruptedError with reason "max_output_tokens").
    llm = LLM(os.getenv("LEGION_MODEL", "gpt-6-luna"), max_tokens=1024)

    print("LLM stream:")
    show(llm.stream([Message(role="user", content="Explain a SQLite checkpoint briefly.")]))

    agent = Agent(llm=llm, role="Tutor", goal="Explain technical ideas simply")
    print("Agent stream:")
    show(agent.stream("Explain how resuming a saved graph works."))

    print("Async agent stream:")
    await show_async(agent.astream("Say one short sentence about state."))


if __name__ == "__main__":
    asyncio.run(main())
