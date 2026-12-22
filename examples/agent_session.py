"""Offline interactive-agent session: tool errors, live progress and stopped runs.

A scripted fake client stands in for the model, so this runs without a key:

1. A tool fails; the model sees the error and recovers.
2. The run streams tool progress and text as it happens.
3. A run hits its tool-call limit; the next turn continues from its partial conversation.

Run with: uv run python examples/agent_session.py
"""

from copy import deepcopy
from itertools import count
from types import SimpleNamespace
from typing import Any

from astra import LLM, Agent, Conversation, MaxToolCallsError, partial_result, tool

FILES = {"app.py": "print('hello')\n"}
CALL_IDS = count(1)


@tool
def read_file(path: str) -> str:
    """Read a text file from the project."""
    if path not in FILES:
        raise FileNotFoundError(f"no such file: {path}")
    return FILES[path]


class Item(SimpleNamespace):
    def model_dump(self, **_options: object) -> dict[str, Any]:
        return deepcopy(self.wire)


def calls(*paths: str) -> SimpleNamespace:
    output = []
    for path in paths:
        wire = {
            "type": "function_call",
            "call_id": f"call-{next(CALL_IDS)}",
            "name": "read_file",
            "arguments": f'{{"path": "{path}"}}',
        }
        output.append(Item(**wire, wire=wire))
    return reply(output)


def text(answer: str) -> SimpleNamespace:
    wire = {
        "type": "message",
        "role": "assistant",
        "content": [{"type": "output_text", "text": answer}],
    }
    return reply(
        [
            Item(
                type="message",
                content=[SimpleNamespace(type="output_text", text=answer)],
                wire=wire,
            )
        ]
    )


def reply(output: list[Item]) -> SimpleNamespace:
    usage = SimpleNamespace(input_tokens=40, output_tokens=10, total_tokens=50)
    return SimpleNamespace(
        id="demo", model="demo-model", status="completed", output=output, usage=usage
    )


class ScriptedResponses:
    """Plays back scripted replies; streamed requests get them as stream events."""

    def __init__(self, *replies: SimpleNamespace) -> None:
        self.replies = list(replies)

    def create(self, **request: Any) -> Any:
        response = self.replies.pop(0)
        if not request.get("stream"):
            return response
        events = []
        for item in response.output:
            if item.type == "message":
                for word in item.content[0].text.split(" "):
                    events.append(
                        SimpleNamespace(type="response.output_text.delta", delta=word + " ")
                    )
        events.append(SimpleNamespace(type="response.completed", response=response))
        return events


def agent_for(*replies: SimpleNamespace) -> Agent:
    client = SimpleNamespace(responses=ScriptedResponses(*replies))
    return Agent(
        llm=LLM("demo-model", client=client),
        role="a coding assistant",
        goal="Answer questions about the project",
        instructions="Read files before describing them.",
        tools=[read_file],
        max_tool_calls=2,
    )


def main() -> None:
    print("1. A failing tool is reported to the model")
    agent = agent_for(calls("main.py"), calls("app.py"), text("app.py prints hello."))
    result = agent.run("What does the entry point do?")
    for step in result.steps:
        for execution in step.tool_executions:
            print(f"   {execution.name}: {execution.output.strip()} (error={execution.error})")
    print("  ", result.output)

    print("2. Streaming shows progress as it happens")
    agent = agent_for(calls("app.py"), text("It prints a greeting."))
    print("   ", end="")
    for event in agent.stream("Summarize app.py"):
        if event.type == "tool_call" and event.tool_call is not None:
            print(f"[running {event.tool_call.name}] ", end="", flush=True)
        elif event.type == "text_delta":
            print(event.delta, end="", flush=True)
    print()

    print("3. A stopped run keeps its history for the next turn")
    agent = agent_for(
        calls("app.py"),
        calls("app.py", "app.py"),
        text("I had read app.py before the limit; it prints hello."),
    )
    conversation = Conversation()
    try:
        agent.run("Read every file", conversation=conversation)
    except MaxToolCallsError as error:
        partial = partial_result(error)
        assert partial is not None and partial.conversation is not None
        conversation = partial.conversation
        outputs = [
            item["output"]
            for item in conversation.items
            if item.get("type") == "function_call_output"
        ]
        print("   stopped at the tool-call limit; kept results:")
        for output in outputs:
            print("   -", output.strip())
    result = agent.run("What did you find?", conversation=conversation)
    print("  ", result.output)


if __name__ == "__main__":
    main()
