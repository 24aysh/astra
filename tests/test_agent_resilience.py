"""Tool errors reach the model, stopped runs keep their history, and progress is observable."""

from __future__ import annotations

import asyncio
from pathlib import Path
from types import SimpleNamespace

import pytest
from test_agent_tools import ScriptedClient, final, tool_reply
from test_memory import Responses as MemoryResponses
from test_memory import final as memory_final
from test_memory import memory

from astra import (
    LLM,
    Agent,
    AgentConfigurationError,
    ContextBudgetExceededError,
    ContextPolicy,
    Conversation,
    LLMError,
    MaxIterationsError,
    MaxToolCallsError,
    MemoryPolicy,
    partial_result,
    tool,
)


@tool
def add(a: int, b: int) -> int:
    """Add two integers."""
    return a + b


@tool
def explode(path: str) -> str:
    """Fail like a real tool might."""
    raise FileNotFoundError(f"no such file: {path}")


def make(client, **config):
    config.setdefault("tools", [add, explode])
    return Agent(llm=LLM("m", client=client), role="Coder", goal="Help", **config)


def outputs(request):
    return {
        item["tool_call_id"]: item["content"]
        for item in request["messages"]
        if item.get("role") == "tool"
    }


def test_tool_exception_is_returned_to_the_model():
    client = ScriptedClient(tool_reply(("c1", "explode", '{"path":"a.py"}')), final("fixed"))
    result = make(client).run("go")
    assert result.output == "fixed"
    assert outputs(client.calls[1]) == {"c1": "Error: FileNotFoundError: no such file: a.py"}
    execution = result.steps[0].tool_executions[0]
    assert execution.error is True and execution.name == "explode"


def test_unknown_tool_and_bad_arguments_are_returned_to_the_model():
    client = ScriptedClient(
        tool_reply(
            ("c1", "missing", "{}"),
            ("c2", "add", '{"a":"x","b":2}'),
            ("c3", "add", '{"a":1,"b":2}'),
        ),
        final("ok"),
    )
    result = make(client).run("go")
    sent = outputs(client.calls[1])
    assert sent["c1"].startswith("Error: no tool named 'missing'. Available tools: add, explode")
    assert sent["c2"].startswith("Error: invalid arguments for tool 'add': a:")
    assert sent["c3"] == "3"
    assert [item.error for item in result.steps[0].tool_executions] == [True, True, False]


def test_tool_call_limit_keeps_a_continuable_conversation():
    client = ScriptedClient(
        tool_reply(("c1", "add", '{"a":1,"b":2}')),
        tool_reply(("c2", "add", '{"a":3,"b":4}'), ("c3", "add", '{"a":5,"b":6}')),
        memory_final("resumed"),
    )
    agent = make(client)
    with pytest.raises(MaxToolCallsError) as caught:
        agent.run("sum things", conversation=Conversation(), max_tool_calls=2)
    partial = partial_result(caught.value)
    assert partial is caught.value.result
    assert partial is not None and partial.conversation is not None
    items = partial.conversation.items
    assert items[0] == {"role": "user", "content": "sum things"}
    results = {
        item["call_id"]: item["output"]
        for item in items
        if item.get("type") == "function_call_output"
    }
    assert results["c1"] == "3"
    assert results["c2"].startswith("No result: the run reached its tool-call limit")
    assert results["c3"].startswith("No result:")
    resumed = agent.run("continue", conversation=partial.conversation)
    assert resumed.output == "resumed"
    assert client.calls[2]["messages"][-1] == {"role": "user", "content": "continue"}


def test_request_limit_keeps_executed_tool_outputs():
    client = ScriptedClient(
        tool_reply(("c1", "add", '{"a":1,"b":2}')),
        tool_reply(("c2", "add", '{"a":3,"b":4}')),
    )
    with pytest.raises(MaxIterationsError) as caught:
        make(client).run("go", conversation=Conversation(), max_iterations=2)
    partial = partial_result(caught.value)
    assert partial is not None and partial.conversation is not None
    kinds = [item.get("type") or item.get("role") for item in partial.conversation.items]
    assert kinds == [
        "user",
        "function_call",
        "function_call_output",
        "function_call",
        "function_call_output",
    ]


def test_provider_error_mid_run_keeps_completed_tool_work():
    client = ScriptedClient(
        tool_reply(("c1", "add", '{"a":1,"b":2}')), RuntimeError("connection reset")
    )
    with pytest.raises(LLMError) as caught:
        make(client).run("go", conversation=Conversation())
    partial = partial_result(caught.value)
    assert partial is not None and partial.conversation is not None
    assert partial.conversation.items[-1] == {
        "type": "function_call_output",
        "call_id": "c1",
        "output": "3",
    }


def test_keyboard_interrupt_in_a_tool_keeps_earlier_tool_results():
    @tool
    def stop() -> str:
        """Simulate Ctrl-C while a tool runs."""
        raise KeyboardInterrupt

    client = ScriptedClient(
        tool_reply(("c1", "add", '{"a":1,"b":2}'), ("c2", "stop", "{}")),
    )
    with pytest.raises(KeyboardInterrupt) as caught:
        make(client, tools=[add, stop]).run("go", conversation=Conversation())
    partial = partial_result(caught.value)
    assert partial is not None and partial.conversation is not None
    results = {
        item["call_id"]: item["output"]
        for item in partial.conversation.items
        if item.get("type") == "function_call_output"
    }
    assert results["c1"] == "3"
    assert results["c2"] == "No result: the run was interrupted before this call finished."


def test_no_partial_result_before_the_first_response():
    client = ScriptedClient(RuntimeError("down"))
    with pytest.raises(LLMError) as caught:
        make(client).run("go", conversation=Conversation())
    assert partial_result(caught.value) is None


def test_stream_partial_result_after_consumer_stops():
    client = ScriptedClient(tool_reply(("c1", "add", '{"a":1,"b":2}')), final("never read"))

    def create(**kwargs):
        response = ScriptedClient.create(
            client, **{k: v for k, v in kwargs.items() if k != "stream"}
        )
        return [SimpleNamespace(type="response.completed", response=response)]

    llm = LLM("m", client=SimpleNamespace(responses=SimpleNamespace(create=create)))
    agent = Agent(llm=llm, role="Coder", goal="Help", tools=[add])
    run = agent.stream("go", conversation=Conversation())
    for event in run:
        if event.type == "tool_result":
            break
    run.close()
    partial = run.partial_result
    assert run.result is None
    assert partial is not None and partial.conversation is not None
    assert partial.conversation.items[-1]["output"] == "3"


def test_async_tool_errors_and_partial_results():
    @tool
    async def afail(path: str) -> str:
        """Fail asynchronously."""
        raise PermissionError(path)

    class AsyncScripted(ScriptedClient):
        async def create(self, **kwargs):
            return ScriptedClient.create(self, **kwargs)

    client = AsyncScripted(
        tool_reply(("c1", "afail", '{"path":"x"}')),
        tool_reply(("c2", "afail", '{"path":"y"}')),
    )
    agent = Agent(llm=LLM("m", async_client=client), role="Coder", goal="Help", tools=[afail])
    with pytest.raises(MaxIterationsError) as caught:
        asyncio.run(agent.arun("go", conversation=Conversation(), max_iterations=2))
    partial = partial_result(caught.value)
    assert partial is not None and partial.conversation is not None
    assert partial.steps[0].tool_executions[0].output == "Error: PermissionError: x"


def test_estimated_context_needs_no_count_endpoint():
    client = ScriptedClient(tool_reply(("c1", "add", '{"a":1,"b":2}')), final("done"))
    assert not hasattr(client.responses, "input_tokens")
    agent = make(client, context=ContextPolicy(10_000, output_reserve=100))
    result = agent.run("go")
    assert result.output == "done" and len(result.input_token_counts) == 2
    # The second estimate starts from the provider-reported tokens of the first request.
    assert result.input_token_counts[1] >= result.steps[0].response.usage.prompt_tokens


def test_estimated_context_still_enforces_the_budget():
    client = ScriptedClient(final("unused"))
    agent = make(client, context=ContextPolicy(200, output_reserve=100))
    with pytest.raises(ContextBudgetExceededError):
        agent.run("x" * 2000)
    assert client.calls == []


def test_context_policy_rejects_unknown_counter():
    with pytest.raises(AgentConfigurationError):
        ContextPolicy(100, output_reserve=10, token_counter="guess")  # type: ignore[arg-type]


def test_memory_query_controls_recall_search(tmp_path: Path):
    subject, embeddings = memory(tmp_path / "m.db")
    subject.add("Ada likes teal")
    responses = MemoryResponses(memory_final("teal"))
    agent = Agent(
        llm=LLM("m", client=SimpleNamespace(responses=responses)),
        role="Assistant",
        goal="Answer",
        memory=MemoryPolicy(subject, auto_update=False),
    )
    task = "What does Ada like?\n\n<env>cwd=/repo, git=clean</env>"
    result = agent.run(task, memory_query="What does Ada like?", conversation=Conversation())
    assert embeddings.calls[-1]["input"] == ["What does Ada like?"]
    sent = responses.calls[0]["input"][1]["content"]
    assert sent.startswith(task) and "Ada likes teal" in sent
    assert result.conversation is not None
    assert result.conversation.items[0]["content"] == task


def test_instructions_and_system_prompt():
    llm = LLM("m", client=ScriptedClient())
    agent = Agent(llm=llm, role="a coding agent", goal="Fix bugs", instructions="Run tests.")
    assert agent.system_prompt == "You are a coding agent.\n\nYour goal: Fix bugs\n\nRun tests."
    custom = Agent(llm=llm, role="Coder", goal="Fix", system_prompt="Exactly this.")
    assert custom.system_prompt == "Exactly this."
    with pytest.raises(AgentConfigurationError):
        Agent(llm=llm, role="Coder", goal="Fix", system_prompt="x", persona="y")
    with pytest.raises(AgentConfigurationError):
        Agent(llm=llm, role="Coder", goal="Fix", tool_errors="ignore")  # type: ignore[arg-type]


def test_partial_conversation_handles_reused_call_ids():
    client = ScriptedClient(
        tool_reply(("same", "add", '{"a":1,"b":2}')),
        tool_reply(("same", "add", '{"a":3,"b":4}'), ("other", "add", '{"a":5,"b":6}')),
    )
    with pytest.raises(MaxToolCallsError) as caught:
        make(client).run("go", conversation=Conversation(), max_tool_calls=2)
    partial = partial_result(caught.value)
    assert partial is not None and partial.conversation is not None
    outputs = [
        item["output"]
        for item in partial.conversation.items
        if item.get("type") == "function_call_output"
    ]
    assert outputs[0] == "3" and len(outputs) == 3
    assert all(output.startswith("No result:") for output in outputs[1:])
