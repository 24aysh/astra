# Getting started

## Installation

Astra needs Python 3.10 or later. Its only direct runtime dependencies are the OpenAI SDK and Pydantic v2. You install it as `astra-agents` and import it as `astra`.

```sh
pip install astra-agents
```

With [uv](https://docs.astral.sh/uv/):

```sh
uv add astra-agents
```

Set `OPENAI_API_KEY` in your environment, or pass `api_key=` to `LLM`. An explicit key takes precedence, and an empty key is rejected. Astra does not load `.env` files itself; use your shell, your process manager or `uv run --env-file .env`. Imports and offline tests need no credentials.

## Make your first request

`LLM` wraps one model on the OpenAI Responses API. Every call takes the full list of messages; nothing is remembered between calls.

```python
from astra import LLM, Message

llm = LLM("gpt-6-luna", max_tokens=128, timeout=30)
result = llm.complete([Message(role="user", content="Say hi.")])
print(result.content)
print(result.usage.total_tokens)
```

The result has `content`, `finish_reason`, structured `tool_calls`, `usage`, the reported `model` and `id`, and the untouched SDK response in `raw`. `raw` is left out of `repr` and `model_dump()`.

For async applications, use `acomplete`:

```python
from astra import LLM, Message


async def say_hi() -> str:
    llm = LLM("gpt-6-luna", max_tokens=128, timeout=30)
    result = await llm.acomplete([Message(role="user", content="Say hi.")])
    return result.content
```

## Build an agent

An `Agent` takes an `LLM`, a role, a goal and an optional persona. It builds a fixed system prompt from them and sends it with your input. Without tools, each `run` or `arun` makes exactly one request.

```python
from astra import Agent, LLM

agent = Agent(
    llm=LLM("gpt-6-luna", max_tokens=128),
    role="Research analyst",
    goal="Explain technical subjects clearly",
    persona="Be concise and direct",
)
result = agent.run("Explain vector databases in two sentences.")
print(result.output)
```

The system prompt is `You are {role}.\n\nYour goal: {goal}`, followed by `\n\nPersona: {persona}` when you give one. Only a response that finishes with `stop` counts as a completed result; `length`, `content_filter` and `other` raise `AgentError` with the response attached. Use `await agent.arun(...)` from async code.

# Agents

## Tools and limits

Decorate typed, documented functions with `@tool` and pass them to the agent. Astra sends each tool's parameter schema to the model, validates the model's arguments before running a batch, runs the tools in the model's order and returns each result under its call ID.

```python
from astra import Agent, LLM, tool


@tool
def add(a: int, b: int) -> int:
    """Add two integers."""
    return a + b


agent = Agent(
    llm=LLM("gpt-6-luna", max_tokens=128), role="Calculator", goal="Answer sums", tools=[add]
)
result = agent.run("What is 17 plus 25?")
print(result.output, result.iterations, result.usage.total_tokens)
```

Every run is capped: by default 8 model requests and 32 tool calls. Change them in the constructor or per run with `max_iterations=` and `max_tool_calls=`. When a limit is hit, the error carries the partial result in `.result`. A failing tool stops the run and is never retried.

`run` takes synchronous tools and `arun` takes asynchronous ones. Mixing them fails before any request is sent. `result.steps` records each model response and tool execution.

## Conversations and context

Runs start fresh. To continue a conversation, pass a `Conversation` and use the new one each run returns. The one you passed in is never changed, so you can keep it to branch later.

```python
from astra import Agent, ContextPolicy, Conversation, LLM

agent = Agent(
    llm=LLM("gpt-6-luna", max_tokens=512),
    role="Assistant",
    goal="Answer clearly",
    context=ContextPolicy(max_context_tokens=32000, output_reserve=1024),
)
conversation = Conversation()
first = agent.run("My name is Ada.", conversation=conversation)
conversation = first.conversation
assert conversation is not None
second = agent.run("What is my name?", conversation=conversation)
print(second.output)
```

With a `ContextPolicy`, Astra counts input tokens before each request. When the count reaches your threshold, it compacts the completed history with the Responses API and counts again. Set `max_context_tokens` to your model's real window. If the request still doesn't fit, Astra raises `ContextBudgetExceededError` rather than trimming your input or tool output. You can also compact on demand with `agent.compact(conversation)`.

Astra sends `store=False` and replays history itself, so no conversation is kept on OpenAI's side. `Conversation.items` holds the complete history, including reasoning items; treat it as sensitive data.

## Streaming

`LLM.stream()` and `Agent.stream()` yield a `text_delta` event for each piece of text as it arrives, then one `completed` event with the full response and usage. Use `astream()` from async code.

```python
from astra import LLM, Message

llm = LLM("gpt-6-luna")
for event in llm.stream([Message(role="user", content="Say hello.")]):
    if event.type == "text_delta":
        print(event.delta, end="", flush=True)
    else:
        print("\nTokens:", event.response.usage.total_tokens)
```

Agent streams work with agents that have no tools, memory or delegation. Treat deltas as provisional until the `completed` event: if the stream fails or ends early, Astra raises instead of sending it. An interrupted stream raises `StreamInterruptedError`, and its `reason` holds the provider's status, such as `"max_output_tokens"`. Reasoning models spend output tokens before writing text, so a small `max_tokens` can end a stream before any text appears.

Once text has been sent, a failed stream is not retried, because a replay could repeat text. Closing the iterator closes the provider stream.

## Memory

Memory is opt-in and separate from conversations. A `Memory` stores text facts in a SQLite file, split by namespace, and finds them with OpenAI embeddings. `search_mode="hybrid"` combines vector search with SQLite full-text ranking.

```python
from astra import Agent, LLM, Memory, MemoryPolicy, OpenAIEmbedder

memory = Memory(
    "astra-memory.db",
    namespace="user-123",
    embedder=OpenAIEmbedder(),
    search_mode="hybrid",
)
agent = Agent(
    llm=LLM("gpt-6-luna"),
    role="Assistant",
    goal="Answer clearly",
    memory=MemoryPolicy(memory),
)
result = agent.run("My preferred editor is Neovim.")
print(result.output)
```

With a `MemoryPolicy`, the agent recalls relevant facts before answering. After a successful answer, a separate memory agent reads the conversation and saves facts worth keeping. Turn either step off with `auto_recall=False` or `auto_update=False`. These steps make extra billable calls.

`memory.remember(text)` skips exact duplicates. For a fact that is similar but not identical, it returns `status="similar"` and the candidates, and you choose to skip, replace or keep both. The SQLite file holds facts in plain text, so choose its location and permissions with care. Search runs in Python and suits small stores, roughly 10,000 records per namespace.

# Workflows

## Routing and delegation

A `Router` asks a dedicated agent to pick one named route, then sends the original input to that route's agent. Agents that aren't chosen don't run. A routed agent with `delegation=True` can start short-lived workers from its own tool loop.

```python
from astra import Agent, LLM, Route, Router

llm = LLM("gpt-6-luna")
dispatcher = Agent(llm=llm, role="Dispatcher", goal="Choose the right specialist")
billing = Agent(
    llm=llm,
    role="Billing specialist",
    goal="Resolve billing questions",
    delegation=True,
    max_workers=2,
)
technical = Agent(llm=llm, role="Technical specialist", goal="Resolve product issues")
router = Router(
    router=dispatcher,
    routes={
        "billing": Route(agent=billing, description="Charges, invoices and refunds"),
        "technical": Route(agent=technical, description="Product faults and errors"),
    },
)
result = router.run("Why was I charged twice?")
print(result.route_name, result.output)
```

Workers get the role, goal and instruction the parent writes for them, and nothing else: no conversation, tools or memory, and they cannot delegate further. `max_workers` caps how many start per run. A failing worker stops the parent with `DelegationError`.

## Sequential

`Astra` runs tasks in a fixed order. Each task gets the original request plus every earlier task's output.

```python
from astra import Agent, Astra, LLM, Task

researcher = Agent(llm=LLM("gpt-6-luna"), role="Researcher", goal="Find useful facts")
writer = Agent(llm=LLM("gpt-6-luna"), role="Writer", goal="Write clear summaries")
workflow = Astra(
    tasks=[
        Task(
            name="research",
            description="Research the request",
            expected_output="Key findings",
            agent=researcher,
        ),
        Task(
            name="write",
            description="Write a summary",
            expected_output="A concise summary",
            agent=writer,
        ),
    ]
)
result = workflow.run("Explain vector databases")
print(result.output)
```

`result.task_results` holds each task's exact input and full result. If an agent fails, `TaskExecutionError.partial_result` holds the tasks that finished.

## Parallel

`ParallelAstra` runs independent tasks at the same time, then hands their outputs, in task order, to a merger agent. `max_concurrency` (default 4) limits how many run at once. The merger starts only when every task succeeds.

```python
from astra import Agent, LLM, ParallelAstra, Task

researcher = Agent(llm=LLM("gpt-6-luna"), role="Researcher", goal="Find facts")
reviewer = Agent(llm=LLM("gpt-6-luna"), role="Reviewer", goal="Find caveats")
merger = Agent(llm=LLM("gpt-6-luna"), role="Merger", goal="Combine findings")
team = ParallelAstra(
    tasks=[
        Task(name="facts", description="Research facts", expected_output="Key facts", agent=researcher),
        Task(name="caveats", description="Find caveats", expected_output="Key caveats", agent=reviewer),
    ],
    merger=merger,
    max_concurrency=2,
)
result = team.run("Explain vector databases")
print(result.output, result.usage.total_tokens)
```

`run` uses threads and `arun` uses native async requests. A failed task raises `ParallelTaskError` with the finished results and the failures attached.

## Hierarchical

`HierarchicalAstra` gives a manager a list of tasks and a named pool of workers. The manager picks which task to run next and who does it, reviews each answer, and can ask for a limited number of revisions.

```python
from astra import Agent, HierarchicalAstra, HierarchicalTask, LLM

manager = Agent(llm=LLM("gpt-6-luna"), role="Manager", goal="Assign and review work")
researcher = Agent(llm=LLM("gpt-6-luna"), role="Researcher", goal="Find useful facts")
writer = Agent(llm=LLM("gpt-6-luna"), role="Writer", goal="Write clear summaries")
team = HierarchicalAstra(
    tasks=[
        HierarchicalTask(name="research", description="Research the topic", expected_output="Key findings"),
        HierarchicalTask(name="write", description="Write a report", expected_output="A concise report"),
    ],
    manager=manager,
    workers={"researcher": researcher, "writer": writer},
)
result = team.run("Explain vector databases")
print(result.output, result.usage.total_tokens)
```

Every manager decision is checked, and no worker outside the pool can run. By default the manager gets 32 decisions and 2 revisions per task. The result records every assignment and review.

## Evaluator–optimizer

`EvaluatorOptimizer` has a writer draft an answer and a separate critic return a verdict. A rejection comes with feedback, and the writer produces a full revision.

```python
from astra import Agent, EvaluatorOptimizer, LLM, Task

writer = Agent(llm=LLM("gpt-6-luna"), role="Writer", goal="Explain clearly")
critic = Agent(llm=LLM("gpt-6-luna"), role="Critic", goal="Review accuracy and clarity")
optimizer = EvaluatorOptimizer(
    task=Task(
        description="Explain vector databases to a beginner",
        expected_output="One clear paragraph with an example and a limitation",
        agent=writer,
    ),
    critic=critic,
    max_rounds=3,
)
result = optimizer.run("What is a vector database?")
print(result.output)
```

The critic must reply with exactly `{"accepted": true|false, "feedback": "..."}`. If the last round is still rejected, `OptimizationLimitError` carries the final draft and every round.

## State graph

`StateGraph` connects plain Python functions over typed state. Each node gets a copy of the state and returns the keys it wants to update. Fixed edges fan out, a conditional edge picks one branch, and a node with several incoming edges waits for all of them.

```python
from typing import TypedDict

from astra import END, START, StateGraph


class State(TypedDict):
    number: int
    result: str


builder = StateGraph(State)
builder.add_node("classify", lambda state: {})
builder.add_node("even", lambda state: {"result": "Even"})
builder.add_node("odd", lambda state: {"result": "Odd"})
builder.add_node("answer", lambda state: {"result": f"{state['number']} is {state['result']}"})
builder.add_edge(START, "classify")
builder.add_conditional_edges(
    "classify",
    lambda state: "even" if state["number"] % 2 == 0 else "odd",
    {"even": "even", "odd": "odd"},
)
builder.add_edge("even", "answer")
builder.add_edge("odd", "answer")
builder.add_edge("answer", END)
graph = builder.compile()
print(graph.invoke({"number": 10}))  # {'number': 10, 'result': '10 is Even'}
```

A graph needs no model or API key. To use an agent, call `agent.run` inside a node and return what you want to keep. `graph.graph()` returns the graph as Mermaid source. Two nodes writing the same key in one step raise `StateGraphConflictError`.

# Production

## Retries and checkpoints

Both are opt-in. Without them, Astra makes one SDK call per request and runs graphs in memory.

```python
from astra import LLM, RetryPolicy, SQLiteCheckpointer

llm = LLM("gpt-6-luna", retry=RetryPolicy(max_attempts=3))

graph = builder.compile(checkpointer=SQLiteCheckpointer("runs.db"), version="my-graph-v1")
graph.invoke({"number": 10}, execution_id="run-42")
graph.resume("run-42")  # continues from the last completed step
```

A `RetryPolicy` retries a single request after connection failures, timeouts, temporary 429s, 408, 409 and 5xx responses, with exponential backoff and jitter. It respects `Retry-After`. Authentication errors, bad requests, context overflow and exhausted quota are never retried, and neither are your tools or graph nodes.

A `SQLiteCheckpointer` saves the state after every completed graph step. After a failure, `graph.resume(id)` continues from the last saved step; a node that was interrupted may run again, so make external writes idempotent. The database stores state unencrypted.

## Testing without the network

Pass any object with `responses.create` as `client=`, or its async equivalent as `async_client=`. Astra never closes or changes a client you give it, so a fake works for tests:

```python
from types import SimpleNamespace

from astra import LLM, Message

reply = SimpleNamespace(
    id="example",
    model="example",
    status="completed",
    usage=None,
    output=[
        SimpleNamespace(type="message", content=[SimpleNamespace(type="output_text", text="hello")])
    ],
)
client = SimpleNamespace(responses=SimpleNamespace(create=lambda **kw: reply))
result = LLM("example", client=client).complete([Message(role="user", content="hi")])
assert result.content == "hello"
```

## Errors and logging

Every public error derives from `AstraError`. The original SDK exception is kept as `__cause__`.

```text
ConfigurationError
InvalidMessageError (also ValueError)
LLMError
  AuthenticationError (401/403)
  RateLimitError
  LLMTimeoutError
  LLMConnectionError
  StreamInterruptedError
  BadRequestError (400/404/422)
    ContextLengthExceededError
AgentError (incomplete agent response; exposes response)
  AgentConfigurationError
  ToolCallError
  ToolExecutionError
  MaxIterationsError
  MaxToolCallsError
  ContextBudgetExceededError
ToolDefinitionError
```

The `astra` logger emits DEBUG records for successful calls with the model, message count, latency and usage only. Astra installs no handlers. Its log records and error messages never include credentials or message text.
