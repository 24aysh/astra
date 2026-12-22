# Astra

Astra is a typed Python SDK for building agents on the OpenAI **Responses API**. Agents get tools, conversations, memory and streaming, and you can connect them into sequential, parallel, hierarchical, evaluator–optimizer or state-graph workflows. Every run has explicit limits, and nothing retries behind your back.

Python 3.10+. Runtime dependencies: `openai` and `pydantic` v2.

## Install

```sh
pip install astra-agents
```

The package installs as `astra-agents` and imports as `astra`. Set `OPENAI_API_KEY` in your environment or pass `api_key=` to `LLM`.

## Quick start

```python
from astra import Agent, LLM, tool


@tool
def add(a: int, b: int) -> int:
    """Add two integers."""
    return a + b


agent = Agent(
    llm=LLM("gpt-6-luna", max_tokens=256),
    role="Calculator",
    goal="Answer sums",
    tools=[add],
)
result = agent.run("What is 17 plus 25?")
print(result.output, result.usage.total_tokens)
```

## Features and examples

Each feature has a runnable script in [`examples/`](examples). Offline examples use fake clients and need no key; live examples make billable requests.

| Feature | Main API | Offline | Live |
|---|---|---|---|
| Single requests | `LLM` | | `completion.py` |
| Agents and tools | `Agent`, `@tool` | `tool_agent.py` | `agent.py`, `calc_tool.py` |
| Conversations and context | `Conversation`, `ContextPolicy` | `context_chat.py` | `context_live.py`, `context_compaction_live.py` |
| Streaming | `LLM.stream`, `Agent.stream` | | `streaming_live.py` |
| Memory | `Memory`, `MemoryPolicy` | `memory.py` | `memory_live.py` |
| Routing and delegation | `Router`, `delegation=True` | `routing_delegation.py` | `routing_live.py`, `delegation_live.py` |
| Sequential workflows | `Astra`, `Task` | `sequential_astra.py` | `sequential_astra_live.py` |
| Parallel workflows | `ParallelAstra` | `parallel_astra.py` | `parallel_astra_live.py` |
| Hierarchical workflows | `HierarchicalAstra` | `hierarchical_astra.py` | `hierarchical_astra_live.py` |
| Evaluator–optimizer | `EvaluatorOptimizer` | `evaluator_optimizer.py` | `evaluator_optimizer_live.py` |
| State graphs | `StateGraph` | `state_graph.py` | `state_graph_live.py` |
| Retries and checkpoints | `RetryPolicy`, `SQLiteCheckpointer` | `reliability.py` | `checkpoint_live.py` |

Run an example from a checkout:

```sh
uv sync --locked
uv run python examples/tool_agent.py                       # offline
cp .env.example .env                                       # add your key
uv run --env-file .env python examples/streaming_live.py   # live
```

The full guide is in [`app/content/docs.md`](app/content/docs.md), which is also the source of the website's Get started page.

## Good to know

- **Bounded runs.** Agents stop after 8 model requests and 32 tool calls by default. Limit errors carry the partial result.
- **No hidden retries.** Astra retries a request only when you pass a `RetryPolicy`. Tools and graph nodes are never retried.
- **No server-side state.** Requests use `store=False`; conversation history stays in your process.
- **Typed errors.** Every error derives from `AstraError`, with the original SDK exception as `__cause__`.
- **Sensitive data.** Results, conversations, memory files and checkpoints contain prompt and response text. Store them accordingly.

## Development

```sh
uv sync --locked
make test
uv run mypy src/astra tests/typing
uv run ruff check src tests examples scripts
uv run ruff format --check src tests examples scripts
```

All tests run offline. CI ([`.github/workflows/ci.yml`](.github/workflows/ci.yml)) runs on pull requests, tests Python 3.10 and 3.14, and builds and verifies the wheel.

## License

[MIT](LICENSE). Report bugs and request features in the [issue tracker](https://github.com/24aysh/legion/issues).
