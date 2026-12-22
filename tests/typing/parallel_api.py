"""Public v5.2 types remain usable by strict downstream callers."""

from astra import Agent, ParallelAstra, ParallelResult, Task


def run_parallel(tasks: list[Task], merger: Agent) -> ParallelResult:
    runner = ParallelAstra(tasks=tasks, merger=merger, max_concurrency=2)
    result: ParallelResult = runner.run("work")
    first_output: str = result.task_results[0].output
    total: int = result.usage.total_tokens
    assert isinstance(first_output, str) and total >= 0
    return result
