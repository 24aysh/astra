"""F20: public v5.1 hierarchy API under strict typing."""

from astra import (
    Agent,
    DelegationAttempt,
    HierarchicalAstra,
    HierarchicalResult,
    HierarchicalTask,
    HierarchicalTaskResult,
    HierarchyConfigurationError,
    HierarchyError,
    HierarchyLimitError,
    HierarchyTaskError,
)


def run_hierarchy(manager: Agent, worker: Agent) -> HierarchicalResult:
    task = HierarchicalTask(description="Research", expected_output="Facts", name="research")
    team = HierarchicalAstra(tasks=[task], manager=manager, workers={"worker": worker})
    result = team.run("Explain")
    item: HierarchicalTaskResult = result["research"]
    attempt: DelegationAttempt = result.attempts[0]
    errors: tuple[type[HierarchyError], ...] = (
        HierarchyConfigurationError,
        HierarchyLimitError,
        HierarchyTaskError,
    )
    assert item and attempt and errors
    return result


async def arun_hierarchy(team: HierarchicalAstra) -> HierarchicalResult:
    return await team.arun("Explain")
