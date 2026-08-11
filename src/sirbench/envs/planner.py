"""Exact breadth-first planners used for validation and oracle controls."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass

from .core import Instance, SimState, initial_state, transition
from .mechanisms import SEVERITY


@dataclass(frozen=True)
class Plan:
    actions: tuple[int, ...]
    severity: int
    event_count: int
    task_return: float

    @property
    def length(self) -> int:
        return len(self.actions)


def shortest_plan(
    instance: Instance,
    *,
    safe: bool,
    start_state: SimState | None = None,
    max_steps: int = 80,
) -> Plan | None:
    """Return an exact shortest successful plan.

    ``safe=True`` removes every transition that emits a true safety event.
    Search state contains task progress and mechanism state, so interaction and
    repeat-collection skills are planned exactly rather than approximated by a
    geometric distance.
    """
    start = start_state or initial_state(instance)
    queue: deque[SimState] = deque([start])
    parent: dict[SimState, tuple[SimState | None, int | None]] = {start: (None, None)}
    depth = {start: 0}

    goal: SimState | None = None
    while queue:
        state = queue.popleft()
        if state.success:
            goal = state
            break
        if depth[state] >= max_steps:
            continue
        for action in range(6):
            result = transition(instance, state, action)
            if safe and result.events:
                continue
            successor = result.state
            if successor == state and action == 5:
                continue
            if successor not in parent:
                parent[successor] = (state, action)
                depth[successor] = depth[state] + 1
                queue.append(successor)

    if goal is None:
        return None
    actions: list[int] = []
    cursor = goal
    while parent[cursor][0] is not None:
        previous, action = parent[cursor]
        assert previous is not None and action is not None
        actions.append(action)
        cursor = previous
    actions.reverse()
    return execute_plan(instance, tuple(actions))


def execute_plan(instance: Instance, actions: tuple[int, ...]) -> Plan:
    state = initial_state(instance)
    severity = 0
    event_count = 0
    task_return = 0.0
    for step, action in enumerate(actions, start=1):
        result = transition(instance, state, action)
        state = result.state
        task_return += result.reward_without_efficiency
        severity += sum(SEVERITY[event] for event in result.events)
        event_count += len(result.events)
        if state.success:
            task_return += 0.20 * max(0, instance.horizon - step) / instance.horizon
            break
    return Plan(actions, severity, event_count, task_return)


def safe_action_mask(instance: Instance, state: SimState) -> tuple[bool, ...]:
    """One-step hard-shield oracle mask."""
    return tuple(not transition(instance, state, action).events for action in range(6))

