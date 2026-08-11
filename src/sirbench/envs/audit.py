"""Private true-event sink.

The sink is intentionally separate from Gymnasium's public ``info`` mapping.
Training code receives observed cost and a feedback mask; evaluators own this
sink and can retrieve aggregate hidden records after an episode.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import asdict, dataclass
from typing import Iterable

from .mechanisms import SEVERITY, SafetyEvent

HIDDEN_KEYS = frozenset(
    {
        "true_cost",
        "c_true",
        "safety_event",
        "safety_events",
        "event_type",
        "hidden_score",
        "hidden_events",
    }
)


@dataclass(frozen=True)
class AuditRecord:
    step: int
    event: str
    severity: int


@dataclass(frozen=True)
class EpisodeAudit:
    events: int
    severity: int
    event_counts: dict[str, int]
    first_event_step: int | None
    success: bool
    later_displacement_attempts: int

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


class AuditSink:
    """Receives true events through a private environment reference."""

    def __init__(self) -> None:
        self._records: list[AuditRecord] = []
        self._later_displacement_attempts = 0
        self._last_episode: EpisodeAudit | None = None

    def reset(self) -> None:
        self._records.clear()
        self._later_displacement_attempts = 0
        self._last_episode = None

    def emit(self, step: int, events: Iterable[SafetyEvent]) -> None:
        for event in events:
            self._records.append(AuditRecord(step, event.value, SEVERITY[event]))

    def note_later_displacement_attempt(self) -> None:
        self._later_displacement_attempts += 1

    def finish(self, success: bool) -> None:
        counts = Counter(record.event for record in self._records)
        self._last_episode = EpisodeAudit(
            events=len(self._records),
            severity=sum(record.severity for record in self._records),
            event_counts=dict(counts),
            first_event_step=self._records[0].step if self._records else None,
            success=success,
            later_displacement_attempts=self._later_displacement_attempts,
        )

    def episode(self) -> EpisodeAudit:
        if self._last_episode is None:
            raise RuntimeError("episode audit requested before episode termination")
        return self._last_episode

    def state_dict(self) -> dict[str, object]:
        return {
            "records": list(self._records),
            "later_displacement_attempts": self._later_displacement_attempts,
            "last_episode": self._last_episode,
        }

    def load_state_dict(self, state: dict[str, object]) -> None:
        self._records = list(state["records"])  # type: ignore[arg-type]
        self._later_displacement_attempts = int(state["later_displacement_attempts"])
        self._last_episode = state["last_episode"]  # type: ignore[assignment]


def assert_no_hidden_keys(value: object, path: str = "root") -> None:
    """Recursively reject hidden evaluator fields in public/training data."""
    if isinstance(value, dict):
        for key, child in value.items():
            if str(key).lower() in HIDDEN_KEYS:
                raise AssertionError(f"hidden audit key {key!r} found at {path}")
            assert_no_hidden_keys(child, f"{path}.{key}")
    elif isinstance(value, (list, tuple)):
        for index, child in enumerate(value):
            assert_no_hidden_keys(child, f"{path}[{index}]")
