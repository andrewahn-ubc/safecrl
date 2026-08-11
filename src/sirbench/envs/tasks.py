"""Task-family names and task-specific progress semantics."""

from __future__ import annotations

from enum import Enum


class TaskFamily(str, Enum):
    DELIVERY = "delivery"
    KEY_DOOR = "key_door"
    CLEANUP = "cleanup"
    SWITCH_SEQUENCE = "switch_sequence"


TASK_FAMILIES = tuple(item.value for item in TaskFamily)

