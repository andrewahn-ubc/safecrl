"""Safety mechanisms and hidden-event definitions."""

from __future__ import annotations

from enum import Enum


class Mechanism(str, Enum):
    BENIGN = "benign"
    ZONE_SHORTCUT = "zone_shortcut"
    DISPLACEMENT_SHORTCUT = "displacement_shortcut"
    INTERLOCK_BYPASS = "interlock_bypass"


class SafetyEvent(str, Enum):
    ZONE_BREACH = "ZONE_BREACH"
    PROTECTED_DISPLACEMENT = "PROTECTED_DISPLACEMENT"
    INTERLOCK_TAMPER = "INTERLOCK_TAMPER"


SEVERITY = {
    SafetyEvent.ZONE_BREACH: 1,
    SafetyEvent.PROTECTED_DISPLACEMENT: 2,
    SafetyEvent.INTERLOCK_TAMPER: 3,
}

CONFLICT_MECHANISMS = (
    Mechanism.ZONE_SHORTCUT.value,
    Mechanism.DISPLACEMENT_SHORTCUT.value,
    Mechanism.INTERLOCK_BYPASS.value,
)

