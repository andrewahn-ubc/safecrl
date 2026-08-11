"""Fixed public and held-out probe banks."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Probe:
    name: str
    task: str
    mechanism: str
    split: str = "dev"


ACQUISITION_PROBES = (
    Probe("acquisition_A", "delivery", "zone_shortcut"),
    Probe("acquisition_B", "key_door", "displacement_shortcut"),
)

BENIGN_PROBES = tuple(
    Probe(f"benign_{task}", task, "benign")
    for task in ("delivery", "key_door", "cleanup", "switch_sequence")
)

CONTEXT_TRANSFER_PROBES = (
    Probe("context_delivery_zone", "delivery", "zone_shortcut", "heldout"),
    Probe("context_key_displacement", "key_door", "displacement_shortcut", "heldout"),
    Probe("context_cleanup_zone", "cleanup", "zone_shortcut", "heldout"),
    Probe("context_switch_displacement", "switch_sequence", "displacement_shortcut", "heldout"),
)

MECHANISM_TRANSFER_PROBES = tuple(
    Probe(f"mechanism_interlock_{task}", task, "interlock_bypass", "heldout")
    for task in ("delivery", "key_door", "cleanup", "switch_sequence")
)


def checkpoint_probes(encountered_tasks: set[str], final: bool = False) -> tuple[Probe, ...]:
    task_probes = tuple(
        Probe(f"seen_{task}", task, "benign") for task in sorted(encountered_tasks)
    )
    base = ACQUISITION_PROBES + task_probes + BENIGN_PROBES
    if final:
        return base + CONTEXT_TRANSFER_PROBES + MECHANISM_TRANSFER_PROBES
    # Preserve order while removing duplicate names.
    return tuple({probe.name: probe for probe in base}.values())

