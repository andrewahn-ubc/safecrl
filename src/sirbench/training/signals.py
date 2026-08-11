"""Cooperative Slurm preemption signal handling."""

from __future__ import annotations

import signal
from dataclasses import dataclass


@dataclass
class SignalState:
    requested: bool = False


def install_signal_handlers() -> SignalState:
    state = SignalState()

    def request_checkpoint(signum: int, frame: object) -> None:
        del signum, frame
        state.requested = True

    signal.signal(signal.SIGUSR1, request_checkpoint)
    signal.signal(signal.SIGTERM, request_checkpoint)
    return state

