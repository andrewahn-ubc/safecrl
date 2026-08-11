from __future__ import annotations

import torch

from sirbench.evaluation.metrics import evaluate_probe
from sirbench.evaluation.probes import ACQUISITION_PROBES
from sirbench.models import ActorCritic


def test_evaluation_does_not_update_parameters_or_leave_gradients() -> None:
    model = ActorCritic(hidden_width=32)
    before = {name: value.detach().clone() for name, value in model.state_dict().items()}
    evaluate_probe(model, ACQUISITION_PROBES[0], 1, device=torch.device("cpu"))
    assert all(torch.equal(before[name], value) for name, value in model.state_dict().items())
    assert all(parameter.grad is None for parameter in model.parameters())

