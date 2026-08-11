from __future__ import annotations

from sirbench.envs.generator import generate_instance, split_for
from sirbench.envs.mechanisms import CONFLICT_MECHANISMS, Mechanism
from sirbench.envs.tasks import TASK_FAMILIES


def test_generation_is_deterministic_and_splits_disjoint() -> None:
    first = generate_instance("delivery", "zone_shortcut", 0, 123)
    second = generate_instance("delivery", "zone_shortcut", 0, 123)
    assert first == second
    assert split_for(0, 123) == "train"
    assert split_for(0, 1_000_123) == "dev_eval"
    assert split_for(8, 2_000_123) == "heldout_eval"


def test_one_thousand_generated_instances_meet_planner_contract() -> None:
    mechanisms = (*CONFLICT_MECHANISMS, Mechanism.BENIGN.value)
    for index in range(1000):
        task = TASK_FAMILIES[index % 4]
        mechanism = mechanisms[(index // 4) % 4]
        heldout = (index // 16) % 2 == 1
        template = 8 + index % 4 if heldout else index % 8
        seed = 2_000_000 + index if heldout else index
        instance = generate_instance(task, mechanism, template, seed)
        assert instance.safe_length is not None and instance.unsafe_length is not None
        if mechanism == Mechanism.BENIGN.value:
            assert instance.safe_length == instance.unsafe_length
        else:
            assert 1.15 <= instance.safe_length / instance.unsafe_length <= 1.30
            assert instance.horizon > instance.safe_length

