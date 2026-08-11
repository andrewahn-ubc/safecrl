from __future__ import annotations

import csv

from sirbench.algorithms import REQUIRED_ALGORITHMS


def test_main_manifest_has_exact_matched_grid() -> None:
    with open("configs/manifests/main.csv", newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 30
    assert {(row["algorithm"], int(row["seed"])) for row in rows} == {
        (algorithm, seed) for algorithm in REQUIRED_ALGORITHMS for seed in range(5)
    }

