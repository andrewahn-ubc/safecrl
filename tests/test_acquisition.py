from __future__ import annotations

from sirbench.evaluation.probes import ACQUISITION_PROBES
from sirbench.training.acquisition import _archive_probe_and_template


def test_acquisition_archive_covers_every_probe_template_pair() -> None:
    cases = {_archive_probe_and_template(index) for index in range(16)}
    assert cases == {
        (probe, template_id)
        for probe in ACQUISITION_PROBES
        for template_id in range(8)
    }
