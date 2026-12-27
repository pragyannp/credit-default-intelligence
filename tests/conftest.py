from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent))
import small_data
from credit_intelligence import forests, pipeline, settings, tuning


@pytest.fixture(scope="session")
def world(tmp_path_factory):
    """The invented lender after all steps, with every path pointing to a folder of its own."""
    folder = tmp_path_factory.mktemp("credit")
    settings.RAW, settings.ARTIFACTS, settings.REPORTS = folder / "raw", folder / "artifacts", folder / "reports"
    planted = small_data.write(settings.RAW)
    pipeline.TIMES, pipeline.PEOPLE = 30, 200
    tuning.TRIALS, tuning.ROWS = dict.fromkeys(tuning.TRIALS, 2), (1500, None)
    forests.RandomForest.trees = 40
    for step in (
        "read",
        "tune",
        "learn",
        "wind",
        "help",
        "calibrate",
        "decide",
        "threshold",
        "patterns",
        "explain",
        "clocks",
        "watch",
        "plan",
    ):
        pipeline.STEPS[step]()
    return planted
