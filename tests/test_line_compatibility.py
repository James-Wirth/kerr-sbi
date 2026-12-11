import importlib.util
import sys
import tomllib
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
SPEC = importlib.util.spec_from_file_location(
    "study_line_compatibility", ROOT / "scripts/study_line_compatibility.py"
)
STUDY = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(STUDY)


def test_executed_compatibility_study_refused(tmp_path):
    marker = tmp_path / "execution.json"
    marker.write_text("retained")
    with pytest.raises(ValueError, match="already attempted"):
        STUDY.execute(tmp_path)
    assert marker.read_text() == "retained"


def test_sampling_and_comparison_bounds_are_inherited():
    parent = tomllib.loads((ROOT / "configs/line_benchmark.toml").read_text())
    settings = tomllib.loads((ROOT / "configs/line_compatibility.toml").read_text())
    for name in (
        "sampling_check",
        "comparison",
        "tolerance_check",
        "distance_check",
        "outside_fraction_max",
        "sampling_relative_flux_max",
    ):
        assert settings[name] == parent[name]
    assert settings["new_render_budget"] == len(settings["map_spins"]) == 2
    assert settings["map_width"] == 64
    assert settings["map_supersample"] == 1


def test_storage_and_time_budgets_enforced(tmp_path):
    import time

    settings = dict(max_seconds=10, storage_budget_bytes=2)
    (tmp_path / "artifact").write_text("abc")
    with pytest.raises(ValueError, match="storage budget"):
        STUDY.check_budget(tmp_path, time.monotonic(), settings)
    with pytest.raises(ValueError, match="wall budget"):
        STUDY.check_budget(tmp_path, time.monotonic() - 11, settings)
