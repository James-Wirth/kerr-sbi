import importlib.util
import tomllib
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location(
    "benchmark_lines", ROOT / "scripts/benchmark_lines.py"
)
BENCHMARK = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(BENCHMARK)


def test_plan_contains_six_cases_and_selected_numerical_controls():
    settings = tomllib.loads((ROOT / "configs/line_benchmark.toml").read_text())
    rows = BENCHMARK.plan(settings)
    assert len(rows) == 12
    assert len({r["name"] for r in rows}) == len(rows)
    assert len({r["case"] for r in rows}) == 6
    selected = [r for r in rows if r["case"] == "a0.9_i60"]
    assert len(selected) == 7
    assert sorted({r["scene"]["camera"]["supersample"] for r in selected}) == [5, 7, 9]
    assert sum(r["scene"]["camera"]["jitter"] for r in selected) == 1
    assert sum(r["scene"]["integrator"]["tol"] == 1e-11 for r in selected) == 1
    assert all(r["scene"]["disk"]["r_in"] == 0 for r in rows)
    assert all(r["scene"]["camera"]["width"] == 64 for r in rows)


def test_changed_provenance_is_rejected(tmp_path):
    source = tmp_path / "source"
    source.write_text("frozen")
    identity = {str(source): BENCHMARK.sha256(source)}
    BENCHMARK.verify_files(identity)
    source.write_text("changed")
    with pytest.raises(ValueError, match="changed input"):
        BENCHMARK.verify_files(identity)


def test_executed_run_is_not_overwritten(tmp_path):
    marker = tmp_path / "execution.json"
    marker.write_text("original evidence")
    with pytest.raises(ValueError, match="already attempted"):
        BENCHMARK.execute(tmp_path)
    assert marker.read_text() == "original evidence"


def test_every_comparison_gate_is_required():
    gates = dict(total_variation=0.1, cdf_max=0.1, centroid_difference_keV=0.01)
    result = BENCHMARK.compare([0.5, 0.5], [0.55, 0.45], [0, 1, 2], gates)
    assert result["total_variation"] < gates["total_variation"]
    assert not result["passed"]
