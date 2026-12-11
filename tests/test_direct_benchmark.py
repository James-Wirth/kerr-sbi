import importlib.util
import sys
import tomllib
from pathlib import Path

import numpy as np
import pytest

from kerr_sbi.line_spectrum import LineSpectrum

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
SPEC = importlib.util.spec_from_file_location(
    "benchmark_direct_lines", ROOT / "scripts/benchmark_direct_lines.py"
)
BENCHMARK = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(BENCHMARK)


def settings():
    return tomllib.loads((ROOT / "configs/line_direct.toml").read_text())


def test_plan_has_order_labels_and_distance_scaled_caps():
    config = settings()
    BENCHMARK.validate_settings(config)
    rows = BENCHMARK.plan(config)
    assert len(rows) == 8
    assert len({r["name"] for r in rows}) == 8
    assert all(
        r["scene"]["camera"]["supersample"] == r["scene"]["camera"]["supersample_max"] == 1
        for r in rows
    )
    assert [r["scene"]["camera"]["width"] for r in rows[:3]] == [576, 704, 832]
    assert sum(r["scene"]["camera"]["jitter"] for r in rows) == 1
    assert sum(r["scene"]["integrator"]["tol"] == 1e-11 for r in rows) == 1
    far = next(r for r in rows if r["name"] == "far")
    assert far["estimated_seconds"] > 400
    assert far["timeout_seconds"] > 1.5 * far["estimated_seconds"]
    assert sum(r["estimated_seconds"] for r in rows) < config["max_seconds"]


def test_no_new_thresholds_or_post_result_estimator_selection():
    config = settings()
    config["sampling_check"]["total_variation"] = 0.03
    with pytest.raises(ValueError, match="changed inherited"):
        BENCHMARK.validate_settings(config)
    config = settings() | {"primary_estimator": "direct_point"}
    with pytest.raises(ValueError, match="primary estimator changed"):
        BENCHMARK.validate_settings(config)


def test_existing_execution_and_freeze_refused(tmp_path):
    with pytest.raises(ValueError, match="already exists"):
        BENCHMARK.freeze(tmp_path)
    (tmp_path / "execution.json").write_text("retained")
    with pytest.raises(ValueError, match="already attempted"):
        BENCHMARK.execute(tmp_path)
    assert (tmp_path / "execution.json").read_text() == "retained"


def synthetic_assessment(tmp_path, monkeypatch):
    config = settings()
    monkeypatch.setattr(BENCHMARK, "REFERENCE", tmp_path)
    edges = np.array([0, 1, 2])
    np.savez(tmp_path / "a0.9_i60.npz", reference_probability=[0.5, 0.5])
    spectra, records = {}, {}
    for name in ("regular576", "regular704", "regular832", "shifted", "tight", "near", "far"):
        directory = tmp_path / name
        directory.mkdir()
        np.savez(directory / "spectra.npz", hit=[1], crossing_counts=[0])
        records[name] = dict(directory=str(directory))
        s = LineSpectrum(edges, np.array([0.5, 0.5]), 1, 0, 0, 1, 0.5, "photon")
        spectra[name] = {key: s for key in ("direct_cell", "direct_point", "all_cell", "all_point")}
    return dict(
        spectra=spectra,
        records=records,
        protocol={"settings": config},
        edges=edges,
        bridge={"passed": True},
    )


def test_acceptance_requires_both_refinements_pattern_and_distances(tmp_path, monkeypatch):
    args = synthetic_assessment(tmp_path, monkeypatch)
    baseline = BENCHMARK.assess(**args)
    assert baseline["selected_case_numerical_checks_passed"]
    assert not baseline["benchmark_validated"]
    for name in ("regular576", "regular704", "shifted", "near", "far"):
        altered = dict(args["spectra"])
        del altered[name]
        result = BENCHMARK.assess(**(args | {"spectra": altered}))
        assert not result["selected_case_numerical_checks_passed"]
    args["spectra"]["regular576"]["direct_cell"] = LineSpectrum(
        args["edges"], np.array([0.6, 0.4]), 1, 0, 0, 1, 0.5, "photon"
    )
    assert not BENCHMARK.assess(**args)["selected_case_numerical_checks_passed"]


def test_label_changes_prevent_acceptance(tmp_path, monkeypatch):
    args = synthetic_assessment(tmp_path, monkeypatch)
    np.savez(tmp_path / "tight/spectra.npz", hit=[1], crossing_counts=[1])
    result = BENCHMARK.assess(**args)
    assert not result["tolerance_labels"]["passed"]
    assert not result["selected_case_numerical_checks_passed"]
