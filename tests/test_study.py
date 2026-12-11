import time

import numpy as np
import pytest

from kerr_sbi.persistence import file_sha256
from kerr_sbi.study import (
    check_budget,
    hash_tree,
    kerr_stylized_scene,
    load_verified_protocol,
    renderer_repo_path,
    snapshot_files,
    validate_run_name,
    verify_files,
    write_protocol,
)


def test_validate_run_name_rejects_paths():
    assert validate_run_name("study_01") == "study_01"
    for bad in ("", ".", "..", "a/b", "/tmp/x"):
        with pytest.raises(ValueError, match="invalid run name"):
            validate_run_name(bad)


def test_verify_files_and_hash_tree(tmp_path):
    keep = tmp_path / "a.txt"
    keep.write_text("alpha")
    cache = tmp_path / "__pycache__"
    cache.mkdir()
    (cache / "ignored.pyc").write_bytes(b"pyc")
    (tmp_path / ".run.lock").write_bytes(b"")
    (tmp_path / ".DS_Store").write_bytes(b"")
    excluded = tmp_path / "skip"
    excluded.mkdir()
    (excluded / "b.txt").write_text("beta")
    digests = hash_tree([tmp_path], root=tmp_path, exclude_dir=excluded)
    assert list(digests) == ["a.txt"]
    verify_files(digests, root=tmp_path)
    keep.write_text("changed")
    with pytest.raises(ValueError, match="changed input"):
        verify_files(digests, root=tmp_path)


def test_protocol_round_trip_and_tamper_detection(tmp_path):
    digest = write_protocol(tmp_path, {"alpha": 1})
    assert digest == file_sha256(tmp_path / "protocol.json")
    assert load_verified_protocol(tmp_path) == {"alpha": 1}
    (tmp_path / "protocol.json").write_text('{"alpha": 2}\n')
    with pytest.raises(ValueError, match="protocol changed"):
        load_verified_protocol(tmp_path)


def test_snapshot_files_indexed_and_plain(tmp_path):
    src = tmp_path / "src.txt"
    src.write_text("hello")
    out_plain = tmp_path / "plain"
    out_idx = tmp_path / "idx"
    snapshot_files([src], out_plain)
    snapshot_files([src], out_idx, indexed=True)
    assert (out_plain / "src.txt").read_text() == "hello"
    assert (out_idx / "00_src.txt").read_text() == "hello"


def test_check_budget_limits(tmp_path):
    (tmp_path / "data.bin").write_bytes(b"12345")
    remaining, size = check_budget(tmp_path, time.monotonic(), max_seconds=10, max_bytes=10)
    assert remaining > 0
    assert size == 5
    with pytest.raises(ValueError, match="storage budget"):
        check_budget(tmp_path, time.monotonic(), max_seconds=10, max_bytes=4)
    with pytest.raises(ValueError, match="wall budget"):
        check_budget(tmp_path, time.monotonic() - 11, max_seconds=10, max_bytes=10)


def test_kerr_stylized_scene_fov_and_position():
    scene = kerr_stylized_scene(
        spin=0.9,
        inclination_deg=60.0,
        distance=4000.0,
        width=64,
        screen_half_width=35.0,
        supersample=7,
        jitter=True,
        r_out=30.0,
        emissivity_index=3.0,
        tolerance=1e-11,
    )
    assert scene["metric"] == {"kind": "kerr", "mass": 1.0, "spin": 0.9}
    assert np.allclose(scene["camera"]["position"], [-4000 * np.sin(np.pi / 3), 0.0, 2000.0])
    assert np.isclose(scene["camera"]["fov_deg"], 2 * np.rad2deg(np.arctan(35.0 / 4000.0)))
    assert scene["camera"]["width"] == scene["camera"]["height"] == 64
    assert scene["camera"]["supersample"] == scene["camera"]["supersample_max"] == 7
    assert scene["camera"]["jitter"] is True
    assert scene["disk"]["r_out"] == 30.0
    assert scene["disk"]["emissivity_index"] == 3.0
    assert scene["integrator"]["tol"] == 1e-11


def test_renderer_repo_path_env(monkeypatch, tmp_path):
    monkeypatch.delenv("NULLGEO_REPO", raising=False)
    assert renderer_repo_path() is None
    assert renderer_repo_path(tmp_path) == tmp_path
    monkeypatch.setenv("NULLGEO_REPO", str(tmp_path))
    assert renderer_repo_path() == tmp_path
