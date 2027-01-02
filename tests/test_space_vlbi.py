from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

from kerr_sbi.space_vlbi import (
    build_space_vlbi_design,
    connected_components,
    load_eht_metadata,
    simulate_synthetic_visibilities,
    snr_summary,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
EHT_CSV = REPO_ROOT / "runs/transfer_pilot_20261003/observations.csv"


def test_load_eht_metadata_ignores_observed_values(tmp_path: Path) -> None:
    csv_path = tmp_path / "obs.csv"
    csv_path.write_text(
        "# header\n"
        "#time(UTC),T1,T2,U(lambda),V(lambda),Iamp(Jy),Iphase(d),Isigma(Jy)\n"
        "1.0,AA,LM,2.0e9,1.0e9,999.0,123.0,0.005\n"
        "1.0,AA,LM,9.0e9,0.0,888.0,-45.0,0.005\n"
        "1.0,AA,LM,0.05e9,0.0,777.0,10.0,0.005\n"
    )
    data = load_eht_metadata(csv_path, min_glambda=0.1, max_glambda=8.0)
    assert len(data.time_hours) == 1
    assert data.observed[0] == 0.0 + 0.0j
    assert data.sigma[0] == pytest.approx(0.005)


@pytest.mark.skipif(not EHT_CSV.is_file(), reason="requires archived EHT metadata CSV")
def test_exact_caps_row_counts_and_triangle_closure() -> None:
    ground = load_eht_metadata(EHT_CSV, min_glambda=0.1, max_glambda=8.0)
    assert len(ground.time_hours) == 6346

    expected_counts = {8: 6346, 15: 6514, 25: 6682, 35: 6850}
    designs = {}
    for cap, count in expected_counts.items():
        d = build_space_vlbi_design(ground, cap_glambda=cap, aa_s_sigma_mjy=3.0)
        assert len(d.data.time_hours) == count
        assert np.all(d.radii_glambda <= cap + 1e-12)
        designs[cap] = d

    # Nested prefix identity
    np.testing.assert_array_equal(designs[15].data.uv[:6346], designs[8].data.uv)
    np.testing.assert_array_equal(designs[25].data.uv[:6514], designs[15].data.uv)
    np.testing.assert_array_equal(designs[35].data.uv[:6682], designs[25].data.uv)

    # Exact triangle closure and added band radius ranges
    d35 = designs[35]
    added_idx = np.flatnonzero(d35.is_added)
    assert len(added_idx) == 504
    for i in range(0, len(added_idx), 2):
        ia, il = added_idx[i], added_idx[i + 1]
        assert tuple(d35.data.stations[ia]) == ("AA", "S")
        assert tuple(d35.data.stations[il]) == ("LM", "S")
        assert d35.data.time_hours[ia] == d35.data.time_hours[il]
        assert d35.data.sigma[ia] == pytest.approx(3e-3)
        assert d35.data.sigma[il] == pytest.approx(12e-3)
        # Check closure against ground AA-LM at same time
        t = d35.data.time_hours[ia]
        g_mask = (
            (ground.time_hours == t)
            & (
                ((ground.stations[:, 0] == "AA") & (ground.stations[:, 1] == "LM"))
                | ((ground.stations[:, 0] == "LM") & (ground.stations[:, 1] == "AA"))
            )
        )
        assert g_mask.sum() >= 1
        g_idx = int(np.flatnonzero(g_mask)[0])
        b_ground = ground.uv[g_idx] * (1.0 if ground.stations[g_idx, 0] == "AA" else -1.0)
        np.testing.assert_allclose(d35.data.uv[ia] - d35.data.uv[il], b_ground, atol=1e-3)

    # Band ranges match design doc (~10.19-15, 20.20-25, 30.21-35 Gλ)
    for band, lo_exp in ((15, 10.19), (25, 20.19), (35, 30.20)):
        r_band = d35.radii_glambda[d35.is_added & (d35.band_glambda == band)]
        assert r_band.min() > lo_exp
        assert r_band.max() == pytest.approx(float(band), abs=1e-12)


@pytest.mark.skipif(not EHT_CSV.is_file(), reason="requires archived EHT metadata CSV")
def test_controls_equal_count_lone_link_and_rotation() -> None:
    ground = load_eht_metadata(EHT_CSV, min_glambda=0.1, max_glambda=8.0)
    for cap in (15, 25, 35):
        eq = build_space_vlbi_design(ground, cap_glambda=cap, equal_count=True)
        assert len(eq.data.time_hours) == 6346 + 168
        assert np.all(eq.radii_glambda <= cap + 1e-12)

    lone = build_space_vlbi_design(ground, cap_glambda=25, include_lm_s=False)
    assert len(lone.data.time_hours) == 6346 + 168
    assert not np.any(lone.data.stations[lone.is_added, 0] == "LM")

    base = build_space_vlbi_design(ground, cap_glambda=15)
    rot = build_space_vlbi_design(ground, cap_glambda=15, angle_offset_rad=math.pi / 14.0)
    assert not np.allclose(base.data.uv[base.is_added], rot.data.uv[rot.is_added])


def test_connected_components_and_deterministic_coupled_noise() -> None:
    stations = np.array([["AA", "LM"], ["LM", "S"], ["PV", "SM"]])
    comps = connected_components(stations)
    assert comps == [["AA", "LM", "S"], ["PV", "SM"]]

    # Build a tiny nested pair of designs and verify exact noise coupling & variance
    if not EHT_CSV.is_file():
        pytest.skip("requires archived EHT metadata CSV")
    ground = load_eht_metadata(EHT_CSV, min_glambda=0.1, max_glambda=8.0)
    d8 = build_space_vlbi_design(ground, cap_glambda=8)
    d15 = build_space_vlbi_design(ground, cap_glambda=15)

    v8 = np.zeros(len(d8.data.sigma), dtype=np.complex128)
    v15 = np.zeros(len(d15.data.sigma), dtype=np.complex128)
    y8, _ = simulate_synthetic_visibilities(d8, v8, gain_seed=11, noise_seed=22)
    y15, _ = simulate_synthetic_visibilities(d15, v15, gain_seed=11, noise_seed=22)
    # Exact noise coupling on shared rows and no SNR censoring of zero-signal rows
    np.testing.assert_array_equal(y8, y15[: len(y8)])
    assert np.all(np.isfinite(y15))

    # Empirical per-component variance matches sigma^2
    norm_r = y15.real / d15.data.sigma
    norm_i = y15.imag / d15.data.sigma
    assert 0.92 < float(np.var(norm_r)) < 1.08
    assert 0.92 < float(np.var(norm_i)) < 1.08

    # SNR summary reports only added rows
    summary = snr_summary(d15, np.full(len(d15.data.sigma), 0.03 + 0j))
    assert summary["added_rows"] == 168
    assert set(summary["by_band_link"].keys()) == {"15Gl_AA-S", "15Gl_LM-S"}
    assert summary["by_band_link"]["15Gl_AA-S"]["full"]["median"] == pytest.approx(10.0)
    assert summary["by_band_link"]["15Gl_LM-S"]["full"]["median"] == pytest.approx(2.5)
