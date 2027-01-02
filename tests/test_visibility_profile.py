from __future__ import annotations

import numpy as np
import pytest

from kerr_sbi.visibility import VisibilityData, translation_phase
from kerr_sbi.visibility_profile import (
    apply_saved_gains,
    fit_penalized_gains_connected,
    profile_source_and_gains,
    residual_interference_decomposition,
)


def _toy_disconnected_data() -> VisibilityData:
    # Two disconnected components in the same 300 s bin: {AA, LM, S} and {PV, SM}
    stations = np.array(
        [
            ["AA", "LM"],
            ["AA", "S"],
            ["LM", "S"],
            ["PV", "SM"],
            ["AA", "LM"],
            ["AA", "S"],
            ["LM", "S"],
            ["PV", "SM"],
        ]
    )
    times = np.array([1.0, 1.0, 1.0, 1.0, 1.01, 1.01, 1.01, 1.01])
    uv = np.array(
        [
            [2e9, 1e9],
            [15e9, 4e9],
            [13e9, 3e9],
            [4e9, -2e9],
            [2.1e9, 1.2e9],
            [15.2e9, 4.1e9],
            [13.1e9, 2.9e9],
            [4.2e9, -1.9e9],
        ]
    )
    sigma = np.full(len(times), 0.01)
    return VisibilityData(
        time_hours=times,
        stations=stations,
        uv=uv,
        observed=np.zeros(len(times), dtype=np.complex128),
        sigma=sigma,
        header="toy",
    )


def test_disconnected_phase_gauges_and_known_gains() -> None:
    data = _toy_disconnected_data()
    rng = np.random.default_rng(7)
    cand = rng.normal(size=len(data.sigma)) + 1j * rng.normal(size=len(data.sigma))

    # Apply known pure phases on each component: PV-SM has an independent phase gauge
    true_phases = {"AA": 0.0, "LM": 0.7, "S": -1.1, "PV": 0.0, "SM": 1.3}
    true_amps = {"AA": 1.04, "LM": 0.96, "S": 1.02, "PV": 0.98, "SM": 1.03}
    target = np.empty_like(cand)
    for i, (p, q) in enumerate(data.stations):
        gp = true_amps[p] * np.exp(1j * true_phases[p])
        gq = true_amps[q] * np.exp(1j * true_phases[q])
        target[i] = gp * gq.conj() * cand[i]

    # Unpenalized fit recovers exact zero data distance
    pred, info = fit_penalized_gains_connected(
        target, cand, data, log_amp_sigma=None, phase_only=False
    )
    assert info["all_optimizers_succeeded"]
    assert info["data_distance"] == pytest.approx(0.0, abs=1e-7)
    assert len(info["groups"][0]["components"]) == 2
    np.testing.assert_allclose(apply_saved_gains(cand, data, info), pred, atol=1e-12)

    # Exact self-distance is zero under penalized gains
    _, self_info = fit_penalized_gains_connected(cand, cand, data, log_amp_sigma=0.1)
    assert self_info["total_distance"] == pytest.approx(0.0, abs=1e-12)


def test_interference_decomposition_exact_identity() -> None:
    rng = np.random.default_rng(42)
    sigma = np.full(10, 0.02)
    t0 = rng.normal(size=10) + 1j * rng.normal(size=10)
    t1 = 0.2 * (rng.normal(size=10) + 1j * rng.normal(size=10))
    c0 = t0 + 0.05 * (rng.normal(size=10) + 1j * rng.normal(size=10))
    c1 = t1 - 0.04 * (rng.normal(size=10) + 1j * rng.normal(size=10))

    decomp = residual_interference_decomposition(
        {"n=0": t0, "n=1": t1}, {"n=0": c0, "n=1": c1}, sigma, prior_distance=0.5
    )
    assert decomp["reconstructed_data_sq"] == pytest.approx(decomp["direct_data_sq"], rel=1e-12)
    assert decomp["total_sq"] == pytest.approx(decomp["direct_data_sq"] + 0.25, rel=1e-12)


def test_profile_source_and_gains_recovers_analytic_toy_shift_and_flux() -> None:
    data = _toy_disconnected_data()
    # Analytic circular Gaussian visibility model with scale, offset, and flux
    r2 = np.sum((data.uv / 1e9) ** 2, axis=1)

    def predict_unit(scale: float, angle_deg: float, dx: float, dy: float) -> np.ndarray:
        return np.exp(-0.002 * (scale**2) * r2) * translation_phase(data.uv, (dx, dy))

    target = 0.75 * predict_unit(1.04, 0.0, 2.0, -1.5)
    res = profile_source_and_gains(
        target,
        predict_unit,
        data,
        mode="source_only",
        angle_starts=2,
        scale_starts=2,
        best_distinct_starts=1,
    )
    assert res["best"]["distance"] < 1e-4
    assert res["best"]["params"]["scale"] == pytest.approx(1.04, abs=1e-3)
    assert res["best"]["params"]["dx_uas"] == pytest.approx(2.0, abs=1e-3)
    assert res["best"]["params"]["dy_uas"] == pytest.approx(-1.5, abs=1e-3)
    assert res["best"]["params"]["flux_jy"] == pytest.approx(0.75, abs=1e-3)
