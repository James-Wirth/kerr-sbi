from dataclasses import replace

import numpy as np
import pytest
from test_transfer import fixture_transfer

from kerr_sbi.line_quadrature import (
    affine_cell_spectrum,
    crossing_spectra,
    primary_crossing_counts,
    rectangular_energy_cdf,
)
from kerr_sbi.line_spectrum import line_spectrum, solid_angle_weights


def test_rectangular_affine_energy_distribution():
    actual = [
        rectangular_energy_cdf(e, np.array([0.0]), np.array([1.0]), np.array([1.0]))[0]
        for e in [-3, -2, -1, 0, 1, 2, 3]
    ]
    np.testing.assert_allclose(actual, [0, 0, 0.125, 0.5, 0.875, 1, 1])
    for x, y in [(2.0, 0.0), (0.0, 2.0)]:
        actual = [
            rectangular_energy_cdf(e, np.array([0.0]), np.array([x]), np.array([y]))[0]
            for e in [-2, -1, 0, 1, 2]
        ]
        np.testing.assert_allclose(actual, [0, 0.25, 0.5, 0.75, 1])
    assert rectangular_energy_cdf(0, np.array([0.0]), np.array([0.0]), np.array([0.0])) == 0


def test_cells_conserve_photons_and_first_moment(tmp_path):
    transfer = fixture_transfer(tmp_path, n=3, nmax=3)
    transfer = replace(transfer, samples=transfer.samples.copy())
    s = transfer.samples
    s["g"] = 1 + s["screen_u"] + 0.2 * s["screen_v"]
    edges = np.linspace(0, 10, 201)
    point = line_spectrum(transfer, edges)
    cell, diagnostics = affine_cell_spectrum(transfer, edges)
    assert cell.total_flux == point.total_flux
    assert cell.mean_energy_keV == point.mean_energy_keV
    assert cell.energy_std_keV > point.energy_std_keV
    assert cell.probability.sum() == pytest.approx(1, abs=1e-14)
    assert diagnostics["eligible_hit_count"] == (9 - 2) * (6 - 2)
    cropped, _ = affine_cell_spectrum(transfer, [6, 6.4, 6.8])
    assert cropped.total_flux == cell.total_flux
    assert cropped.outside_fraction + cropped.probability.sum() == pytest.approx(1)


def test_affine_grid_matches_independent_interval_integration(tmp_path):
    original = fixture_transfer(tmp_path, n=3, nmax=3)
    transfer = replace(original, samples=original.samples.copy())
    s = transfer.samples
    s["g"] = 1 + s["screen_u"]
    edges = np.linspace(4, 9, 101)
    cell, _ = affine_cell_spectrum(transfer, edges)
    mass = transfer.intensity(3, 3) * solid_angle_weights(transfer)
    step = 2 * np.tan(np.deg2rad(22) / 2) / 9
    expected = np.zeros(100)
    for sample, weight in zip(s, mass, strict=True):
        u, v = sample["screen_u"], sample["screen_v"]
        interior = (
            s["screen_u"].min() + step / 2 < u < s["screen_u"].max() - step / 2
            and s["screen_v"].min() + step / 2 < v < s["screen_v"].max() - step / 2
        )
        center = 6.4 * sample["g"]
        if interior:
            lo, hi = center - 3.2 * step, center + 3.2 * step
            overlap = np.maximum(0, np.minimum(edges[1:], hi) - np.maximum(edges[:-1], lo))
            expected += weight * overlap / (hi - lo)
        else:
            expected += np.histogram([center], bins=edges, weights=[weight])[0]
    np.testing.assert_allclose(cell.bin_flux, expected, atol=1e-16, rtol=1e-11)


def test_miss_cells_keep_full_domain_measure(tmp_path):
    original = fixture_transfer(tmp_path, n=3, nmax=3)
    transfer = replace(original, samples=original.samples.copy())
    s = transfer.samples
    for field in ("has_intersection", "radius_valid", "g_available", "g_valid", "outcome"):
        s[field][16] = 0
    s["radius"][16] = s["g"][16] = np.nan
    cell, diagnostics = affine_cell_spectrum(transfer, [0, 10])
    point = line_spectrum(transfer, [0, 10])
    assert cell.total_flux == point.total_flux
    assert diagnostics["eligible_hit_count"] == 28 - 5


def test_constant_cells_preserve_histogram_edge_convention(tmp_path):
    transfer = fixture_transfer(tmp_path, n=3, nmax=3)
    for edges in ([0, 6.4], [6.4, 8], [0, 6.4, 8]):
        cell, _ = affine_cell_spectrum(transfer, edges)
        point = line_spectrum(transfer, edges)
        np.testing.assert_allclose(cell.bin_flux, point.bin_flux, atol=1e-15)
        assert cell.outside_fraction == pytest.approx(point.outside_fraction, abs=1e-15)


@pytest.mark.parametrize("kwargs", [dict(n=3, nmax=3, jitter=True), dict(n=1, nmax=3)])
def test_unsupported_cell_grids_refused(tmp_path, kwargs):
    with pytest.raises(ValueError, match="fixed regular grid"):
        affine_cell_spectrum(fixture_transfer(tmp_path, **kwargs), [0, 10])


def test_primary_map_and_crossing_partition(tmp_path):
    transfer = fixture_transfer(tmp_path)
    path = tmp_path / "counts.csv"
    np.savetxt(path, [[0, 1, 2], [0, 0, 3]], delimiter=",")
    counts = primary_crossing_counts(transfer, path)
    parts = crossing_spectra(transfer, counts, [0, 10])
    assert parts["direct"]["hits"] == parts["higher_order"]["hits"] == 3
    assert parts["direct"]["total_flux"] < parts["all"].total_flux
    np.testing.assert_allclose(
        parts["direct"]["bin_flux"] + parts["higher_order"]["bin_flux"], parts["all"].bin_flux
    )
    np.savetxt(path, [[0, 0.5, 2], [0, 0, 3]], delimiter=",")
    with pytest.raises(ValueError, match="invalid equatorial"):
        primary_crossing_counts(transfer, path)


def test_primary_map_cannot_be_broadcast_to_subrays(tmp_path):
    transfer = fixture_transfer(tmp_path, n=3, nmax=3)
    with pytest.raises(ValueError, match="do not label every"):
        primary_crossing_counts(transfer, tmp_path / "absent.csv")
