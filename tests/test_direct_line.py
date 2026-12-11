from copy import deepcopy

import numpy as np
import pytest
from test_transfer import fixture_transfer

from kerr_sbi.direct_line import OrderedTransfer, expanded_grid_comparison, ordered_line_spectrum
from kerr_sbi.line_spectrum import line_spectrum, solid_angle_weights
from kerr_sbi.transfer import Transfer


def expanded_fixture(tmp_path, shifted=False):
    old = fixture_transfer(tmp_path, n=3, nmax=3)
    s = old.samples.reshape(2, 3, 3, 3).transpose(0, 2, 1, 3).reshape(-1).copy()
    s["pixel_index"] = np.arange(len(s))
    s["sample_index"] = 0
    s["offset_x"], s["offset_y"] = 0.5, 1 / 3 if shifted else 0.5
    s["weight"] = s["render_weight"] = 1
    metadata = deepcopy(old.metadata)
    metadata["width"], metadata["height"] = 9, 6
    camera = metadata["resolved_scene"]["camera"]
    camera.update(width=9, height=6, supersample=1, supersample_max=1, jitter=shifted)
    scale = np.tan(np.deg2rad(camera["fov_deg"]) / 2)
    s["screen_u"] = (2 * (s["pixel_index"] % 9 + s["offset_x"]) / 9 - 1) * scale
    s["screen_v"] = (1 - 2 * (s["pixel_index"] // 9 + s["offset_y"]) / 6) * scale * 6 / 9
    result = Transfer(s, metadata, deepcopy(metadata["resolved_scene"]))
    result.validate()
    return old, result


def test_expanded_grid_preserves_ray_measure(tmp_path):
    old, enlarged = expanded_fixture(tmp_path)
    comparison = expanded_grid_comparison(old, enlarged)
    assert comparison["passed"]
    np.testing.assert_allclose(
        line_spectrum(old, [0, 10]).bin_flux, line_spectrum(enlarged, [0, 10]).bin_flux, rtol=1e-14
    )
    enlarged.samples["g"][10] += 1e-5
    assert not expanded_grid_comparison(old, enlarged)["passed"]


def test_direct_selection_retains_original_measure(tmp_path):
    _, transfer = expanded_fixture(tmp_path)
    counts = np.zeros(len(transfer.samples), dtype=int)
    counts[22] = 1
    ordered = OrderedTransfer(transfer, counts)
    direct, diagnostics = ordered_line_spectrum(ordered, [0, 10])
    all_orders, _ = ordered_line_spectrum(ordered, [0, 10], image_order="all")
    excluded = transfer.intensity(3, 3)[22] * solid_angle_weights(transfer)[22]
    assert direct.total_flux == pytest.approx(all_orders.total_flux - excluded)
    assert direct.bin_flux.sum() == pytest.approx(direct.total_flux)
    assert diagnostics["higher_order_hits"] == 1
    assert diagnostics["eligible_flux_fraction"] < 28 / 54


@pytest.mark.parametrize("shifted", [False, True])
def test_shifted_cells_integrate_same_affine_field(tmp_path, shifted):
    _, transfer = expanded_fixture(tmp_path, shifted)
    s = transfer.samples
    s["g"] = 1 + s["screen_v"]
    ordered = OrderedTransfer(transfer, np.zeros(len(s), dtype=int))
    edges = np.linspace(4, 9, 201)
    cell, diagnostics = ordered_line_spectrum(ordered, edges)
    mass = transfer.intensity(3, 3) * solid_angle_weights(transfer)
    step = 2 * np.tan(np.deg2rad(22) / 2) / 9
    expected, first_moment = np.zeros(len(edges) - 1), 0.0
    for sample, weight in zip(s, mass, strict=True):
        row, col = divmod(int(sample["pixel_index"]), 9)
        energy = 6.4 * sample["g"]
        if 0 < row < 5 and 0 < col < 8:
            energy -= 6.4 * step * (0.5 - sample["offset_y"])
            lo, hi = energy - 3.2 * step, energy + 3.2 * step
            fraction = np.maximum(0, np.minimum(edges[1:], hi) - np.maximum(edges[:-1], lo)) / (
                hi - lo
            )
            expected += weight * fraction
        else:
            expected += np.histogram([energy], bins=edges, weights=[weight])[0]
        first_moment += weight * energy
    np.testing.assert_allclose(cell.bin_flux, expected, rtol=1e-11, atol=1e-16)
    assert cell.mean_energy_keV == pytest.approx(first_moment / mass.sum(), abs=1e-13)
    assert (
        diagnostics["mean_shift_from_point_keV"] < 0
        if shifted
        else abs(diagnostics["mean_shift_from_point_keV"]) < 1e-13
    )


def test_reconstruction_does_not_cross_order_boundary(tmp_path):
    _, transfer = expanded_fixture(tmp_path)
    s = transfer.samples
    s["g"] = 1 + s["screen_u"]
    counts = np.zeros(len(s), dtype=int)
    counts[22] = 1
    s["g"][22] = 100
    direct, _ = ordered_line_spectrum(OrderedTransfer(transfer, counts), [0, 5, 7, 10])
    s["g"][22] = 0.001
    changed, _ = ordered_line_spectrum(OrderedTransfer(transfer, counts), [0, 5, 7, 10])
    np.testing.assert_array_equal(direct.bin_flux, changed.bin_flux)
    assert direct.total_flux == changed.total_flux


@pytest.mark.parametrize("method", ["point", "cell"])
def test_bin_endpoints_and_outside_flux(tmp_path, method):
    _, transfer = expanded_fixture(tmp_path)
    ordered = OrderedTransfer(transfer, np.zeros(len(transfer.samples), dtype=int))
    for edges in ([0, 6.4], [6.4, 8], [0, 6.4, 8], [0, 5], [7, 8]):
        actual, _ = ordered_line_spectrum(ordered, edges, method=method)
        expected = line_spectrum(transfer, edges)
        np.testing.assert_allclose(actual.bin_flux, expected.bin_flux, atol=1e-15)
        assert actual.outside_fraction == pytest.approx(expected.outside_fraction)


def test_unfinished_rays_and_missing_order_refused(tmp_path):
    _, transfer = expanded_fixture(tmp_path)
    ordered = OrderedTransfer(transfer, np.zeros(len(transfer.samples), dtype=int))
    transfer.samples["finished"][0] = 0
    transfer.samples["outcome"][0] = 4
    transfer.samples["has_intersection"][0] = 0
    with pytest.raises(ValueError):
        ordered_line_spectrum(ordered, [0, 10])
    with pytest.raises(ValueError):
        ordered_line_spectrum(OrderedTransfer(transfer, np.array([-1])), [0, 10])


def test_supersampled_maps_refused(tmp_path):
    transfer = fixture_transfer(tmp_path, n=3, nmax=3)
    with pytest.raises(ValueError, match="exactly one"):
        ordered_line_spectrum(
            OrderedTransfer(transfer, np.zeros(len(transfer.samples), dtype=int)), [0, 10]
        )


def test_map_loader_rejects_misaligned_redshifts(tmp_path):
    directory = tmp_path / "transfer"
    directory.mkdir()
    transfer = fixture_transfer(directory)
    np.savetxt(tmp_path / "order.csv", np.zeros((2, 3)), delimiter=",")
    np.savetxt(tmp_path / "redshift.csv", transfer.samples["g"].reshape(2, 3), delimiter=",")
    ordered = OrderedTransfer.load(tmp_path)
    assert np.all(ordered.prior_crossings == 0)
    np.savetxt(tmp_path / "redshift.csv", np.full((2, 3), 2.0), delimiter=",")
    with pytest.raises(ValueError, match="transfer rays differ"):
        OrderedTransfer.load(tmp_path)
