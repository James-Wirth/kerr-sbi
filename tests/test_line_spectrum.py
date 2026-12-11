import numpy as np
import pytest
from test_transfer import fixture_transfer

from kerr_sbi.line_spectrum import line_spectrum, profile_distance, solid_angle_weights
from kerr_sbi.transfer import Transfer


def shifted_transfer(tmp_path):
    original = fixture_transfer(tmp_path)
    samples = original.samples.copy()
    samples["g"] = [0.5, 1, 1.5, 0.5, 1, 1.5]
    return Transfer(samples, original.metadata, original.scene)


def test_photon_and_energy_laws_and_solid_angle(tmp_path):
    transfer = shifted_transfer(tmp_path)
    edges = np.array([0.0, 0.75, 1.25, 2.0])
    photons = line_spectrum(transfer, edges, 1.0, 0.0)
    energy = line_spectrum(transfer, edges, 1.0, 0.0, "energy")
    scale = np.tan(np.deg2rad(22) / 2)
    expected = np.zeros(3)
    for j, sample in enumerate(transfer.samples):
        omega = (2 * scale / 3) ** 2 / (
            1 + sample["screen_u"] ** 2 + sample["screen_v"] ** 2
        ) ** 1.5
        expected[j % 3] += omega * sample["g"] ** 3
    np.testing.assert_allclose(photons.bin_flux, expected, rtol=1e-14)
    np.testing.assert_allclose(energy.bin_flux, expected * [0.5, 1, 1.5], rtol=1e-14)
    assert photons.mean_energy_keV == pytest.approx(energy.total_flux / photons.total_flux)


def test_outside_band_is_retained_and_rebinning_conserves_flux(tmp_path):
    transfer = shifted_transfer(tmp_path)
    full = line_spectrum(transfer, [0, 0.75, 1.25, 2], 1.0)
    cropped = line_spectrum(transfer, [0.75, 1.25], 1.0)
    assert cropped.total_flux == full.total_flux
    assert cropped.below_flux == pytest.approx(full.bin_flux[0])
    assert cropped.above_flux == pytest.approx(full.bin_flux[2])
    assert cropped.probability.sum() + cropped.outside_fraction == pytest.approx(1)
    fine = line_spectrum(transfer, np.linspace(0, 2, 17), 1.0)
    coarse = line_spectrum(transfer, np.linspace(0, 2, 9), 1.0)
    np.testing.assert_allclose(fine.bin_flux.reshape(-1, 2).sum(axis=1), coarse.bin_flux)


def test_misses_keep_original_weights(tmp_path):
    transfer = shifted_transfer(tmp_path)
    all_hits = line_spectrum(transfer, [0, 2], 1.0)
    removed = transfer.samples[0].copy()
    transfer.samples[0]["has_intersection"] = 0
    transfer.samples[0]["radius_valid"] = 0
    transfer.samples[0]["g_available"] = 0
    transfer.samples[0]["g_valid"] = 0
    transfer.samples[0]["radius"] = np.nan
    transfer.samples[0]["g"] = np.nan
    transfer.samples[0]["outcome"] = 0
    missing = line_spectrum(transfer, [0, 2], 1.0)
    assert missing.total_flux == pytest.approx(
        all_hits.total_flux - removed["g"] ** 3 * solid_angle_weights(transfer)[0]
    )


@pytest.mark.parametrize("field", ["finished", "g_available", "g_valid", "radius_valid"])
def test_incomplete_emission_refused(tmp_path, field):
    transfer = shifted_transfer(tmp_path)
    transfer.samples[field][0] = 0
    with pytest.raises(ValueError, match="uncertified"):
        line_spectrum(transfer, [0, 20])


@pytest.mark.parametrize("edges", [[1, 1], [2, 1], [-1, 1], [0, np.nan], [[0, 1]]])
def test_invalid_bins_refused(tmp_path, edges):
    with pytest.raises(ValueError, match="energy edges"):
        line_spectrum(shifted_transfer(tmp_path), edges)


def test_profile_distances_are_normalization_invariant():
    distance = profile_distance([1, 0], [0, 10], [0, 1, 2])
    assert distance["total_variation"] == 1
    assert distance["cdf_max"] == 1
    assert distance["centroid_difference_keV"] == 1
    assert profile_distance([1, 2], [10, 20], [0, 1, 2])["total_variation"] == 0
