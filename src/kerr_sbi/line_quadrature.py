from pathlib import Path

import numpy as np

from kerr_sbi.line_spectrum import LineSpectrum, energy_edges, line_spectrum, solid_angle_weights
from kerr_sbi.transfer import Transfer, require


def primary_crossing_counts(transfer: Transfer, csv_path: Path) -> np.ndarray:
    camera = transfer.metadata["resolved_scene"]["camera"]
    require(
        camera["supersample"] == camera["supersample_max"] == 1,
        "primary image-order maps do not label every contributing subray",
    )
    counts = np.loadtxt(csv_path, delimiter=",", ndmin=2)
    require(
        counts.shape == (transfer.metadata["height"], transfer.metadata["width"]),
        "image-order map dimensions differ",
    )
    require(
        np.isfinite(counts).all()
        and np.all(counts >= 0)
        and np.all(counts < 2**63)
        and np.all(counts == np.floor(counts)),
        "invalid equatorial crossing count",
    )
    transfer.validate()
    return counts.ravel().astype(np.int64)


def crossing_spectra(transfer: Transfer, counts: np.ndarray, edges_keV: np.ndarray) -> dict:
    spectrum = line_spectrum(transfer, edges_keV)
    counts = np.asarray(counts)
    require(
        counts.shape == (len(transfer.samples),)
        and np.issubdtype(counts.dtype, np.integer)
        and np.all(counts >= 0),
        "one nonnegative integer crossing count per subray is required",
    )
    hit = transfer.samples["has_intersection"].astype(bool)
    energy = 6.4 * transfer.samples["g"]
    mass = transfer.intensity(3.0, 3.0) * solid_angle_weights(transfer)
    result = {}
    for label, selected in (
        ("direct", hit & (counts == 0)),
        ("higher_order", hit & (counts > 0)),
    ):
        result[label] = {
            "bin_flux": np.histogram(energy[selected], bins=edges_keV, weights=mass[selected])[0],
            "total_flux": float(mass[selected].sum()),
            "hits": int(selected.sum()),
        }
    result["all"] = spectrum
    return result


def rectangular_energy_cdf(
    edge: float, center: np.ndarray, half_x: np.ndarray, half_y: np.ndarray
) -> np.ndarray:
    center, half_x, half_y = np.broadcast_arrays(center, half_x, half_y)
    require(
        np.isfinite(center).all()
        and np.isfinite(half_x).all()
        and np.isfinite(half_y).all()
        and np.all(half_x >= 0)
        and np.all(half_y >= 0),
        "invalid affine cell energies",
    )
    a, b = np.maximum(half_x, half_y), np.minimum(half_x, half_y)
    z = edge - center
    result = (z > 0).astype(float)
    broad = a > 0
    result[broad] = np.clip(0.5 + z[broad] / (2 * a[broad]), 0, 1)
    sloped = b > 0
    lower = sloped & (z > -a - b) & (z < -a + b)
    upper = sloped & (z > a - b) & (z < a + b)
    result[lower] = (z[lower] + a[lower] + b[lower]) ** 2 / (8 * a[lower] * b[lower])
    result[upper] = 1 - (a[upper] + b[upper] - z[upper]) ** 2 / (8 * a[upper] * b[upper])
    return result


def minmod(first: np.ndarray, second: np.ndarray) -> np.ndarray:
    return np.where(first * second > 0, np.sign(first) * np.minimum(abs(first), abs(second)), 0)


def affine_cell_spectrum(
    transfer: Transfer,
    edges_keV: np.ndarray,
    rest_energy_keV: float = 6.4,
    emissivity_index: float = 3.0,
) -> tuple[LineSpectrum, dict]:
    point = line_spectrum(transfer, edges_keV, rest_energy_keV, emissivity_index)
    edges = energy_edges(edges_keV)
    camera = transfer.metadata["resolved_scene"]["camera"]
    n = camera["supersample"]
    require(
        n == camera["supersample_max"] and not camera["jitter"],
        "affine cells require a fixed regular grid",
    )
    transfer.validate()
    w, h = transfer.metadata["width"], transfer.metadata["height"]
    index = np.arange(len(transfer.samples)).reshape(h, w, n, n).transpose(0, 2, 1, 3)
    index = index.reshape(h * n, w * n)
    s = transfer.samples[index]
    hit = s["has_intersection"].astype(bool)
    energy = np.where(hit, rest_energy_keV * s["g"], 0.0)
    interior = hit.copy()
    for axis in (0, 1):
        for shift in (-1, 1):
            interior &= np.roll(hit, shift, axis=axis)
    interior[[0, -1], :] = False
    interior[:, [0, -1]] = False
    half_widths = []
    for axis in (0, 1):
        left = energy - np.roll(energy, 1, axis=axis)
        right = np.roll(energy, -1, axis=axis) - energy
        half_widths.append(np.where(interior, 0.5 * abs(minmod(left, right)), 0.0)[hit])
    a, b = half_widths
    centers = energy[hit]
    masses = (transfer.intensity(emissivity_index, 3.0) * solid_angle_weights(transfer))[index][hit]
    cumulative = np.array(
        [np.dot(masses, rectangular_energy_cdf(edge, centers, a, b)) for edge in edges]
    )
    cumulative[-1] += masses[(a == 0) & (b == 0) & (centers == edges[-1])].sum()
    bins = np.diff(cumulative)
    require(np.all(bins >= -1e-14 * point.total_flux), "nonmonotone cell integral")
    bins = np.maximum(bins, 0)
    variance = np.dot(masses, (centers - point.mean_energy_keV) ** 2 + (a * a + b * b) / 3)
    result = LineSpectrum(
        edges.copy(),
        bins,
        point.total_flux,
        float(cumulative[0]),
        float(max(0, point.total_flux - cumulative[-1])),
        point.mean_energy_keV,
        float(np.sqrt(variance / point.total_flux)),
        "photon",
    )
    eligible_mass = masses[interior[hit]].sum()
    return result, {
        "eligible_hit_count": int(interior.sum()),
        "eligible_flux_fraction": float(eligible_mass / point.total_flux),
        "fallback_flux_fraction": float(1 - eligible_mass / point.total_flux),
        "maximum_cell_energy_span_keV": float(2 * np.max(a + b)),
        "image_order_matched": False,
        "interpretation": "diagnostic constant photon density with minmod affine cell energy",
    }
