from dataclasses import dataclass
from typing import Literal

import numpy as np

from kerr_sbi.study import kerr_stylized_scene
from kerr_sbi.transfer import Transfer, require


@dataclass(frozen=True)
class LineSpectrum:
    edges_keV: np.ndarray
    bin_flux: np.ndarray
    total_flux: float
    below_flux: float
    above_flux: float
    mean_energy_keV: float
    energy_std_keV: float
    flux_kind: str

    @property
    def probability(self) -> np.ndarray:
        return self.bin_flux / self.total_flux

    @property
    def outside_fraction(self) -> float:
        return (self.below_flux + self.above_flux) / self.total_flux


def energy_edges(values: np.ndarray) -> np.ndarray:
    edges = np.asarray(values, dtype=np.float64)
    require(
        edges.ndim == 1
        and len(edges) >= 2
        and np.isfinite(edges).all()
        and np.all(edges >= 0)
        and np.all(np.diff(edges) > 0),
        "energy edges must be finite, nonnegative and strictly increasing",
    )
    return edges


def solid_angle_weights(transfer: Transfer) -> np.ndarray:
    camera = transfer.metadata["resolved_scene"]["camera"]
    width, height = transfer.metadata["width"], transfer.metadata["height"]
    half_u = np.tan(np.deg2rad(camera["fov_deg"]) / 2)
    half_v = half_u * height / width
    pixel_area = (2 * half_u / width) * (2 * half_v / height)
    samples = transfer.samples
    return (
        pixel_area
        * samples["weight"]
        / (1 + samples["screen_u"] ** 2 + samples["screen_v"] ** 2) ** 1.5
    )


def line_spectrum(
    transfer: Transfer,
    edges_keV: np.ndarray,
    rest_energy_keV: float = 6.4,
    emissivity_index: float = 3.0,
    flux_kind: Literal["photon", "energy"] = "photon",
) -> LineSpectrum:
    edges = energy_edges(edges_keV)
    require(
        np.isfinite([rest_energy_keV, emissivity_index]).all() and rest_energy_keV > 0,
        "invalid line emission parameters",
    )
    require(flux_kind in ("photon", "energy"), "unknown flux kind")
    diagnostics = transfer.diagnostics()
    for name in (
        "unfinished",
        "invalid_radius",
        "invalid_g",
        "missing_g_at_hit",
        "invalid_radiance",
    ):
        require(diagnostics[name] == 0, f"uncertified line transfer: {name}")
    hit = transfer.samples["has_intersection"].astype(bool)
    energies = rest_energy_keV * transfer.samples["g"][hit]
    masses = transfer.intensity(emissivity_index, 3.0)[hit] * solid_angle_weights(transfer)[hit]
    if flux_kind == "energy":
        masses = masses * energies
    require(np.isfinite(masses).all() and np.all(masses >= 0), "invalid spectral weights")
    total = float(masses.sum())
    require(np.isfinite(total) and total > 0, "zero or invalid line flux")
    bins = np.histogram(energies, bins=edges, weights=masses)[0]
    mean = float(np.dot(masses, energies) / total)
    variance = float(np.dot(masses, (energies - mean) ** 2) / total)
    return LineSpectrum(
        edges.copy(),
        bins,
        total,
        float(masses[energies < edges[0]].sum()),
        float(masses[energies > edges[-1]].sum()),
        mean,
        float(np.sqrt(variance)),
        flux_kind,
    )


def profile_distance(first: np.ndarray, second: np.ndarray, edges_keV: np.ndarray) -> dict:
    edges = energy_edges(edges_keV)
    p, q = np.asarray(first, dtype=float), np.asarray(second, dtype=float)
    require(p.shape == q.shape == (len(edges) - 1,), "profile/bin shape mismatch")
    require(
        np.isfinite(p).all()
        and np.isfinite(q).all()
        and np.all(p >= 0)
        and np.all(q >= 0)
        and p.sum() > 0
        and q.sum() > 0,
        "invalid comparison profiles",
    )
    p, q = p / p.sum(), q / q.sum()
    delta = p - q
    centers = 0.5 * (edges[:-1] + edges[1:])
    return {
        "total_variation": float(0.5 * np.abs(delta).sum()),
        "cdf_max": float(np.abs(np.cumsum(delta)).max()),
        "centroid_difference_keV": float(abs(np.dot(delta, centers))),
        "max_bin_probability_difference": float(np.abs(delta).max()),
    }


def compare_profiles(
    first: np.ndarray,
    second: np.ndarray,
    edges_keV: np.ndarray,
    gates: dict[str, float],
) -> dict:
    metrics = profile_distance(first, second, edges_keV)
    metrics["passed"] = all(metrics[name] <= limit for name, limit in gates.items())
    return metrics


def line_scene(
    settings: dict,
    spin: float,
    inclination: float,
    n: int,
    distance: float,
    jitter: bool = False,
    tight: bool = False,
) -> dict:
    return kerr_stylized_scene(
        spin=spin,
        inclination_deg=inclination,
        distance=distance,
        width=settings["width"],
        screen_half_width=settings["screen_half_width"],
        supersample=n,
        jitter=jitter,
        r_in=0.0,
        r_out=settings["r_out"],
        emissivity_index=settings["emissivity_index"],
        g_power=3.0,
        tolerance=settings["tight_tolerance"] if tight else settings["tolerance"],
        max_steps=settings["max_steps"],
    )
