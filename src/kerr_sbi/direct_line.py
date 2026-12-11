from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np

from kerr_sbi.line_quadrature import minmod, primary_crossing_counts, rectangular_energy_cdf
from kerr_sbi.line_spectrum import LineSpectrum, energy_edges, line_spectrum, solid_angle_weights
from kerr_sbi.transfer import Transfer, require


@dataclass(frozen=True)
class OrderedTransfer:
    transfer: Transfer
    prior_crossings: np.ndarray

    def validate(self) -> None:
        self.transfer.validate()
        camera = self.transfer.metadata["resolved_scene"]["camera"]
        require(
            camera["supersample"] == camera["supersample_max"] == 1,
            "ordered maps require exactly one contributing ray per pixel",
        )
        counts = self.prior_crossings
        require(
            counts.shape == (len(self.transfer.samples),)
            and np.issubdtype(counts.dtype, np.integer)
            and np.all(counts >= 0),
            "invalid per-ray prior crossing counts",
        )

    @classmethod
    def load(cls, directory: Path, redshift_atol: float = 1e-10) -> "OrderedTransfer":
        transfer = Transfer.load(directory / "transfer")
        counts = primary_crossing_counts(transfer, directory / "order.csv")
        g = np.loadtxt(directory / "redshift.csv", delimiter=",", ndmin=2)
        require(
            g.shape == (transfer.metadata["height"], transfer.metadata["width"]),
            "redshift map dimensions differ",
        )
        require(
            np.allclose(
                g.ravel(), transfer.samples["g"], rtol=0, atol=redshift_atol, equal_nan=True
            ),
            "redshift map and transfer rays differ",
        )
        result = cls(transfer, counts)
        result.validate()
        return result


def ordered_line_spectrum(
    ordered: OrderedTransfer,
    edges_keV: np.ndarray,
    method: Literal["point", "cell"] = "cell",
    image_order: Literal["direct", "all"] = "direct",
    rest_energy_keV: float = 6.4,
    emissivity_index: float = 3.0,
) -> tuple[LineSpectrum, dict]:
    ordered.validate()
    require(method in ("point", "cell"), "unsupported ordered quadrature")
    require(image_order in ("direct", "all"), "unsupported image selection")
    transfer, counts = ordered.transfer, ordered.prior_crossings
    all_point = line_spectrum(transfer, edges_keV, rest_energy_keV, emissivity_index)
    edges = energy_edges(edges_keV)
    s = transfer.samples
    hit = s["has_intersection"].astype(bool)
    direct = hit & (counts == 0)
    selected = direct if image_order == "direct" else hit
    masses = transfer.intensity(emissivity_index, 3) * solid_angle_weights(transfer)
    total = float(masses[selected].sum())
    require(total > 0, "zero selected line flux")
    w, h = transfer.metadata["width"], transfer.metadata["height"]
    energy = np.where(hit, rest_energy_keV * s["g"], 0).reshape(h, w)
    eligible = selected.reshape(h, w).copy()
    order_grid = counts.reshape(h, w)
    for axis in (0, 1):
        for shift in (-1, 1):
            eligible &= np.roll(selected.reshape(h, w), shift, axis=axis)
            eligible &= order_grid == np.roll(order_grid, shift, axis=axis)
    eligible[[0, -1], :] = False
    eligible[:, [0, -1]] = False
    if method == "point":
        eligible[:] = False
    slopes = []
    for axis in (0, 1):
        before = energy - np.roll(energy, 1, axis=axis)
        after = np.roll(energy, -1, axis=axis) - energy
        slopes.append(np.where(eligible, minmod(before, after), 0).ravel()[selected])
    row_slope, column_slope = slopes
    centers = energy.ravel()[selected].copy()
    centers += row_slope * (0.5 - s["offset_y"][selected])
    centers += column_slope * (0.5 - s["offset_x"][selected])
    half_row, half_column = abs(row_slope) / 2, abs(column_slope) / 2
    require(np.all(centers - half_row - half_column > 0), "nonpositive reconstructed energy")
    mass = masses[selected]
    if method == "point":
        bins = np.histogram(centers, bins=edges, weights=mass)[0]
        below = float(mass[centers < edges[0]].sum())
        above = float(mass[centers > edges[-1]].sum())
    else:
        cumulative = np.array(
            [
                np.dot(mass, rectangular_energy_cdf(edge, centers, half_row, half_column))
                for edge in edges
            ]
        )
        delta = (half_row == 0) & (half_column == 0)
        cumulative[-1] += mass[delta & (centers == edges[-1])].sum()
        bins = np.diff(cumulative)
        require(np.all(bins >= -1e-14 * total), "nonmonotone ordered cell integral")
        bins = np.maximum(bins, 0)
        below, above = float(cumulative[0]), float(max(0, total - cumulative[-1]))
    mean = float(mass @ centers / total)
    variance = mass @ ((centers - mean) ** 2 + (half_row**2 + half_column**2) / 3) / total
    spectrum = LineSpectrum(
        edges.copy(), bins, total, below, above, mean, float(np.sqrt(variance)), "photon"
    )
    diagnostics = {
        "method": method,
        "image_order": image_order,
        "selected_hits": int(selected.sum()),
        "direct_hits": int(direct.sum()),
        "higher_order_hits": int((hit & ~direct).sum()),
        "higher_order_flux_fraction": float(masses[hit & ~direct].sum() / all_point.total_flux),
        "eligible_flux_fraction": float(masses[eligible.ravel()].sum() / total),
        "mean_shift_from_point_keV": float(mean - mass @ energy.ravel()[selected] / total),
        "maximum_cell_energy_span_keV": float(2 * np.max(half_row + half_column)),
        "sampling_pattern": "uniform subpixel shift"
        if transfer.metadata["resolved_scene"]["camera"]["jitter"]
        else "cell centers",
    }
    return spectrum, diagnostics


def expanded_grid_comparison(
    supersampled: Transfer, expanded: Transfer, g_atol: float = 1e-10, radius_atol: float = 1e-6
) -> dict:
    supersampled.validate()
    expanded.validate()
    old = supersampled.metadata["resolved_scene"]["camera"]
    new = expanded.metadata["resolved_scene"]["camera"]
    n = old["supersample"]
    require(n == old["supersample_max"] and not old["jitter"], "bridge requires fixed regular grid")
    require(
        new["supersample"] == new["supersample_max"] == 1 and not new["jitter"],
        "bridge destination must use regular one-ray pixels",
    )
    require(
        new["width"] == old["width"] * n and new["height"] == old["height"] * n,
        "expanded grid dimensions differ",
    )
    a = supersampled.samples.reshape(old["height"], old["width"], n, n)
    a = a.transpose(0, 2, 1, 3).reshape(-1)
    b = expanded.samples
    result = {}
    for name in ("screen_u", "screen_v"):
        result[name + "_max_difference"] = float(np.max(abs(a[name] - b[name])))
    result["hit_differences"] = int(np.sum(a["has_intersection"] != b["has_intersection"]))
    result["outcome_differences"] = int(np.sum(a["outcome"] != b["outcome"]))
    both = (a["has_intersection"] == 1) & (b["has_intersection"] == 1)
    for name in ("g", "radius"):
        result[name + "_max_difference"] = float(np.max(abs(a[name][both] - b[name][both])))
    result["passed"] = (
        result["screen_u_max_difference"] <= 1e-15
        and result["screen_v_max_difference"] <= 1e-15
        and result["hit_differences"] == result["outcome_differences"] == 0
        and result["g_max_difference"] <= g_atol
        and result["radius_max_difference"] <= radius_atol
    )
    return result
