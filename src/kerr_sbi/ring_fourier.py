from __future__ import annotations

from math import factorial
from typing import Literal

import numpy as np

from kerr_sbi.direct_line import OrderedTransfer
from kerr_sbi.transfer import require
from kerr_sbi.visibility import image_frequencies, translation_phase

OrderSelection = Literal["all", "n=0", "n>=1", "n=1", "all_except_n1"]
ATOMIC_ORDERS = ("n=0", "n=1", "n>=2")
SELECTION_TO_ATOMS: dict[str, tuple[str, ...]] = {
    "all": ("n=0", "n=1", "n>=2"),
    "n=0": ("n=0",),
    "n>=1": ("n=1", "n>=2"),
    "n=1": ("n=1",),
    "all_except_n1": ("n=0", "n>=2"),
}


def order_selection_mask(
    ordered: OrderedTransfer,
    selection: OrderSelection,
) -> np.ndarray:
    """Return a boolean mask selecting valid emitting hits for an image-order partition."""
    ordered.validate()
    if selection not in SELECTION_TO_ATOMS:
        raise ValueError(f"unsupported order selection: {selection}")
    s = ordered.transfer.samples
    hit = s["has_intersection"].astype(bool)
    counts = ordered.prior_crossings
    if selection == "all":
        return hit
    if selection == "n=0":
        return hit & (counts == 0)
    if selection == "n>=1":
        return hit & (counts >= 1)
    if selection == "n=1":
        return hit & (counts == 1)
    return hit & (counts != 1)


def direct_order_visibility(
    ordered: OrderedTransfer,
    uv: np.ndarray,
    fov_uas: float,
    selection: OrderSelection = "all",
    flux_jy: float = 0.6,
    angle_deg: float = 0.0,
    offset_uas: tuple[float, float] = (0.0, 0.0),
    emissivity_index: float | None = None,
    g_power: float | None = None,
    renormalize_component: bool = False,
    baseline_batch: int = 128,
) -> np.ndarray:
    """Exact complex128 direct subray quadrature for one image-order selection."""
    ordered.validate()
    s = ordered.transfer.samples
    require(np.all(s["finished"]), "unfinished rays; visibility is not certified")
    require(np.isfinite(fov_uas) and fov_uas > 0, "positive finite fov_uas required")
    require(np.isfinite(flux_jy) and flux_jy > 0, "positive finite flux_jy required")

    values = ordered.transfer.emission_values(None, emissivity_index, g_power)
    all_mass = values * s["weight"]
    total_mass = float(all_mass.sum())
    require(np.isfinite(total_mass) and total_mass > 0, "nonzero whole-scene flux required")

    mask = order_selection_mask(ordered, selection) & (all_mass > 0)
    uv_arr = np.asarray(uv, dtype=np.float64)
    if not np.any(mask):
        if renormalize_component:
            raise ValueError(f"cannot renormalize empty order selection {selection!r}")
        return np.zeros(len(uv_arr), dtype=np.complex128)

    comp_mass = all_mass[mask]
    denom = float(comp_mass.sum()) if renormalize_component else total_mass
    weights = comp_mass * (flux_jy / denom)

    fov_deg = ordered.transfer.metadata["resolved_scene"]["camera"]["fov_deg"]
    scale = 2.0 * np.tan(np.deg2rad(fov_deg) / 2.0)
    # Convert flat-screen coordinates (u, v) to sky angles in units of fov_uas
    x_sky = s["screen_u"][mask] / scale
    y_sky = -s["screen_v"][mask] / scale
    xy_fov = np.column_stack((x_sky, y_sky))

    frequencies = image_frequencies(uv_arr, fov_uas, angle_deg)
    phase = translation_phase(uv_arr, offset_uas)

    result = np.zeros(len(uv_arr), dtype=np.complex128)
    for start in range(0, len(uv_arr), baseline_batch):
        stop = start + baseline_batch
        arg = frequencies[start:stop] @ xy_fov.T
        result[start:stop] = np.exp(-2j * np.pi * arg) @ weights
    return result * phase


class RegroupedOrderFourier:
    """Order-separated Taylor-moment Fourier evaluator regrouped onto coarse parent cells."""

    def __init__(
        self,
        ordered: OrderedTransfer,
        parent_width: int = 64,
        order: int = 20,
        emissivity_index: float | None = None,
        g_power: float | None = None,
        sample_batch: int = 262144,
    ) -> None:
        ordered.validate()
        transfer = ordered.transfer
        require(
            np.all(transfer.samples["finished"]), "unfinished rays; visibility is not certified"
        )
        require(isinstance(order, int) and 0 <= order <= 20, "order must be in [0, 20]")
        require(isinstance(parent_width, int) and parent_width >= 1, "invalid parent_width")
        require(isinstance(sample_batch, int) and sample_batch > 0, "invalid sample_batch")

        self.src_width = int(transfer.metadata["width"])
        self.src_height = int(transfer.metadata["height"])
        require(
            self.src_width == self.src_height,
            "regrouped order Fourier evaluator requires square grids",
        )
        self.parent_width = parent_width
        self.parent_height = parent_width
        self.order = order
        self.powers = [(a, deg - a) for deg in range(order + 1) for a in range(deg + 1)]
        n_cells = self.parent_width * self.parent_height
        n_terms = len(self.powers)

        self.atomic_moments: dict[str, np.ndarray] = {
            atom: np.zeros((n_cells, n_terms), dtype=np.float64) for atom in ATOMIC_ORDERS
        }
        self.atomic_counts: dict[str, int] = {atom: 0 for atom in ATOMIC_ORDERS}

        values = transfer.emission_values(None, emissivity_index, g_power)
        fov_deg = transfer.metadata["resolved_scene"]["camera"]["fov_deg"]
        scale = 2.0 * np.tan(np.deg2rad(fov_deg) / 2.0)

        s_all = transfer.samples
        counts_all = ordered.prior_crossings
        for start in range(0, len(s_all), sample_batch):
            stop = start + sample_batch
            s = s_all[start:stop]
            hit = s["has_intersection"].astype(bool)
            if not np.any(hit):
                continue
            s_hit = s[hit]
            mass_hit = values[start:stop][hit] * s_hit["weight"]
            nz = mass_hit > 0
            if not np.any(nz):
                continue
            s_hit = s_hit[nz]
            mass_hit = mass_hit[nz]
            c_hit = counts_all[start:stop][hit][nz]

            # Map exact continuous screen coordinates into parent_width x parent_height cells
            u_grid = (s_hit["screen_u"] / scale + 0.5) * self.parent_width
            v_grid = (-s_hit["screen_v"] / scale + 0.5) * self.parent_height
            col = np.clip(np.floor(u_grid).astype(np.intp), 0, self.parent_width - 1)
            row = np.clip(np.floor(v_grid).astype(np.intp), 0, self.parent_height - 1)
            cell_ids = row * self.parent_width + col

            dx = u_grid - (col + 0.5)
            dy = v_grid - (row + 0.5)
            require(np.all(np.abs(dx) <= 0.5 + 1e-12), "sample outside parent cell in x")
            require(np.all(np.abs(dy) <= 0.5 + 1e-12), "sample outside parent cell in y")

            atom_masks = {
                "n=0": c_hit == 0,
                "n=1": c_hit == 1,
                "n>=2": c_hit >= 2,
            }
            for atom, amask in atom_masks.items():
                if not np.any(amask):
                    continue
                self.atomic_counts[atom] += int(amask.sum())
                cids = cell_ids[amask]
                m = mass_hit[amask]
                x = dx[amask]
                y = dy[amask]
                xp = [np.ones(len(m), dtype=np.float64)]
                yp = [np.ones(len(m), dtype=np.float64)]
                for deg in range(1, order + 1):
                    xp.append(xp[-1] * x / deg)
                    yp.append(yp[-1] * y / deg)
                target = self.atomic_moments[atom]
                for col_idx, (a, b) in enumerate(self.powers):
                    target[:, col_idx] += np.bincount(
                        cids, weights=m * xp[a] * yp[b], minlength=n_cells
                    )

        self.atomic_mass = {
            atom: float(self.atomic_moments[atom][:, 0].sum()) for atom in ATOMIC_ORDERS
        }
        self.total_mass = float(sum(self.atomic_mass.values()))
        require(
            np.isfinite(self.total_mass) and self.total_mass > 0,
            "nonzero finite whole-scene flux required",
        )
        self.flux_fractions = {
            atom: self.atomic_mass[atom] / self.total_mass for atom in ATOMIC_ORDERS
        }
        gy, gx = np.indices((self.parent_height, self.parent_width), dtype=np.float64)
        self.centers = np.column_stack(
            (
                (gx - (self.parent_width - 1) / 2.0).ravel(),
                (gy - (self.parent_height - 1) / 2.0).ravel(),
            )
        )

    def evaluate(
        self,
        uv: np.ndarray,
        fov_uas: float,
        selection: OrderSelection = "all",
        flux_jy: float = 0.6,
        angle_deg: float = 0.0,
        offset_uas: tuple[float, float] = (0.0, 0.0),
        max_truncation_error: float = 1e-12,
        renormalize_component: bool = False,
        baseline_batch: int = 128,
    ) -> tuple[np.ndarray, np.ndarray]:
        if selection not in SELECTION_TO_ATOMS:
            raise ValueError(f"unsupported order selection: {selection}")
        require(np.isfinite(fov_uas) and fov_uas > 0, "positive finite fov_uas required")
        require(np.isfinite(flux_jy) and flux_jy > 0, "positive finite flux_jy required")
        require(
            np.isfinite(max_truncation_error) and max_truncation_error > 0,
            "positive finite truncation allowance required",
        )
        atoms = SELECTION_TO_ATOMS[selection]
        moments_full = sum(self.atomic_moments[a] for a in atoms)
        comp_mass = float(sum(self.atomic_mass[a] for a in atoms))
        uv_arr = np.asarray(uv, dtype=np.float64)

        if comp_mass == 0.0:
            if renormalize_component:
                raise ValueError(f"cannot renormalize empty order selection {selection!r}")
            zeros = np.zeros(len(uv_arr), dtype=np.complex128)
            return zeros, np.zeros(len(uv_arr), dtype=np.float64)

        normalization = flux_jy / (comp_mass if renormalize_component else self.total_mass)
        frequencies = image_frequencies(uv_arr, fov_uas / self.parent_width, angle_deg)
        phase = translation_phase(uv_arr, offset_uas)

        selected = moments_full[:, 0] != 0
        mass = comp_mass * normalization
        radius = (0.5 + 1e-12) * 2.0 * np.pi * np.abs(frequencies).sum(axis=1)
        with np.errstate(over="ignore"):
            bound = mass * radius ** (self.order + 1) / factorial(self.order + 1)
        require(np.isfinite(bound).all(), "nonfinite truncation bound")
        require(
            np.all(bound <= max_truncation_error),
            f"Fourier truncation allowance exceeded: max {float(bound.max()):.3e} > "
            f"{max_truncation_error:.3e}",
        )

        moments = np.ascontiguousarray(moments_full[selected].T)
        centers = self.centers[selected]
        result = np.zeros(len(frequencies), dtype=np.complex128)
        for start in range(0, len(result), baseline_batch):
            f = frequencies[start : start + baseline_batch]
            coefficients = np.column_stack(
                [
                    (-2j * np.pi * f[:, 0]) ** a * (-2j * np.pi * f[:, 1]) ** b
                    for a, b in self.powers
                ]
            )
            polynomial = coefficients.real @ moments + 1j * (coefficients.imag @ moments)
            argument = f[:, :1] * centers[:, 0] + f[:, 1:] * centers[:, 1]
            result[start : start + baseline_batch] = np.sum(
                polynomial * np.exp(-2j * np.pi * argument), axis=1
            )
        return result * normalization * phase, bound
