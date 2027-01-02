from __future__ import annotations

import csv
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from kerr_sbi.visibility import VisibilityData

GLAMBDA = 1e9
GROUND_BAND = 8
EXTENSION_BANDS = (15, 25, 35)
VALID_CAPS = (8, 15, 25, 35)


@dataclass(frozen=True)
class SpaceVLBIDesign:
    data: VisibilityData
    cap_glambda: int
    aa_s_sigma_mjy: float
    band_glambda: np.ndarray
    is_added: np.ndarray
    radii_glambda: np.ndarray
    angles_rad: np.ndarray
    equal_count: bool = False
    include_lm_s: bool = True
    angle_offset_rad: float = 0.0


def load_eht_metadata(
    path: Path,
    min_glambda: float = 0.1,
    max_glambda: float | None = 8.0,
    cap_atol_glambda: float = 1e-12,
) -> VisibilityData:
    """Load only observing metadata (time, stations, uv, Isigma) from an EHT CSV.

    Observed amplitudes and phases are intentionally unread and replaced with zeros.
    """
    if not np.isfinite(min_glambda) or min_glambda < 0:
        raise ValueError("min_glambda must be finite and nonnegative")
    if max_glambda is not None and (not np.isfinite(max_glambda) or max_glambda <= min_glambda):
        raise ValueError("max_glambda must exceed min_glambda")
    with path.open(newline="", encoding="utf8") as stream:
        header = stream.readline().strip()
        columns_line = stream.readline().strip()
        if columns_line != "#time(UTC),T1,T2,U(lambda),V(lambda),Iamp(Jy),Iphase(d),Isigma(Jy)":
            raise ValueError("unsupported EHT CSV columns")
        times: list[float] = []
        stations: list[tuple[str, str]] = []
        uvs: list[tuple[float, float]] = []
        sigmas: list[float] = []
        for row in csv.reader(stream):
            if not row:
                continue
            t = float(row[0])
            t1, t2 = row[1].strip(), row[2].strip()
            u, v = float(row[3]), float(row[4])
            sigma = float(row[7])
            if not all(math.isfinite(val) for val in (t, u, v, sigma)):
                raise ValueError("nonfinite metadata entry in EHT CSV")
            if sigma <= 0:
                raise ValueError("Isigma must be strictly positive")
            times.append(t)
            stations.append((t1, t2))
            uvs.append((u, v))
            sigmas.append(sigma)

    time_arr = np.asarray(times, dtype=np.float64)
    station_arr = np.asarray(stations, dtype=str)
    uv_arr = np.asarray(uvs, dtype=np.float64)
    sigma_arr = np.asarray(sigmas, dtype=np.float64)

    radii_gl = np.linalg.norm(uv_arr, axis=1) / GLAMBDA
    mask = radii_gl >= (min_glambda - cap_atol_glambda)
    if max_glambda is not None:
        mask &= radii_gl <= (max_glambda + cap_atol_glambda)
    if not mask.any():
        raise ValueError("no baselines survive selection")

    n = int(mask.sum())
    return VisibilityData(
        time_hours=time_arr[mask],
        stations=station_arr[mask],
        uv=uv_arr[mask],
        observed=np.zeros(n, dtype=np.complex128),
        sigma=sigma_arr[mask],
        header=header,
    )


def _select_anchor_samples(
    ground: VisibilityData,
    anchor: tuple[str, str] = ("AA", "LM"),
    bin_seconds: int = 300,
    selected_bins: int = 21,
    times_per_bin: int = 12,
) -> list[tuple[int, list[tuple[float, np.ndarray]]]]:
    """Select the first 21 chronological 300 s bins with >= 12 distinct AA-LM times."""
    a0, a1 = anchor
    s0 = ground.stations[:, 0]
    s1 = ground.stations[:, 1]
    forward = (s0 == a0) & (s1 == a1)
    reverse = (s0 == a1) & (s1 == a0)
    mask = forward | reverse
    if not mask.any():
        raise ValueError(f"no {a0}-{a1} anchor baselines found")

    bins = np.floor(ground.time_hours * 3600.0 / bin_seconds).astype(int)
    by_bin: dict[int, dict[float, np.ndarray]] = {}
    for idx in np.flatnonzero(mask):
        b = int(bins[idx])
        t = float(ground.time_hours[idx])
        uv = ground.uv[idx].copy()
        if reverse[idx]:
            uv = -uv
        by_bin.setdefault(b, {})
        if t not in by_bin[b]:
            by_bin[b][t] = uv

    eligible: list[tuple[int, list[tuple[float, np.ndarray]]]] = []
    for b in sorted(by_bin):
        ordered_times = sorted(by_bin[b].items(), key=lambda item: item[0])
        if len(ordered_times) >= times_per_bin:
            eligible.append((b, ordered_times[:times_per_bin]))

    if len(eligible) < selected_bins:
        raise ValueError(
            f"only {len(eligible)} eligible {a0}-{a1} bins found; need {selected_bins}"
        )
    return eligible[:selected_bins]


def _two_link_triangle(
    b_gl: np.ndarray,
    cap_c: float,
    j: int,
    h: int,
    angle_offset_rad: float = 0.0,
) -> tuple[np.ndarray, np.ndarray, float, float]:
    """Compute exact triangle-closed AA-S and LM-S baselines in Gλ."""
    r_target = cap_c - 2.5 + 2.5 * (12 * j + h) / 83.0
    phi = math.pi * (j + h / 120.0) / 7.0 + angle_offset_rad
    d = np.array([math.cos(phi), math.sin(phi)], dtype=np.float64)
    c = abs(float(np.dot(d, b_gl))) / 2.0
    b_sq = float(np.dot(b_gl, b_gl))
    radicand = r_target * r_target - b_sq / 4.0 + c * c
    if radicand < 0:
        raise ValueError("invalid triangle geometry: negative radicand")
    length = math.sqrt(radicand) - c
    uv_aa_s = length * d + 0.5 * b_gl
    uv_lm_s = length * d - 0.5 * b_gl
    return uv_aa_s, uv_lm_s, r_target, phi


def build_space_vlbi_design(
    ground: VisibilityData,
    cap_glambda: int,
    aa_s_sigma_mjy: float = 3.0,
    *,
    equal_count: bool = False,
    include_lm_s: bool = True,
    angle_offset_rad: float = 0.0,
    lm_s_multiplier: float = 4.0,
    cap_atol_glambda: float = 1e-12,
    anchor: tuple[str, str] = ("AA", "LM"),
    added_station: str = "S",
) -> SpaceVLBIDesign:
    """Build a nested synthetic ground + space-VLBI observing design."""
    if cap_glambda not in VALID_CAPS:
        raise ValueError(f"cap_glambda must be one of {VALID_CAPS}, got {cap_glambda}")
    if not np.isfinite(aa_s_sigma_mjy) or aa_s_sigma_mjy <= 0:
        raise ValueError("aa_s_sigma_mjy must be finite and positive")
    if not np.isfinite(lm_s_multiplier) or lm_s_multiplier <= 0:
        raise ValueError("lm_s_multiplier must be finite and positive")

    n_ground = len(ground.time_hours)
    ground_radii_gl = np.linalg.norm(ground.uv, axis=1) / GLAMBDA
    if np.any(ground_radii_gl > 8.0 + cap_atol_glambda):
        raise ValueError("ground data contains baselines exceeding 8 Gλ")
    ground_angles = np.arctan2(ground.uv[:, 1], ground.uv[:, 0])

    if cap_glambda == GROUND_BAND:
        return SpaceVLBIDesign(
            data=ground,
            cap_glambda=cap_glambda,
            aa_s_sigma_mjy=aa_s_sigma_mjy,
            band_glambda=np.full(n_ground, GROUND_BAND, dtype=int),
            is_added=np.zeros(n_ground, dtype=bool),
            radii_glambda=ground_radii_gl,
            angles_rad=ground_angles,
            equal_count=equal_count,
            include_lm_s=include_lm_s,
            angle_offset_rad=angle_offset_rad,
        )

    selected = _select_anchor_samples(ground, anchor=anchor)
    sigma_aa = aa_s_sigma_mjy * 1e-3
    sigma_lm = lm_s_multiplier * sigma_aa

    add_times: list[float] = []
    add_stations: list[tuple[str, str]] = []
    add_uv: list[np.ndarray] = []
    add_sigma: list[float] = []
    add_band: list[int] = []
    add_radii: list[float] = []
    add_angles: list[float] = []

    if equal_count:
        band_specs = [(0, cap_glambda)]
    else:
        band_specs = [
            (k, band_c)
            for k, band_c in enumerate(EXTENSION_BANDS)
            if band_c <= cap_glambda
        ]

    for k, band_c in band_specs:
        for j in range(7):
            _, samples = selected[3 * j + k]
            for h, (t_hr, b_lam) in enumerate(samples):
                b_gl = b_lam / GLAMBDA
                uv_aa_gl, uv_lm_gl, r_target, _ = _two_link_triangle(
                    b_gl, float(band_c), j, h, angle_offset_rad=angle_offset_rad
                )
                r_aa = float(np.linalg.norm(uv_aa_gl))
                r_lm = float(np.linalg.norm(uv_lm_gl))
                if max(r_aa, r_lm) > band_c + cap_atol_glambda:
                    raise ValueError(
                        f"synthetic baseline {max(r_aa, r_lm):.15f} exceeds cap {band_c}"
                    )
                if abs(max(r_aa, r_lm) - r_target) > 1e-11:
                    raise ValueError("triangle maximum leg length disagrees with R")
                if np.linalg.norm((uv_aa_gl - uv_lm_gl) - b_gl) > 1e-12:
                    raise ValueError("triangle closure violated")

                add_times.append(t_hr)
                add_stations.append((anchor[0], added_station))
                add_uv.append(uv_aa_gl * GLAMBDA)
                add_sigma.append(sigma_aa)
                add_band.append(band_c)
                add_radii.append(r_aa)
                add_angles.append(float(math.atan2(uv_aa_gl[1], uv_aa_gl[0])))

                if include_lm_s:
                    add_times.append(t_hr)
                    add_stations.append((anchor[1], added_station))
                    add_uv.append(uv_lm_gl * GLAMBDA)
                    add_sigma.append(sigma_lm)
                    add_band.append(band_c)
                    add_radii.append(r_lm)
                    add_angles.append(float(math.atan2(uv_lm_gl[1], uv_lm_gl[0])))

    n_add = len(add_times)
    data = VisibilityData(
        time_hours=np.concatenate([ground.time_hours, np.asarray(add_times, dtype=np.float64)]),
        stations=np.vstack([ground.stations, np.asarray(add_stations, dtype=str)]),
        uv=np.vstack([ground.uv, np.asarray(add_uv, dtype=np.float64)]),
        observed=np.zeros(n_ground + n_add, dtype=np.complex128),
        sigma=np.concatenate([ground.sigma, np.asarray(add_sigma, dtype=np.float64)]),
        header=ground.header,
    )
    return SpaceVLBIDesign(
        data=data,
        cap_glambda=cap_glambda,
        aa_s_sigma_mjy=aa_s_sigma_mjy,
        band_glambda=np.concatenate(
            [np.full(n_ground, GROUND_BAND, dtype=int), np.asarray(add_band, dtype=int)]
        ),
        is_added=np.concatenate([np.zeros(n_ground, dtype=bool), np.ones(n_add, dtype=bool)]),
        radii_glambda=np.concatenate([ground_radii_gl, np.asarray(add_radii, dtype=np.float64)]),
        angles_rad=np.concatenate([ground_angles, np.asarray(add_angles, dtype=np.float64)]),
        equal_count=equal_count,
        include_lm_s=include_lm_s,
        angle_offset_rad=angle_offset_rad,
    )


def connected_components(stations: np.ndarray) -> list[list[str]]:
    """Return sorted connected components of an undirected station graph."""
    adj: dict[str, set[str]] = {}
    for p, q in stations:
        p_s, q_s = str(p), str(q)
        adj.setdefault(p_s, set()).add(q_s)
        adj.setdefault(q_s, set()).add(p_s)
    visited: set[str] = set()
    components: list[list[str]] = []
    for node in sorted(adj):
        if node in visited:
            continue
        stack = [node]
        comp: list[str] = []
        while stack:
            cur = stack.pop()
            if cur in visited:
                continue
            visited.add(cur)
            comp.append(cur)
            stack.extend(sorted(adj[cur] - visited))
        components.append(sorted(comp))
    return components


def _sample_truncated_normal(
    rng: np.random.Generator,
    sigma: float,
    low: float,
    high: float,
) -> float:
    while True:
        val = float(rng.normal(0.0, sigma))
        if low <= val <= high:
            return val


def simulate_synthetic_visibilities(
    design: SpaceVLBIDesign,
    model_vis: np.ndarray,
    *,
    gain_seed: int,
    noise_seed: int,
    log_amp_sigma: float = 0.1,
    amplitude_bounds: tuple[float, float] = (0.5, 2.0),
    interval_seconds: float = 300.0,
    phase_per_timestamp: bool = False,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Simulate corrupted complex visibilities with row-coupled noise across nested designs.

    Uses independent standard normals per real and imaginary component with variance sigma^2
    each, truncated Gaussian log-amplitudes, circular-uniform phases (one reference per
    connected component), and no SNR censoring.
    """
    model_vis = np.asarray(model_vis, dtype=np.complex128)
    data = design.data
    n_rows = len(data.sigma)
    if model_vis.shape != (n_rows,):
        raise ValueError(f"expected model_vis shape {(n_rows,)}, got {model_vis.shape}")
    if not np.isfinite(model_vis).all():
        raise ValueError("model_vis must be finite")

    lo, hi = math.log(amplitude_bounds[0]), math.log(amplitude_bounds[1])
    bins = np.floor(data.time_hours * 3600.0 / interval_seconds).astype(int)

    # Keyed deterministic draws by (bin, station) so shared bins/stations match across nested caps.
    amp_gains: dict[tuple[int, str], float] = {}
    phase_gains: dict[tuple[int, str], float] = {}
    corrupted = np.empty(n_rows, dtype=np.complex128)

    for b in np.unique(bins):
        sel = bins == b
        comps = connected_components(data.stations[sel])
        for comp in comps:
            ref_station = comp[0]
            for st in comp:
                st_code = sum(ord(ch) * (i + 1) for i, ch in enumerate(st))
                st_seed = np.random.SeedSequence([gain_seed, int(b), st_code])
                st_rng = np.random.default_rng(st_seed)
                eta = _sample_truncated_normal(st_rng, log_amp_sigma, lo, hi)
                amp_gains[(int(b), st)] = math.exp(eta)
                if st == ref_station:
                    phase_gains[(int(b), st)] = 0.0
                else:
                    phase_gains[(int(b), st)] = float(st_rng.uniform(-math.pi, math.pi))

    if phase_per_timestamp:
        ts_phases: dict[tuple[int, str], float] = {}
        unique_times, time_inv = np.unique(data.time_hours, return_inverse=True)
        for t_idx in range(len(unique_times)):
            sel = time_inv == t_idx
            for comp in connected_components(data.stations[sel]):
                ref_station = comp[0]
                for st in comp:
                    if st == ref_station:
                        ts_phases[(t_idx, st)] = 0.0
                    else:
                        st_code = sum(ord(ch) * (i + 1) for i, ch in enumerate(st))
                        st_seed = np.random.SeedSequence([gain_seed, 999999, t_idx, st_code])
                        ts_phases[(t_idx, st)] = float(
                            np.random.default_rng(st_seed).uniform(-math.pi, math.pi)
                        )

    # Row-indexed noise stream guarantees nested designs share exact z1, z2 on shared rows.
    noise_rng = np.random.default_rng(noise_seed)
    z = noise_rng.standard_normal((n_rows, 2))
    noise = data.sigma * (z[:, 0] + 1j * z[:, 1])

    for i in range(n_rows):
        b = int(bins[i])
        p, q = str(data.stations[i, 0]), str(data.stations[i, 1])
        ap, aq = amp_gains[(b, p)], amp_gains[(b, q)]
        if phase_per_timestamp:
            t_idx = int(time_inv[i])
            pp, pq = ts_phases[(t_idx, p)], ts_phases[(t_idx, q)]
        else:
            pp, pq = phase_gains[(b, p)], phase_gains[(b, q)]
        gp = ap * complex(math.cos(pp), math.sin(pp))
        gq = aq * complex(math.cos(pq), math.sin(pq))
        corrupted[i] = gp * gq.conjugate() * model_vis[i] + noise[i]

    return corrupted, {
        "n_rows": n_rows,
        "n_bins": int(len(np.unique(bins))),
        "phase_per_timestamp": phase_per_timestamp,
        "gain_seed": gain_seed,
        "noise_seed": noise_seed,
    }


def snr_summary(
    design: SpaceVLBIDesign,
    full_vis: np.ndarray,
    order1_vis: np.ndarray | None = None,
) -> dict[str, Any]:
    """Report |V|/sigma (and |V1|/sigma) statistics on added rows only, by band and link."""
    full_vis = np.asarray(full_vis, dtype=np.complex128)
    added = design.is_added
    if not np.any(added):
        return {"added_rows": 0, "by_band_link": {}}

    def _stats(values: np.ndarray, sigma: np.ndarray) -> dict[str, float]:
        snr = np.abs(values) / sigma
        return {
            "count": int(len(snr)),
            "p10": float(np.percentile(snr, 10)),
            "median": float(np.percentile(snr, 50)),
            "p90": float(np.percentile(snr, 90)),
            "quadrature_sum": float(np.linalg.norm(snr)),
        }

    result: dict[str, Any] = {"added_rows": int(added.sum()), "by_band_link": {}}
    bands = np.unique(design.band_glambda[added])
    for band in bands:
        for link in ("AA-S", "LM-S"):
            st0, st1 = link.split("-")
            mask = (
                added
                & (design.band_glambda == band)
                & (design.data.stations[:, 0] == st0)
                & (design.data.stations[:, 1] == st1)
            )
            if not np.any(mask):
                continue
            entry: dict[str, Any] = {"full": _stats(full_vis[mask], design.data.sigma[mask])}
            if order1_vis is not None:
                o1 = np.asarray(order1_vis, dtype=np.complex128)
                entry["order1"] = _stats(o1[mask], design.data.sigma[mask])
            result["by_band_link"][f"{int(band)}Gl_{link}"] = entry
    return result
