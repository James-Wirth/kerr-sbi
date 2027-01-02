from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np
from scipy.optimize import least_squares

from kerr_sbi.space_vlbi import connected_components
from kerr_sbi.visibility import VisibilityData, matched_flux, visibility_distance


def fit_penalized_gains_connected(
    target: np.ndarray,
    candidate: np.ndarray,
    data: VisibilityData,
    interval_seconds: float = 300.0,
    amplitude_bounds: tuple[float, float] = (0.5, 2.0),
    log_amp_sigma: float | None = 0.1,
    phase_only: bool = False,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Fit penalized station gains with one phase reference per connected component per bin."""
    visibility_distance(target, candidate, data.sigma)
    if not np.isfinite(interval_seconds) or interval_seconds <= 0:
        raise ValueError("positive finite calibration interval required")
    if not phase_only and not 0 < amplitude_bounds[0] < 1 < amplitude_bounds[1]:
        raise ValueError("gain bounds must contain unity")
    if log_amp_sigma is not None and (not np.isfinite(log_amp_sigma) or log_amp_sigma <= 0):
        raise ValueError("positive finite log-amplitude prior sigma required")

    groups = np.floor(data.time_hours * 3600.0 / interval_seconds).astype(int)
    prediction = np.empty_like(candidate, dtype=np.complex128)
    records: list[dict[str, Any]] = []
    prior_sq = 0.0
    log_amps_all: list[float] = []
    active_bounds = 0

    lo_log = float(np.log(amplitude_bounds[0]))
    hi_log = float(np.log(amplitude_bounds[1]))

    for group in np.unique(groups):
        selected = groups == group
        sel_stations = data.stations[selected]
        comps = connected_components(sel_stations)
        names = [st for comp in comps for st in comp]
        name_to_idx = {st: i for i, st in enumerate(names)}
        ref_indices = {name_to_idx[comp[0]] for comp in comps}
        free_phase_indices = np.array(
            [i for i in range(len(names)) if i not in ref_indices], dtype=int
        )
        n_st = len(names)
        n_ph = len(free_phase_indices)

        p_idx = np.array([name_to_idx[str(s)] for s in sel_stations[:, 0]], dtype=int)
        q_idx = np.array([name_to_idx[str(s)] for s in sel_stations[:, 1]], dtype=int)
        cand_sel = candidate[selected]
        targ_sel = target[selected]
        sig_sel = data.sigma[selected]

        if phase_only:
            if n_ph == 0:
                prediction[selected] = cand_sel
                amps = np.ones(n_st, dtype=float)
                phases = np.zeros(n_st, dtype=float)
                success = True
            else:
                lower = np.full(n_ph, -np.pi)
                upper = np.full(n_ph, np.pi)

                def _pred_phase(
                    params: np.ndarray,
                    n_st: int = n_st,
                    free_idx: np.ndarray = free_phase_indices,
                    cand_s: np.ndarray = cand_sel,
                    pi: np.ndarray = p_idx,
                    qi: np.ndarray = q_idx,
                ) -> np.ndarray:
                    ph = np.zeros(n_st, dtype=float)
                    ph[free_idx] = params
                    g = np.exp(1j * ph)
                    return cand_s * g[pi] * g[qi].conj()

                def _res_phase(
                    params: np.ndarray,
                    targ_s: np.ndarray = targ_sel,
                    sig_s: np.ndarray = sig_sel,
                    pred_fn=_pred_phase,
                ) -> np.ndarray:
                    d = (pred_fn(params) - targ_s) / sig_s
                    return np.r_[d.real, d.imag]

                fit = least_squares(
                    _res_phase,
                    np.zeros(n_ph, dtype=float),
                    bounds=(lower, upper),
                    max_nfev=150,
                    ftol=1e-9,
                    xtol=1e-9,
                    gtol=1e-9,
                )
                prediction[selected] = _pred_phase(fit.x)
                amps = np.ones(n_st, dtype=float)
                phases = np.zeros(n_st, dtype=float)
                phases[free_phase_indices] = fit.x
                success = bool(fit.success)
        else:
            lower = np.r_[np.full(n_st, lo_log), np.full(n_ph, -np.pi)]
            upper = np.r_[np.full(n_st, hi_log), np.full(n_ph, np.pi)]

            def _pred_full(
                params: np.ndarray,
                n_st: int = n_st,
                free_idx: np.ndarray = free_phase_indices,
                cand_s: np.ndarray = cand_sel,
                pi: np.ndarray = p_idx,
                qi: np.ndarray = q_idx,
            ) -> np.ndarray:
                ph = np.zeros(n_st, dtype=float)
                if len(free_idx):
                    ph[free_idx] = params[n_st:]
                g = np.exp(params[:n_st] + 1j * ph)
                return cand_s * g[pi] * g[qi].conj()

            def _res_full(
                params: np.ndarray,
                n_st: int = n_st,
                targ_s: np.ndarray = targ_sel,
                sig_s: np.ndarray = sig_sel,
                pred_fn=_pred_full,
            ) -> np.ndarray:
                d = (pred_fn(params) - targ_s) / sig_s
                if log_amp_sigma is None:
                    return np.r_[d.real, d.imag]
                return np.r_[d.real, d.imag, params[:n_st] / log_amp_sigma]

            fit = least_squares(
                _res_full,
                np.zeros(n_st + n_ph, dtype=float),
                bounds=(lower, upper),
                max_nfev=150,
                ftol=1e-9,
                xtol=1e-9,
                gtol=1e-9,
            )
            prediction[selected] = _pred_full(fit.x)
            log_a = fit.x[:n_st]
            amps = np.exp(log_a)
            phases = np.zeros(n_st, dtype=float)
            if n_ph:
                phases[free_phase_indices] = fit.x[n_st:]
            log_amps_all.extend(log_a.tolist())
            if log_amp_sigma is not None:
                prior_sq += float(np.sum((log_a / log_amp_sigma) ** 2))
            active_bounds += int(np.sum((log_a <= lo_log + 1e-6) | (log_a >= hi_log - 1e-6)))
            success = bool(fit.success)

        records.append(
            {
                "interval": int(group),
                "components": comps,
                "stations": names,
                "amplitudes": amps.tolist(),
                "phases_rad": phases.tolist(),
                "success": success,
                "measurements": int(selected.sum()),
            }
        )

    data_dist = visibility_distance(target, prediction, data.sigma)
    prior_dist = float(np.sqrt(prior_sq))
    total_dist = float(np.hypot(data_dist, prior_dist))
    return prediction, {
        "data_distance": data_dist,
        "prior_distance": prior_dist,
        "total_distance": total_dist,
        "interval_seconds": interval_seconds,
        "amplitude_bounds": list(amplitude_bounds),
        "log_amp_sigma": log_amp_sigma,
        "phase_only": phase_only,
        "all_optimizers_succeeded": all(r["success"] for r in records),
        "active_amplitude_bounds": active_bounds,
        "max_amplitude_departure": max(
            abs(v - 1.0) for r in records for v in r["amplitudes"]
        ),
        "rms_log_amplitude": float(np.sqrt(np.mean(np.square(log_amps_all))))
        if log_amps_all
        else 0.0,
        "num_intervals": len(records),
        "num_gain_parameters": len(log_amps_all),
        "groups": records,
    }


def apply_saved_gains(
    vis: np.ndarray,
    data: VisibilityData,
    gain_summary: dict[str, Any],
) -> np.ndarray:
    """Apply fitted per-interval complex station gains from a gain summary to any visibility."""
    vis = np.asarray(vis, dtype=np.complex128)
    interval_seconds = float(gain_summary["interval_seconds"])
    groups = np.floor(data.time_hours * 3600.0 / interval_seconds).astype(int)
    out = np.empty_like(vis)
    by_interval = {r["interval"]: r for r in gain_summary["groups"]}
    for group in np.unique(groups):
        sel = groups == group
        rec = by_interval[int(group)]
        gain_map = {
            st: amp * np.exp(1j * ph)
            for st, amp, ph in zip(
                rec["stations"], rec["amplitudes"], rec["phases_rad"], strict=True
            )
        }
        gp = np.array([gain_map[str(s)] for s in data.stations[sel, 0]], dtype=np.complex128)
        gq = np.array([gain_map[str(s)] for s in data.stations[sel, 1]], dtype=np.complex128)
        out[sel] = vis[sel] * gp * gq.conj()
    return out


def residual_interference_decomposition(
    target_components: dict[str, np.ndarray],
    candidate_components: dict[str, np.ndarray],
    sigma: np.ndarray,
    prior_distance: float = 0.0,
) -> dict[str, Any]:
    """Decompose data residual squared norm into component norms and pairwise cross terms."""
    keys = sorted(target_components.keys())
    if sorted(candidate_components.keys()) != keys:
        raise ValueError("target and candidate component keys must match")
    deltas = {k: (target_components[k] - candidate_components[k]) / sigma for k in keys}
    norms_sq = {k: float(np.sum(np.abs(d) ** 2)) for k, d in deltas.items()}
    cross_terms: dict[str, float] = {}
    for i, ki in enumerate(keys):
        for kj in keys[i + 1 :]:
            val = float(2.0 * np.sum(np.real(deltas[ki] * deltas[kj].conj())))
            cross_terms[f"{ki}_x_{kj}"] = val
    total_delta = sum(deltas.values())
    data_sq = float(np.sum(np.abs(total_delta) ** 2))
    prior_sq = float(prior_distance * prior_distance)
    return {
        "component_norm_sq": norms_sq,
        "cross_terms": cross_terms,
        "reconstructed_data_sq": float(sum(norms_sq.values()) + sum(cross_terms.values())),
        "direct_data_sq": data_sq,
        "prior_sq": prior_sq,
        "total_sq": data_sq + prior_sq,
        "total_distance": float(np.sqrt(data_sq + prior_sq)),
    }


def profile_source_and_gains(
    target: np.ndarray,
    predict_unit_flux: Callable[[float, float, float, float], np.ndarray],
    data: VisibilityData,
    *,
    mode: str = "penalized_gains",
    scale_bounds: tuple[float, float] = (0.9, 1.1),
    offset_bounds: tuple[float, float] = (-30.0, 30.0),
    flux_bounds: tuple[float, float] = (0.3, 1.2),
    interval_seconds: float = 300.0,
    amplitude_bounds: tuple[float, float] = (0.5, 2.0),
    log_amp_sigma: float = 0.1,
    angle_starts: int = 12,
    scale_starts: int = 3,
    best_distinct_starts: int = 4,
    extra_starts: list[tuple[float, float, float, float]] | None = None,
    max_nfev: int = 60,
) -> dict[str, Any]:
    """Profile distance over (scale, angle_deg, dx_uas, dy_uas, flux_jy) and station gains.

    Outer source optimization re-solves station gains at every evaluation (never freezing gains).
    """
    if mode not in ("source_only", "phase_only", "penalized_gains"):
        raise ValueError(f"unsupported profile mode: {mode}")

    def _eval_at(
        scale: float, angle_deg: float, dx: float, dy: float
    ) -> tuple[float, float, np.ndarray, dict[str, Any]]:
        unit_cand = predict_unit_flux(scale, angle_deg, dx, dy)
        # Initial flux match at unity gains
        f_init = float(matched_flux(unit_cand, target, data.sigma, flux_bounds))
        cand = f_init * unit_cand
        if mode == "source_only":
            dist = visibility_distance(target, cand, data.sigma)
            return dist, f_init, cand, {
                "data_distance": dist,
                "prior_distance": 0.0,
                "total_distance": dist,
                "all_optimizers_succeeded": True,
            }
        pred, ginfo = fit_penalized_gains_connected(
            target,
            cand,
            data,
            interval_seconds=interval_seconds,
            amplitude_bounds=amplitude_bounds,
            log_amp_sigma=None if mode == "phase_only" else log_amp_sigma,
            phase_only=(mode == "phase_only"),
        )
        # Re-optimize scalar flux conditional on fitted gains (closed form, clipped to bounds)
        g_unit = apply_saved_gains(unit_cand, data, ginfo)
        f_opt = float(matched_flux(g_unit, target, data.sigma, flux_bounds))
        if abs(f_opt - f_init) > 1e-4:
            pred, ginfo = fit_penalized_gains_connected(
                target,
                f_opt * unit_cand,
                data,
                interval_seconds=interval_seconds,
                amplitude_bounds=amplitude_bounds,
                log_amp_sigma=None if mode == "phase_only" else log_amp_sigma,
                phase_only=(mode == "phase_only"),
            )
            f_init = f_opt
        return float(ginfo["total_distance"]), f_init, pred, ginfo

    # Screen 12 angles x 3 scales at zero offset
    scales = np.linspace(scale_bounds[0], scale_bounds[1], scale_starts)
    angles = np.linspace(-180.0, 180.0, angle_starts, endpoint=False)
    screened: list[tuple[float, tuple[float, float, float, float]]] = []
    for s in scales:
        for ang in angles:
            # Fast source-only screen for start ranking
            unit_c = predict_unit_flux(float(s), float(ang), 0.0, 0.0)
            f0 = float(matched_flux(unit_c, target, data.sigma, flux_bounds))
            d0 = visibility_distance(target, f0 * unit_c, data.sigma)
            screened.append((d0, (float(s), float(ang), 0.0, 0.0)))
    screened.sort(key=lambda item: item[0])

    starts: list[tuple[float, float, float, float]] = [(1.0, 0.0, 0.0, 0.0)]
    for _, cand_start in screened:
        if len(starts) >= 1 + best_distinct_starts:
            break
        starts.append(cand_start)
    if extra_starts:
        starts.extend(extra_starts)

    lower = np.array([scale_bounds[0], -360.0, offset_bounds[0], offset_bounds[0]], dtype=float)
    upper = np.array([scale_bounds[1], 360.0, offset_bounds[1], offset_bounds[1]], dtype=float)

    start_results: list[dict[str, Any]] = []
    for s0, a0, dx0, dy0 in starts:
        x0 = np.clip(np.array([s0, a0, dx0, dy0], dtype=float), lower + 1e-6, upper - 1e-6)

        def _obj_vec(params: np.ndarray) -> np.ndarray:
            sc, ang, dx, dy = float(params[0]), float(params[1]), float(params[2]), float(params[3])
            _, _, pred, ginfo = _eval_at(sc, ang, dx, dy)
            d = (pred - target) / data.sigma
            if ginfo["prior_distance"] > 0:
                return np.r_[d.real, d.imag, ginfo["prior_distance"]]
            return np.r_[d.real, d.imag]

        fit = least_squares(
            _obj_vec,
            x0,
            bounds=(lower, upper),
            x_scale=[1.0, 30.0, 10.0, 10.0],
            max_nfev=max_nfev,
            ftol=1e-6,
            xtol=1e-6,
            gtol=1e-6,
        )
        sc, ang, dx, dy = (float(v) for v in fit.x)
        ang = ((ang + 180.0) % 360.0) - 180.0
        dist, f_opt, _, ginfo = _eval_at(sc, ang, dx, dy)
        start_results.append(
            {
                "distance": dist,
                "data_distance": float(ginfo["data_distance"]),
                "prior_distance": float(ginfo["prior_distance"]),
                "params": {
                    "scale": sc,
                    "angle_deg": ang,
                    "dx_uas": dx,
                    "dy_uas": dy,
                    "flux_jy": f_opt,
                },
                "outer_success": bool(fit.success),
                "inner_success": bool(ginfo["all_optimizers_succeeded"]),
                "nfev": int(fit.nfev),
            }
        )

    start_results.sort(key=lambda r: r["distance"])
    best = start_results[0]
    second = start_results[1] if len(start_results) > 1 else best
    return {
        "mode": mode,
        "best": best,
        "top_two_diff": abs(best["distance"] - second["distance"]),
        "starts": start_results,
    }
