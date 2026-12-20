from typing import Any

import numpy as np
from scipy.interpolate import RegularGridInterpolator
from scipy.stats import binom, kstest, spearmanr


def compute_sbc_ranks(
    samples_u: np.ndarray,
    truth_u: np.ndarray,
    bins: int = 20,
    band_alpha: float = 0.01,
) -> dict[str, Any]:
    samples = np.asarray(samples_u, dtype=np.float64)
    truth = np.asarray(truth_u, dtype=np.float64)
    if samples.ndim != 3 or truth.ndim != 2 or samples.shape[1:] != truth.shape:
        raise ValueError("samples_u must have shape (M, N, D) matching truth_u (N, D)")
    num_draws, num_obs, num_dims = samples.shape
    ranks = np.sum(samples < truth[None, :, :], axis=0)
    edges = np.linspace(0.0, num_draws + 1, bins + 1)
    expected = num_obs / bins
    band_lo = float(binom.ppf(band_alpha / 2.0, num_obs, 1.0 / bins))
    band_hi = float(binom.ppf(1.0 - band_alpha / 2.0, num_obs, 1.0 / bins))
    per_dim: list[dict[str, Any]] = []
    for dim in range(num_dims):
        r = ranks[:, dim]
        counts, _ = np.histogram(r, bins=edges)
        u_ranks = (r + 0.5) / (num_draws + 1.0)
        ks_stat, ks_p = kstest(u_ranks, "uniform")
        sorted_u = np.sort(u_ranks)
        ecdf = np.arange(1, num_obs + 1) / num_obs
        ecdf_diff = ecdf - sorted_u
        per_dim.append(
            {
                "counts": counts.tolist(),
                "bins_outside_band": int(np.sum((counts < band_lo) | (counts > band_hi))),
                "ks_statistic": float(ks_stat),
                "ks_pvalue": float(ks_p),
                "max_ecdf_diff": float(np.max(np.abs(ecdf_diff))),
                "mean_rank_fraction": float(np.mean(u_ranks)),
            }
        )
    return {
        "num_draws": int(num_draws),
        "num_obs": int(num_obs),
        "bins": int(bins),
        "expected_count": float(expected),
        "band_alpha": float(band_alpha),
        "band_low": band_lo,
        "band_high": band_hi,
        "ranks": ranks,
        "per_dim": per_dim,
    }


def expected_marginal_coverage(
    samples: np.ndarray,
    truth: np.ndarray,
    levels: np.ndarray | None = None,
) -> dict[str, Any]:
    draws = np.asarray(samples, dtype=np.float64)
    target = np.asarray(truth, dtype=np.float64)
    if levels is None:
        levels = np.linspace(0.05, 0.95, 19)
    alpha_grid = np.asarray(levels, dtype=np.float64)
    num_dims = target.shape[1]
    empirical = np.zeros((num_dims, alpha_grid.size), dtype=np.float64)
    for idx, level in enumerate(alpha_grid):
        tail = (1.0 - level) / 2.0
        lo = np.quantile(draws, tail, axis=0)
        hi = np.quantile(draws, 1.0 - tail, axis=0)
        covered = (target >= lo) & (target <= hi)
        empirical[:, idx] = np.mean(covered, axis=0)
    max_abs_err = np.max(np.abs(empirical - alpha_grid[None, :]), axis=1)
    return {
        "levels": alpha_grid.tolist(),
        "empirical": empirical.tolist(),
        "max_abs_error": max_abs_err.tolist(),
    }


def tarp_coverage(
    samples: np.ndarray,
    truth: np.ndarray,
    seed: int = 20261220,
    num_trials: int = 100,
    levels: np.ndarray | None = None,
) -> dict[str, Any]:
    draws = np.asarray(samples, dtype=np.float64)
    target = np.asarray(truth, dtype=np.float64)
    if draws.ndim != 3 or target.ndim != 2 or draws.shape[1:] != target.shape:
        raise ValueError("samples must have shape (M, N, D) matching truth (N, D)")
    if levels is None:
        levels = np.linspace(0.05, 0.95, 19)
    alpha_grid = np.asarray(levels, dtype=np.float64)
    _, num_obs, num_dims = draws.shape
    low = np.min(target, axis=0)
    span = np.maximum(np.max(target, axis=0) - low, 1e-12)
    norm_draws = (draws - low[None, None, :]) / span[None, None, :]
    norm_target = (target - low[None, :]) / span[None, :]
    rng = np.random.default_rng(seed)
    ecp_trials = np.zeros((num_trials, alpha_grid.size), dtype=np.float64)
    central_trials = np.zeros((num_trials, alpha_grid.size), dtype=np.float64)
    ks_stats = np.zeros(num_trials, dtype=np.float64)
    ks_pvals = np.zeros(num_trials, dtype=np.float64)
    for trial in range(num_trials):
        refs = rng.uniform(0.0, 1.0, size=(num_obs, num_dims))
        dist_draws = np.linalg.norm(norm_draws - refs[None, :, :], axis=-1)
        dist_truth = np.linalg.norm(norm_target - refs, axis=-1)
        f_vals = np.mean(dist_draws < dist_truth[None, :], axis=0)
        ecp_trials[trial] = np.mean(f_vals[:, None] < alpha_grid[None, :], axis=0)
        centered = np.abs(2.0 * f_vals - 1.0)
        central_trials[trial] = np.mean(centered[:, None] <= alpha_grid[None, :], axis=0)
        stat, pval = kstest(f_vals, "uniform")
        ks_stats[trial] = float(stat)
        ks_pvals[trial] = float(pval)
    ecp_mean = np.mean(ecp_trials, axis=0)
    ecp_std = np.std(ecp_trials, axis=0)
    central_mean = np.mean(central_trials, axis=0)
    central_std = np.std(central_trials, axis=0)
    return {
        "levels": alpha_grid.tolist(),
        "ecp_mean": ecp_mean.tolist(),
        "ecp_std": ecp_std.tolist(),
        "ecp_max_abs_error": float(np.max(np.abs(ecp_mean - alpha_grid))),
        "central_mean": central_mean.tolist(),
        "central_std": central_std.tolist(),
        "central_max_abs_error": float(np.max(np.abs(central_mean - alpha_grid))),
        "central_signed_mean_error": float(np.mean(central_mean - alpha_grid)),
        "ks_statistic_median": float(np.median(ks_stats)),
        "ks_pvalue_median": float(np.median(ks_pvals)),
        "num_trials": int(num_trials),
        "seed": int(seed),
    }


def crb_width_comparison(
    posterior_std: np.ndarray,
    truth_theta: np.ndarray,
    crb_grid: dict[str, np.ndarray],
    sigma_n: float = 20.0,
    flag_ratio: float = 0.7,
) -> dict[str, Any]:
    noise_levels = np.asarray(crb_grid["noise_levels"], dtype=np.float64)
    if noise_levels.size == 0 or noise_levels[0] <= 0.0:
        raise ValueError("crb_grid must contain positive noise_levels")
    base_sigma = float(noise_levels[0])
    spins = np.asarray(crb_grid["spins"], dtype=np.float64)
    incls = np.asarray(crb_grid["inclinations_deg"], dtype=np.float64)
    marginal_std = np.asarray(crb_grid["marginal_std"][0], dtype=np.float64) * (
        float(sigma_n) / base_sigma
    )
    pts = np.asarray(truth_theta, dtype=np.float64)
    stds = np.asarray(posterior_std, dtype=np.float64)
    in_bounds = (
        (pts[:, 0] >= spins[0])
        & (pts[:, 0] <= spins[-1])
        & (pts[:, 1] >= incls[0])
        & (pts[:, 1] <= incls[-1])
    )
    interp_a = RegularGridInterpolator((spins, incls), marginal_std[:, :, 0])
    interp_i = RegularGridInterpolator((spins, incls), marginal_std[:, :, 1])
    crb_vals = np.full_like(stds, np.nan, dtype=np.float64)
    crb_vals[in_bounds, 0] = interp_a(pts[in_bounds])
    crb_vals[in_bounds, 1] = interp_i(pts[in_bounds])
    ratios = stds[in_bounds] / crb_vals[in_bounds]
    rho_a = spearmanr(stds[in_bounds, 0], crb_vals[in_bounds, 0])
    rho_i = spearmanr(stds[in_bounds, 1], crb_vals[in_bounds, 1])
    return {
        "in_grid_count": int(np.sum(in_bounds)),
        "total_count": int(pts.shape[0]),
        "flag_ratio": float(flag_ratio),
        "spin": {
            "spearman_rho": float(rho_a.statistic),
            "median_ratio": float(np.median(ratios[:, 0])),
            "p05_ratio": float(np.quantile(ratios[:, 0], 0.05)),
            "min_ratio": float(np.min(ratios[:, 0])),
            "below_flag_count": int(np.sum(ratios[:, 0] < flag_ratio)),
            "below_flag_fraction": float(np.mean(ratios[:, 0] < flag_ratio)),
        },
        "inclination": {
            "spearman_rho": float(rho_i.statistic),
            "median_ratio": float(np.median(ratios[:, 1])),
            "p05_ratio": float(np.quantile(ratios[:, 1], 0.05)),
            "min_ratio": float(np.min(ratios[:, 1])),
            "below_flag_count": int(np.sum(ratios[:, 1] < flag_ratio)),
            "below_flag_fraction": float(np.mean(ratios[:, 1] < flag_ratio)),
        },
        "in_bounds_mask": in_bounds,
        "crb_std": crb_vals,
    }
