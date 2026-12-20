import numpy as np

from kerr_sbi.calibration import (
    compute_sbc_ranks,
    crb_width_comparison,
    expected_marginal_coverage,
    tarp_coverage,
)


def synthetic_gaussian_posteriors(
    seed: int,
    num_obs: int,
    num_draws: int,
    true_corr: float,
    model_scale: float,
    model_corr: float,
) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    means = rng.normal(0.0, 2.0, size=(num_obs, 2))
    cov_true = np.array([[1.0, true_corr], [true_corr, 1.0]])
    cov_model = (model_scale**2) * np.array([[1.0, model_corr], [model_corr, 1.0]])
    l_true = np.linalg.cholesky(cov_true)
    l_model = np.linalg.cholesky(cov_model)
    truth = means + rng.normal(size=(num_obs, 2)) @ l_true.T
    draws = means[None, :, :] + rng.normal(size=(num_draws, num_obs, 2)) @ l_model.T
    return draws, truth


def test_sbc_and_tarp_calibrated_posterior():
    draws, truth = synthetic_gaussian_posteriors(
        seed=1, num_obs=1200, num_draws=199, true_corr=0.6, model_scale=1.0, model_corr=0.6
    )
    sbc = compute_sbc_ranks(draws, truth, bins=20)
    assert sbc["per_dim"][0]["ks_pvalue"] > 0.01
    assert sbc["per_dim"][1]["ks_pvalue"] > 0.01
    cov = expected_marginal_coverage(draws, truth)
    assert max(cov["max_abs_error"]) < 0.04
    tarp = tarp_coverage(draws, truth, seed=2, num_trials=60)
    assert tarp["ecp_max_abs_error"] < 0.03
    assert tarp["central_max_abs_error"] < 0.03


def test_tarp_distinguishes_over_and_under_confidence():
    over_draws, over_truth = synthetic_gaussian_posteriors(
        seed=3, num_obs=800, num_draws=199, true_corr=0.0, model_scale=0.5, model_corr=0.0
    )
    under_draws, under_truth = synthetic_gaussian_posteriors(
        seed=4, num_obs=800, num_draws=199, true_corr=0.0, model_scale=2.0, model_corr=0.0
    )
    over = tarp_coverage(over_draws, over_truth, seed=5, num_trials=40)
    under = tarp_coverage(under_draws, under_truth, seed=6, num_trials=40)
    assert over["central_signed_mean_error"] < -0.1
    assert under["central_signed_mean_error"] > 0.1


def test_tarp_detects_joint_correlation_mismatch_when_marginals_are_calibrated():
    draws, truth = synthetic_gaussian_posteriors(
        seed=7, num_obs=1200, num_draws=199, true_corr=0.85, model_scale=1.0, model_corr=-0.85
    )
    cov = expected_marginal_coverage(draws, truth)
    assert max(cov["max_abs_error"]) < 0.04
    tarp = tarp_coverage(draws, truth, seed=8, num_trials=60)
    assert tarp["central_max_abs_error"] > 0.05


def test_crb_width_comparison_flags_tight_posteriors():
    spins = np.array([0.0, 1.0])
    incls = np.array([10.0, 80.0])
    marginal = np.ones((1, 2, 2, 2))
    marginal[0, :, :, 0] = 0.1
    marginal[0, :, :, 1] = 5.0
    grid = {
        "noise_levels": np.array([20.0]),
        "spins": spins,
        "inclinations_deg": incls,
        "marginal_std": marginal,
    }
    truth = np.array([[0.2, 20.0], [0.5, 50.0], [0.8, 70.0], [0.9, 85.0]])
    stds = np.array([[0.05, 5.5], [0.10, 6.0], [0.12, 3.0], [0.01, 1.0]])
    result = crb_width_comparison(stds, truth, grid, sigma_n=20.0, flag_ratio=0.7)
    assert result["in_grid_count"] == 3
    assert result["spin"]["below_flag_count"] == 1
    assert result["inclination"]["below_flag_count"] == 1
