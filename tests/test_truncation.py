from itertools import product

import numpy as np
import pytest
from scipy.special import logsumexp

from kerr_sbi.edge_study import LikelihoodGrid
from kerr_sbi.radius import RadiusMesh, quadrature_points
from kerr_sbi.truncation import (
    bootstrap_contrast,
    pair_power,
    posterior_point,
    prior_densities,
    radius_posteriors,
    screen_change,
)


def test_prior_normalization() -> None:
    spin = np.linspace(0, 0.98, 20)
    priors = prior_densities(spin, 8.0)
    for p in priors.values():
        np.testing.assert_allclose(p.mean(1), 1)
    assert priors["log"][-1, 0] > priors["log"][0, 0]
    assert priors["beta"][0].argmax() in (3, 4)


def test_multiple_prior_quadrature() -> None:
    rng = np.random.default_rng(8)
    points = np.array(list(product([0.0, 0.98], [0.0, 1.0], [0.0, 1.0])))
    bounds = points[[0, -1]]
    mesh = RadiusMesh(points, rng.normal(size=(8, 3, 3)), bounds)
    n = 7
    grid = LikelihoodGrid(mesh, n, 1.0)
    y = rng.normal(size=(5, 3, 3))
    results = radius_posteriors(grid, y, 8.0, batch_size=3)
    _, locations = quadrature_points(bounds, [n] * 3)
    loglike = mesh.log_likelihood(locations, y, 1.0).reshape(-1, n, n, n)
    for name, p in prior_densities(grid.spin, 8.0).items():
        weighted = loglike + np.log(p[:, None, :])
        normalizer = logsumexp(weighted, axis=(1, 2, 3))
        np.testing.assert_allclose(results[name].log_evidence, normalizer - 3 * np.log(n))
        np.testing.assert_allclose(
            results[name].mass, np.exp(logsumexp(weighted, axis=(2, 3)) - normalizer[:, None])
        )
    expected = grid.evaluate(y)
    np.testing.assert_allclose(results["uniform"].mass, expected.mass)
    checks = dict(cdf=1e-8, mean=1e-8, width=1e-8, log_evidence=1e-8)
    assert screen_change((expected, expected), (expected, results["uniform"]), checks).all()
    point = posterior_point(grid, y[0], bounds, rng)
    assert (point > bounds[0]).all() and (point < bounds[1]).all()


def test_power_and_paired_sampling() -> None:
    power = pair_power(np.array([0.0, 1.6448536269514722, 10.0]), 0.05)
    np.testing.assert_allclose(power, [0.05, 0.5, 1.0])
    with pytest.raises(ValueError):
        pair_power(np.array([-1.0]), 0.05)
    z = np.zeros((3, 2, 10), bool)
    z[0, 1] = True
    result = bootstrap_contrast(z, 0, 1, 1000, 124)
    np.testing.assert_allclose(result["ci95"], [1 / 3, 1 / 3])
    assert result["leave_one_out"] == [0.0, 0.5]
