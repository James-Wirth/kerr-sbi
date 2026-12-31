from itertools import product

import numpy as np
import pytest
from scipy.special import logsumexp, ndtr

from kerr_sbi.edge_study import LikelihoodGrid, Posterior, apertures, compare, diagnose, profile
from kerr_sbi.radius import RadiusMesh, quadrature_points
from kerr_sbi.reference_mesh import ImageMesh, midpoint_points


def test_taper() -> None:
    r = np.array([1.0, 2.0, 3.0])
    np.testing.assert_array_equal(profile(r, 2.0, 0.0), [0, 1, 1])
    np.testing.assert_allclose(profile(r, 2.0, 1.0), [1 / (1 + np.e), 0.5, np.e / (1 + np.e)])
    with pytest.raises(ValueError):
        profile(r, 2.0, -1.0)


@pytest.mark.parametrize("dimensions", [2, 3])
def test_sparse_quadrature(dimensions: int) -> None:
    rng = np.random.default_rng(204)
    shape = (6, 6)
    points = np.array(list(product([0.0, 1.0], repeat=dimensions)))
    images = rng.normal(size=(len(points), *shape))
    bounds = points[[0, -1]]
    observations = rng.normal(size=(5, *shape))
    n = 6
    sigma = 2.0
    if dimensions == 3:
        mesh = RadiusMesh(points, images, bounds)
        _, grid = quadrature_points(bounds, [n] * 3)
    else:
        mesh = ImageMesh(points, images, bounds)
        _, _, grid = midpoint_points(bounds, n)
    masks = apertures(shape, [1, 3])
    np.testing.assert_allclose(masks @ masks.T, np.eye(2))
    stats = LikelihoodGrid(mesh, n, sigma, masks).evaluate(observations, 2)
    residual = (observations[:, None] - mesh.interpolate(grid)[None]) / sigma
    squared = np.square(residual).sum((2, 3))
    score = -squared / 2
    z = logsumexp(score, axis=1)
    weights = np.exp(score - z[:, None])
    np.testing.assert_allclose(stats.residual, squared.min(1))
    np.testing.assert_allclose(stats.mass, weights.reshape(len(z), n, -1).sum(2))
    offset = np.square(observations / sigma).sum((1, 2)) / 2
    np.testing.assert_allclose(stats.log_evidence, z - np.log(len(grid)) + offset)
    distance = np.abs(residual.reshape(len(z), len(grid), -1) @ masks.T)
    np.testing.assert_allclose(stats.predictive, (weights[:, :, None] * 2 * ndtr(-distance)).sum(1))


def test_uniform_likelihood_and_normalized_evidence() -> None:
    def posterior(d: int, n: int) -> Posterior:
        nodes = np.array(list(product([0.0, 1.0], repeat=d)))
        mesh = (ImageMesh if d == 2 else RadiusMesh)(
            nodes, np.ones((len(nodes), 3, 3)), nodes[[0, -1]]
        )
        return LikelihoodGrid(mesh, n, 1).evaluate(np.ones((1, 3, 3)))

    fixed = posterior(2, 4)
    free = posterior(3, 8)
    np.testing.assert_allclose(fixed.log_evidence, free.log_evidence)
    np.testing.assert_allclose(compare(fixed, free)["cdf"], 0, atol=1e-12)
    summary = free.summarize(np.array([0.0, 1.0]))
    np.testing.assert_allclose([summary["lo"][0], summary["hi"][0]], [0.05, 0.95])
    np.testing.assert_allclose(summary["kl"], 0, atol=1e-12)


def test_misses_separate_endpoints_and_alarms() -> None:
    mass = np.zeros((6, 10))
    mass[:, 0] = 1.0
    tail = np.ones((6, 2))
    tail[3, 1] = 0.001
    fixed = Posterior(
        mass, np.full(6, 0.05), np.full(6, 0.01), np.zeros(6), np.array([1, 1, 1, 1, 1e5, 1]), tail
    )
    free = Posterior(
        mass, fixed.mean, fixed.std, np.array([0, 0, 3, 0, 0, 0]), fixed.residual, tail
    )
    result = diagnose(
        fixed,
        free,
        np.array([0, 0.6, 0.6, 0.6, 0.6, 1]),
        np.array([0.0, 1.0]),
        4096,
        dict(tail=0.01, narrow=0.5, bayes_factor=10),
    )
    np.testing.assert_array_equal(result["narrow_miss"], [0, 1, 1, 1, 1, 0])
    np.testing.assert_array_equal(result["silent_miss"], [0, 1, 0, 0, 0, 0])
