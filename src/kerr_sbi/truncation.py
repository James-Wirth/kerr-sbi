from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree
from scipy.special import ndtr, ndtri

from kerr_sbi.edge_study import LikelihoodGrid, Posterior, compare
from kerr_sbi.radius import RadiusMesh, isco_radius
from kerr_sbi.reference_mesh import ImageMesh
from kerr_sbi.study import require, verify_files


def pair_power(distance: np.ndarray, false_alarm: float) -> np.ndarray:
    require(0 < false_alarm < 1 and np.all(distance >= 0), "invalid Gaussian test")
    return ndtr(distance + ndtri(false_alarm))


def extend_mesh(mesh: RadiusMesh, directory: Path, records: list[dict]) -> RadiusMesh:
    points, images = [], []
    for record in records:
        path = directory / f"pair_{record['pair']:02d}.npz"
        verify_files({str(path): record["pair_sha256"]})
        with np.load(path) as f:
            points.append(f["points"])
            images.append(f["images"])
    extra = np.concatenate(points)
    fresh = cKDTree(mesh.points).query(extra)[0] > 1e-10
    return RadiusMesh(
        np.vstack([mesh.points, extra[fresh]]),
        np.vstack([mesh.images, np.concatenate(images)[fresh].reshape(fresh.sum(), -1)]).reshape(
            -1, *mesh.image_shape
        ),
        mesh.bounds,
    )


def isco_mesh(mesh: RadiusMesh) -> ImageMesh:
    face = mesh.points[:, 2] == 0
    return ImageMesh(
        mesh.points[face, :2], mesh.images[face].reshape(-1, *mesh.image_shape), mesh.bounds[:, :2]
    )


def prior_densities(spin: np.ndarray, maximum: float) -> dict[str, np.ndarray]:
    t = (np.arange(len(spin)) + 0.5) / len(spin)
    inner = isco_radius(spin)[:, None]
    require(maximum > inner.max(), "invalid maximum radius")
    radius = inner + t * (maximum - inner)
    densities = {
        "uniform": np.ones_like(radius),
        "log": 1 / radius,
        "beta": np.broadcast_to(t * (1 - t) ** 4, radius.shape),
    }
    return {
        key: weights / weights.mean(axis=1, keepdims=True) for key, weights in densities.items()
    }


def radius_posteriors(
    grid: LikelihoodGrid, y: np.ndarray, maximum: float, batch_size: int = 8
) -> dict[str, Posterior]:
    n = len(grid.spin)
    require(len(grid.half_norm) == n**3 and batch_size >= 1, "expected cubic radius grid")
    densities = prior_densities(grid.spin, maximum)
    obs = y.reshape(len(y), -1) / grid.sigma
    dots = grid.images @ obs.T
    mass = {name: np.empty((len(y), n)) for name in densities}
    logs = {name: np.empty(len(y)) for name in densities}
    residual = np.empty(len(y))
    for start in range(0, len(y), batch_size):
        sl = slice(start, start + batch_size)
        scores = grid.interpolation @ np.ascontiguousarray(dots[:, sl])
        scores -= grid.half_norm[:, None]
        best = scores.max(axis=0)
        residual[sl] = np.sum(obs[sl] ** 2, axis=1) - 2 * best
        scores -= best
        np.exp(scores, out=scores)
        integrated = scores.reshape(n, n, n, -1).sum(axis=1)
        for key, density in densities.items():
            weights = np.einsum("atb,at->ba", integrated, density)
            total = weights.sum(axis=1)
            mass[key][sl] = weights / total[:, None]
            logs[key][sl] = best + np.log(total / len(scores))
    posteriors = {}
    for name, m in mass.items():
        mean = m @ grid.spin
        std = np.sqrt((m * (grid.spin - mean[:, None]) ** 2).sum(1))
        posteriors[name] = Posterior(m, mean, std, logs[name], residual, np.empty((len(y), 0)))
    return posteriors


def posterior_point(
    grid: LikelihoodGrid, image: np.ndarray, bounds: np.ndarray, rng: np.random.Generator
) -> np.ndarray:
    scores = grid.interpolation @ (grid.images @ image.ravel() / grid.sigma) - grid.half_norm
    weights = np.exp(scores - scores.max())
    n = len(grid.spin)
    shape = (n,) * bounds.shape[1]
    require(len(weights) == np.prod(shape), "incorrect support dimension")
    cell = np.unravel_index(rng.choice(len(weights), p=weights / weights.sum()), shape)
    return bounds[0] + (cell + rng.random(len(shape))) * (bounds[1] - bounds[0]) / n


def screen_change(
    first: tuple[Posterior, Posterior], second: tuple[Posterior, Posterior], cutoffs: dict
) -> np.ndarray:
    passed = np.ones(len(first[0].mass), dtype=bool)
    for a, b in zip(first, second, strict=True):
        for key, delta in compare(a, b).items():
            passed &= delta <= cutoffs[key]
    return passed


def bootstrap_contrast(
    values: np.ndarray, baseline: int, target: int, repeats: int, seed: int
) -> dict:
    require(values.ndim == 3 and len(values) > 1, "expected pair, fraction, draw")
    delta = values[:, target].astype(float) - values[:, baseline]
    pairs, draws = delta.shape
    indices = np.random.default_rng(seed).integers(draws, size=(repeats, pairs, draws))
    sampled = delta[np.arange(pairs)[:, None], indices].mean(axis=(1, 2))
    leave_out = (delta.sum() - delta.sum(axis=1)) / ((pairs - 1) * draws)
    return dict(
        change=float(delta.mean()),
        ci95=np.quantile(sampled, [0.025, 0.975]).tolist(),
        leave_one_out=[float(leave_out.min()), float(leave_out.max())],
    )
