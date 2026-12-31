from dataclasses import dataclass
from itertools import product

import numpy as np
from scipy.sparse import csr_matrix
from scipy.special import expit, ndtr, xlogy
from scipy.stats import chi2

from kerr_sbi.obs_model import preprocess
from kerr_sbi.radius import RadiusMesh, physical_radius, quadrature_points
from kerr_sbi.reference_mesh import ImageMesh, midpoint_points
from kerr_sbi.study import require
from kerr_sbi.transfer import Transfer


def profile(radius: np.ndarray, center: float, width: float) -> np.ndarray:
    require(np.isfinite([center, width]).all() and width >= 0, "invalid taper")
    if width == 0:
        return (radius >= center).astype(float)
    return expit((radius - center) / width)


def transfer_image(geometry: Transfer, intensity: np.ndarray, cfg: dict) -> np.ndarray:
    gray = geometry.pixels(intensity)
    return preprocess(np.repeat(gray[:, :, None], 3, axis=2), cfg)


def injections(
    geometry: Transfer, sharp: np.ndarray, points: np.ndarray, cfg: dict, options: dict
) -> tuple[list[dict], np.ndarray, float]:
    sigma = cfg["observation"]["sigma_n"]
    indices = options["taper"]["indices"]
    intensities = {q: geometry.intensity(q) for q in indices}
    q0 = cfg["emission"]["emissivity_index"]
    control = transfer_image(geometry, geometry.intensity(q0), cfg)
    delta = float(np.linalg.norm(control - sharp[0]) / sigma)
    samples = geometry.samples
    valid = samples["radius_valid"].astype(bool)
    radii = physical_radius(points, options["radius_max"])
    rows = []
    images = []
    for point, center, direct in zip(points, radii, sharp, strict=True):
        row = dict(fraction=point[2], radius=center)
        rows.append(dict(**row, family="sharp", width=0.0, q=q0))
        images.append(direct)
        if point[2] not in options["taper"]["fractions"]:
            continue
        for width, q in product(options["taper"]["widths"], indices):
            multiplier = np.zeros(len(samples))
            multiplier[valid] = profile(samples["radius"][valid], center, width)
            images.append(transfer_image(geometry, intensities[q] * multiplier, cfg))
            rows.append(dict(**row, family="taper", width=width, q=q))
    return rows, np.asarray(images, dtype=float), delta


def apertures(shape: tuple[int, int], edges: list[float]) -> np.ndarray:
    y, x = np.indices(shape)
    r = np.hypot(x - (shape[1] - 1) / 2, y - (shape[0] - 1) / 2)
    masks = np.stack([(r >= lo) & (r < hi) for lo, hi in zip([0, *edges[:-1]], edges, strict=True)])
    norms = np.sqrt(masks.sum((1, 2)))
    require(np.all(norms > 0), "empty aperture")
    return masks.reshape(len(edges), -1) / norms[:, None]


@dataclass
class Posterior:
    mass: np.ndarray
    mean: np.ndarray
    std: np.ndarray
    log_evidence: np.ndarray
    residual: np.ndarray
    predictive: np.ndarray

    def summarize(self, bounds: np.ndarray) -> dict[str, np.ndarray]:
        n = self.mass.shape[1]
        edges = np.linspace(*bounds, n + 1)
        quantiles = np.array(
            [np.interp([0.05, 0.95], np.r_[0.0, row.cumsum()], edges) for row in self.mass]
        )
        return dict(
            mean=self.mean,
            std=self.std,
            lo=quantiles[:, 0],
            hi=quantiles[:, 1],
            kl=xlogy(self.mass, self.mass * n).sum(1),
            log_evidence=self.log_evidence,
        )


class LikelihoodGrid:
    def __init__(
        self, mesh: ImageMesh | RadiusMesh, n: int, sigma: float, masks: np.ndarray | None = None
    ) -> None:
        require(sigma > 0 and n >= 2, "invalid grid")
        if isinstance(mesh, RadiusMesh):
            axes, points = quadrature_points(mesh.bounds, [n] * 3)
            self.spin = axes[0]
        else:
            self.spin, _, points = midpoint_points(mesh.bounds, n)
        simplex, weights = mesh.weights(points)
        vertices = mesh.triangulation.simplices[simplex]
        self.interpolation = csr_matrix(
            (weights.ravel(), vertices.ravel(), np.arange(0, weights.size + 1, weights.shape[1])),
            shape=(len(points), len(mesh.points)),
        )
        self.half_norm = np.einsum("ni,nij,nj->n", weights, mesh.gram[simplex], weights) / (
            2 * sigma**2
        )
        self.images = mesh.images / sigma
        self.sigma = sigma
        self.masks = masks
        if masks is not None:
            self.projection = self.interpolation @ (self.images @ masks.T)

    def evaluate(self, observations: np.ndarray, batch_size: int = 24) -> Posterior:
        y = observations.reshape(len(observations), -1) / self.sigma
        require(np.isfinite(y).all() and y.shape[1] == self.images.shape[1], "invalid images")
        n = len(self.spin)
        mass = np.empty((len(y), n))
        log_evidence = np.empty(len(y))
        residual = np.empty(len(y))
        predictive = np.empty((len(y), 0 if self.masks is None else len(self.masks)))
        dots = self.images @ y.T
        for start in range(0, len(y), batch_size):
            section = slice(start, start + batch_size)
            group = y[section]
            scores = self.interpolation @ np.ascontiguousarray(dots[:, section])
            scores -= self.half_norm[:, None]
            best = scores.max(axis=0)
            residual[section] = np.einsum("ij,ij->i", group, group) - 2 * best
            scores -= best
            np.exp(scores, out=scores)
            m = scores.reshape(n, -1, len(group)).sum(axis=1).T
            total = m.sum(1)
            mass[section] = m / total[:, None]
            log_evidence[section] = best + np.log(total / len(scores))
            if self.masks is not None:
                for k, observed in enumerate(self.masks @ group.T):
                    distance = np.abs(self.projection[:, k, None] - observed)
                    predictive[section, k] = (scores * (2 * ndtr(-distance))).sum(0) / total
        mean = mass @ self.spin
        std = np.sqrt((mass * (self.spin - mean[:, None]) ** 2).sum(1))
        return Posterior(mass, mean, std, log_evidence, residual, predictive)


def compare(first: Posterior, final: Posterior) -> dict[str, np.ndarray]:
    m = first.mass.shape[1]
    require(final.mass.shape[1] % m == 0, "incompatible grids")
    restricted = final.mass.reshape(len(final.mass), m, -1).sum(2)
    scale = np.maximum(final.std, np.finfo(float).eps)
    return dict(
        cdf=np.abs((first.mass - restricted).cumsum(1)).max(1),
        mean=np.abs(first.mean - final.mean) / scale,
        width=np.abs(first.std - final.std) / scale,
        log_evidence=np.abs(first.log_evidence - final.log_evidence),
    )


def diagnose(
    isco: Posterior,
    free: Posterior,
    truth: np.ndarray,
    bounds: np.ndarray,
    pixels: int,
    settings: dict,
) -> dict[str, np.ndarray]:
    values = {}
    for name, posterior in (("isco", isco), ("free", free)):
        summary = posterior.summarize(bounds)
        summary["covered"] = (truth >= summary["lo"]) & (truth <= summary["hi"])
        values.update({f"{name}_{key}": v for key, v in summary.items()})
    values["log_bf"] = free.log_evidence - isco.log_evidence
    values["chi2"] = isco.residual
    values["center_tail"], values["annulus_tail"] = isco.predictive.T
    values["bf_alarm"] = values["log_bf"] > np.log(settings["bayes_factor"])
    values["residual_alarm"] = isco.residual > chi2.isf(settings["tail"], pixels)
    values["spatial_alarm"] = isco.predictive.min(1) < settings["tail"]
    values["alarm"] = values["bf_alarm"] | values["residual_alarm"] | values["spatial_alarm"]
    values["interior"] = (truth > bounds[0]) & (truth < bounds[1])
    prior_std = (bounds[1] - bounds[0]) / np.sqrt(12)
    values["narrow_miss"] = (
        values["interior"] & ~values["isco_covered"] & (isco.std < settings["narrow"] * prior_std)
    )
    values["silent_miss"] = values["narrow_miss"] & ~values["alarm"]
    return values
