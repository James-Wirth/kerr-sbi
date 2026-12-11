import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes
from matplotlib.colors import BoundaryNorm, LinearSegmentedColormap
from matplotlib.gridspec import GridSpec
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator
from scipy.interpolate import RegularGridInterpolator
from scipy.ndimage import gaussian_filter
from scipy.stats import spearmanr

from kerr_sbi.study import PROJECT_ROOT

ROOT = PROJECT_ROOT
SIGMA_N = 20.0
A_MAX = 0.98
I_LO, I_HI = 5.0, 80.0
C_LO = float(np.cos(np.radians(I_HI)))
C_HI = float(np.cos(np.radians(I_LO)))
CAMERA_R = 85.0
FOV_DEG = 22.0
IMAGE_PX = 64
REFERENCE_SHOWCASE = (14, 7, 5)
FIG_WIDTH = 7.2

INK = "#1D1D1F"
SOFT_INK = "#4A4A4F"
MUTED = "#86868B"
HAIRLINE = "#C7C7CC"
FAINT = "#ECECEF"
NPE = "#D2693C"
EXACT = "#26406E"
PRIOR = "#A1A1A6"

SEQUENTIAL = LinearSegmentedColormap.from_list(
    "kerr_sequential",
    ["#E8F0ED", "#D0E3DC", "#A6CCC2", "#6DAAA0", "#3E8580", "#1E5F62", "#0D3B42"],
)


def configure_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Helvetica Neue", "Helvetica", "Arial", "DejaVu Sans"],
            "mathtext.fontset": "custom",
            "mathtext.rm": "Helvetica Neue",
            "mathtext.it": "Helvetica Neue:italic",
            "mathtext.bf": "Helvetica Neue:bold",
            "mathtext.sf": "Helvetica Neue",
            "mathtext.cal": "Helvetica Neue:italic",
            "font.size": 7.0,
            "axes.titlesize": 7.5,
            "axes.titleweight": "normal",
            "axes.titlepad": 5.0,
            "axes.labelsize": 7.0,
            "axes.labelpad": 3.0,
            "axes.labelcolor": INK,
            "axes.edgecolor": SOFT_INK,
            "axes.linewidth": 0.5,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": False,
            "xtick.color": SOFT_INK,
            "ytick.color": SOFT_INK,
            "xtick.labelcolor": INK,
            "ytick.labelcolor": INK,
            "xtick.labelsize": 6.5,
            "ytick.labelsize": 6.5,
            "xtick.major.width": 0.5,
            "ytick.major.width": 0.5,
            "xtick.major.size": 2.5,
            "ytick.major.size": 2.5,
            "xtick.major.pad": 2.0,
            "ytick.major.pad": 2.0,
            "xtick.direction": "out",
            "ytick.direction": "out",
            "lines.solid_capstyle": "round",
            "legend.fontsize": 6.5,
            "legend.frameon": False,
            "legend.handlelength": 1.6,
            "legend.handletextpad": 0.5,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "savefig.facecolor": "white",
            "savefig.bbox": "tight",
            "savefig.pad_inches": 0.04,
        }
    )


def save_figure(fig: plt.Figure, out_dir: Path, stem: str, dpi: int, pdf: bool) -> None:
    fig.savefig(out_dir / f"{stem}.png", dpi=dpi)
    if pdf:
        fig.savefig(out_dir / f"{stem}.pdf")
    plt.close(fig)


def panel_label(
    ax: Axes, letter: str, x: float = -0.02, y: float = 1.0, offset: float = 5.0
) -> None:
    ax.annotate(
        letter,
        xy=(x, y),
        xycoords="axes fraction",
        xytext=(0.0, offset),
        textcoords="offset points",
        fontsize=9.0,
        fontweight="bold",
        color=INK,
        ha="right",
        va="baseline",
    )


def panel_title(ax: Axes, text: str) -> None:
    ax.set_title(text, loc="left", color=INK, x=0.0)


def hpd_levels(mass: np.ndarray, levels: list[float]) -> list[float]:
    flat = np.sort(mass.ravel())[::-1]
    cum = np.cumsum(flat) / flat.sum()
    return sorted(
        float(flat[min(int(np.searchsorted(cum, level)), len(flat) - 1)]) for level in levels
    )


def binned_quantiles(
    x: np.ndarray, y: np.ndarray, edges: np.ndarray, levels: list[float], minimum: int = 15
) -> tuple[np.ndarray, np.ndarray]:
    centers, rows = [], []
    for lo, hi in zip(edges[:-1], edges[1:], strict=True):
        sel = (x >= lo) & (x < hi)
        if sel.sum() >= minimum:
            centers.append(float(np.median(x[sel])))
            rows.append(np.quantile(y[sel], levels))
    return np.asarray(centers), np.asarray(rows).T


def quantile_bands(ax: Axes, x: np.ndarray, y: np.ndarray, edges: np.ndarray) -> None:
    centers, (q05, q16, q84, q95) = binned_quantiles(x, y, edges, [0.05, 0.16, 0.84, 0.95])
    ax.fill_between(centers, q05, q95, color=INK, alpha=0.06, lw=0, zorder=0.5)
    ax.fill_between(centers, q16, q84, color=INK, alpha=0.09, lw=0, zorder=0.6)


def showcase_cases(summary: dict) -> list[int]:
    return sorted(REFERENCE_SHOWCASE, key=lambda k: summary["cases"][k]["truth"][1])


def degree_label(value: float) -> str:
    return f"{value:.0f}°"


def render_synthetic_observations(
    crb: dict[str, np.ndarray], out_dir: Path, dpi: int, pdf: bool
) -> None:
    spins, incls = crb["spins"], crb["inclinations_deg"]
    picks = [(0, 1), (7, 1), (0, 7), (7, 7)]
    rng = np.random.default_rng(7)
    cleans = [crb["centers"][ia, ii] for ia, ii in picks]
    noisies = [img + SIGMA_N * rng.standard_normal(img.shape) for img in cleans]
    stretch = 0.5
    clean_vmax = max(float(np.arcsinh(img / stretch).max()) for img in cleans)

    fig = plt.figure(figsize=(FIG_WIDTH, 3.8))
    gs = GridSpec(
        2,
        6,
        figure=fig,
        width_ratios=[1.0, 1.0, 0.09, 1.0, 1.0, 0.07],
        wspace=0.05,
        hspace=0.045,
        left=0.085,
        right=0.925,
        top=0.82,
        bottom=0.02,
    )
    columns = [0, 1, 3, 4]
    top_axes, bottom_axes = [], []
    clean_image = noisy_image = None
    for col, clean, noisy in zip(columns, cleans, noisies, strict=True):
        ax_top = fig.add_subplot(gs[0, col])
        ax_bottom = fig.add_subplot(gs[1, col])
        clean_image = ax_top.imshow(
            np.arcsinh(clean / stretch),
            cmap="magma",
            vmin=0.0,
            vmax=clean_vmax,
            interpolation="nearest",
        )
        noisy_image = ax_bottom.imshow(
            noisy / SIGMA_N, cmap="Greys_r", vmin=-2.5, vmax=2.5, interpolation="nearest"
        )
        for ax in (ax_top, ax_bottom):
            ax.set_xticks([])
            ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_visible(False)
        top_axes.append(ax_top)
        bottom_axes.append(ax_bottom)

    for ax, (ia, _) in zip(top_axes, picks, strict=True):
        ax.set_title(rf"$a$ = {spins[ia]:.2f}", color=INK, pad=4)

    fov_m = 2.0 * CAMERA_R * np.tan(np.radians(0.5 * FOV_DEG))
    bar_px = 10.0 / fov_m * IMAGE_PX
    top_axes[0].plot([4.0, 4.0 + bar_px], [59.0, 59.0], color="white", lw=1.2)
    top_axes[0].text(
        4.0 + 0.5 * bar_px, 57.0, r"10 $M$", color="white", fontsize=6.5, ha="center", va="bottom"
    )
    for ax, label in (
        (top_axes[0], "Noiseless\nimage $x$"),
        (bottom_axes[0], "Observation\n" + r"$x_{\mathrm{obs}}$, $\sigma_n$ = 20"),
    ):
        ax.text(
            -0.08,
            0.5,
            label,
            transform=ax.transAxes,
            rotation=90,
            ha="right",
            va="center",
            fontsize=7.0,
            color=INK,
            linespacing=1.3,
        )

    for (left, right), (_, ii) in (((0, 1), picks[0]), ((2, 3), picks[2])):
        b0 = top_axes[left].get_position()
        b1 = top_axes[right].get_position()
        y_line = b0.y1 + 0.075
        fig.add_artist(
            Line2D(
                [b0.x0, b1.x1],
                [y_line, y_line],
                transform=fig.transFigure,
                color=HAIRLINE,
                lw=0.6,
            )
        )
        view = "near face-on" if incls[ii] < 45 else "near edge-on"
        fig.text(
            0.5 * (b0.x0 + b1.x1),
            y_line + 0.012,
            rf"$i$ = {degree_label(incls[ii])}  ({view})",
            ha="center",
            va="bottom",
            fontsize=7.5,
            color=INK,
        )

    for row, image, label, ticks in (
        (0, clean_image, r"asinh$(x\,/\,0.5)$", [0, 2, 4]),
        (1, noisy_image, r"$x_{\mathrm{obs}}\,/\,\sigma_n$", [-2, 0, 2]),
    ):
        host = gs[row, 5].subgridspec(3, 1, height_ratios=[0.12, 0.76, 0.12])
        cax = fig.add_subplot(host[1])
        cbar = fig.colorbar(image, cax=cax, ticks=ticks)
        cbar.outline.set_visible(False)
        cbar.ax.tick_params(labelsize=6.0, length=2.0, width=0.4, color=SOFT_INK)
        cbar.set_label(label, fontsize=6.5, color=INK, labelpad=3)

    save_figure(fig, out_dir, "synthetic-observations", dpi, pdf)


def smooth_field(
    spins: np.ndarray, incls: np.ndarray, values: np.ndarray, log: bool, resolution: int = 240
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    field = np.log(values) if log else values
    interp = RegularGridInterpolator((spins, incls), field, method="cubic")
    fine_a = np.linspace(spins[0], spins[-1], resolution)
    fine_i = np.linspace(incls[0], incls[-1], resolution)
    mesh_a, mesh_i = np.meshgrid(fine_a, fine_i, indexing="ij")
    out = interp(np.stack([mesh_a.ravel(), mesh_i.ravel()], axis=-1)).reshape(mesh_a.shape)
    return fine_a, fine_i, np.exp(out) if log else out


def render_fisher_information(
    crb: dict[str, np.ndarray], out_dir: Path, dpi: int, pdf: bool
) -> None:
    spins, incls = crb["spins"], crb["inclinations_deg"]
    scale = SIGMA_N / crb["noise_levels"][0]
    marginal = crb["marginal_std"][0] * scale
    conditional = crb["conditional_std"][0] * scale
    ratio = marginal[..., 0] / conditional[..., 0]

    panels = [
        (
            marginal[..., 0],
            True,
            [0.01, 0.02, 0.03, 0.05, 0.07, 0.1, 0.15, 0.2, 0.3],
            [0.02, 0.05, 0.1, 0.2],
            "Spin precision",
            r"$\sigma_a^{\mathrm{CRB}}$",
            "{:.2f}",
            True,
        ),
        (
            marginal[..., 1],
            True,
            [2.0, 3.0, 4.0, 5.0, 6.0, 8.0, 10.0, 12.0, 16.0],
            [3.0, 5.0, 8.0, 12.0],
            "Inclination precision",
            r"$\sigma_i^{\mathrm{CRB}}$ (deg)",
            "{:.0f}°",
            True,
        ),
        (
            ratio,
            False,
            [1.0, 1.04, 1.08, 1.12, 1.16],
            [1.04, 1.08, 1.12],
            "Spin–inclination coupling",
            r"$\sigma_a^{\mathrm{joint}}\,/\,\sigma_a^{\mathrm{known}\ i}$",
            "{:.2f}",
            False,
        ),
    ]

    fig = plt.figure(figsize=(FIG_WIDTH, 2.85))
    gs = GridSpec(
        2,
        3,
        figure=fig,
        height_ratios=[0.04, 1.0],
        hspace=0.1,
        wspace=0.26,
        left=0.07,
        right=0.985,
        top=0.84,
        bottom=0.12,
    )
    for idx, (values, log, bounds, line_levels, title, clabel, fmt, reverse) in enumerate(panels):
        ax = fig.add_subplot(gs[1, idx])
        cax = fig.add_subplot(gs[0, idx])
        fa, fi, field = smooth_field(spins, incls, values, log)
        field = np.clip(field, bounds[0], bounds[-1])
        cmap = SEQUENTIAL.reversed() if reverse else SEQUENTIAL
        norm = BoundaryNorm(bounds, cmap.N)
        filled = ax.contourf(fi, fa, field, levels=bounds, cmap=cmap, norm=norm)
        ax.contour(fi, fa, field, levels=line_levels, colors=["white"], linewidths=0.5, alpha=0.8)
        ax.set_xlim(incls[0], incls[-1])
        ax.set_ylim(spins[0], spins[-1])
        ax.set_xticks([10, 30, 50, 70])
        ax.set_xticklabels([degree_label(v) for v in (10, 30, 50, 70)])
        ax.set_yticks([0.2, 0.4, 0.6, 0.8])
        ax.set_xlabel(r"Inclination $i$")
        if idx == 0:
            ax.set_ylabel(r"Spin $a$")
        for spine in ax.spines.values():
            spine.set_visible(False)
        ax.tick_params(length=0)

        cbar = fig.colorbar(filled, cax=cax, orientation="horizontal", ticks=line_levels)
        cbar.outline.set_visible(False)
        cbar.ax.xaxis.set_ticks_position("top")
        cbar.ax.set_xticklabels([fmt.format(v) for v in line_levels])
        cbar.ax.tick_params(labelsize=6.0, length=1.8, width=0.4, pad=1.5)
        title_text = cax.text(
            0.0,
            4.6,
            title + "   ",
            transform=cax.transAxes,
            ha="left",
            va="baseline",
            fontsize=7.5,
            color=INK,
        )
        cax.annotate(
            clabel,
            xycoords=title_text,
            xy=(1.0, 0.0),
            ha="left",
            va="bottom",
            fontsize=7.0,
            color=SOFT_INK,
        )
        panel_label(cax, "abc"[idx], x=-0.04, y=4.6, offset=0.0)

    save_figure(fig, out_dir, "fisher-information", dpi, pdf)


def render_neural_posterior(
    crb: dict[str, np.ndarray], pilot_path: Path, out_dir: Path, dpi: int, pdf: bool
) -> None:
    spins, incls = crb["spins"], crb["inclinations_deg"]
    scale = SIGMA_N / crb["noise_levels"][0]
    marginal = crb["marginal_std"][0] * scale

    data = np.load(pilot_path)
    draws, truth = data["theta"].astype(float), data["truth_theta"]
    mean, std = draws.mean(0), draws.std(0)
    lo, hi = np.quantile(draws, [0.05, 0.95], axis=0)
    covered = (truth >= lo) & (truth <= hi)
    spin_rmse = float(np.sqrt(np.mean((mean[:, 0] - truth[:, 0]) ** 2)))
    prior_mean = 0.5 * A_MAX

    bins = [5, 30, 45, 65, 80]
    labels, npe_rmse, prior_rmse, coverage = [], [], [], []
    for b0, b1 in zip(bins[:-1], bins[1:], strict=True):
        sel = (truth[:, 1] >= b0) & (truth[:, 1] < b1)
        labels.append(f"{b0}–{b1}°")
        npe_rmse.append(float(np.sqrt(np.mean((mean[sel, 0] - truth[sel, 0]) ** 2))))
        prior_rmse.append(float(np.sqrt(np.mean((prior_mean - truth[sel, 0]) ** 2))))
        coverage.append(float(covered[sel, 0].mean()))

    interp_a = RegularGridInterpolator((spins, incls), marginal[..., 0])
    inside = (
        (truth[:, 0] >= spins[0])
        & (truth[:, 0] <= spins[-1])
        & (truth[:, 1] >= incls[0])
        & (truth[:, 1] <= incls[-1])
    )
    fisher_a = interp_a(truth[inside])
    npe_a = std[inside, 0]
    rho = float(spearmanr(npe_a, fisher_a).statistic)
    median_ratio = float(np.median(npe_a / fisher_a))

    fig = plt.figure(figsize=(FIG_WIDTH, 2.55))
    gs = GridSpec(1, 3, figure=fig, wspace=0.42, left=0.065, right=0.985, top=0.86, bottom=0.17)

    ax = fig.add_subplot(gs[0, 0])
    ax.plot([0, A_MAX], [0, A_MAX], color=MUTED, lw=0.9, ls=(0, (4, 2)), zorder=3)
    ax.scatter(
        truth[:, 0],
        mean[:, 0],
        s=3.0,
        color=NPE,
        alpha=0.35,
        linewidths=0,
        zorder=2,
        rasterized=True,
    )
    quantile_bands(ax, truth[:, 0], mean[:, 0], np.linspace(0, A_MAX, 11))
    ax.set_xlim(0, A_MAX)
    ax.set_ylim(0, A_MAX)
    ax.set_box_aspect(1)
    ticks = [0.0, 0.25, 0.5, 0.75]
    ax.set_xticks(ticks)
    ax.set_yticks(ticks)
    ax.set_xlabel(r"True spin $a$")
    ax.set_ylabel(r"Posterior mean $\hat{a}$")
    ax.text(
        0.04,
        0.97,
        f"RMSE {spin_rmse:.2f}\n$n$ = {len(truth):,}",
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=6.3,
        color=SOFT_INK,
        linespacing=1.35,
    )
    panel_title(ax, "Spin recovery")
    panel_label(ax, "a", x=-0.2, y=1.0)

    ax = fig.add_subplot(gs[0, 1])
    positions = np.arange(len(labels))
    for x, prior, npe_value, cov in zip(positions, prior_rmse, npe_rmse, coverage, strict=True):
        ax.plot([x, x], [npe_value, prior], color=HAIRLINE, lw=1.2, zorder=1)
        ax.text(
            x + 0.14,
            npe_value,
            f"{100 * cov:.0f}%",
            fontsize=6.0,
            color=SOFT_INK,
            ha="left",
            va="center",
        )
    ax.scatter(
        positions, prior_rmse, s=22, facecolor="white", edgecolor=PRIOR, linewidth=0.9, zorder=3
    )
    ax.scatter(positions, npe_rmse, s=22, color=NPE, linewidth=0, zorder=3)
    ax.set_xticks(positions, labels)
    ax.set_xlim(-0.45, len(labels) - 0.35)
    ax.set_ylim(0.0, 0.34)
    ax.set_yticks([0.0, 0.1, 0.2, 0.3])
    ax.set_xlabel(r"True inclination $i$")
    ax.set_ylabel("Spin RMSE")
    ax.legend(
        handles=[
            Line2D(
                [0],
                [0],
                marker="o",
                lw=0,
                markersize=4.2,
                markerfacecolor="white",
                markeredgecolor=PRIOR,
                markeredgewidth=0.9,
                label="Prior mean",
            ),
            Line2D(
                [0],
                [0],
                marker="o",
                lw=0,
                markersize=4.2,
                color=NPE,
                label="NPE  (label: 90% coverage)",
            ),
        ],
        loc="lower left",
        handletextpad=0.2,
        borderaxespad=0.1,
        labelspacing=0.5,
    )
    ax.set_box_aspect(1)
    panel_title(ax, "Error falls with inclination")
    panel_label(ax, "b", x=-0.2, y=1.0)

    ax = fig.add_subplot(gs[0, 2])
    limit = 0.3
    ax.plot([0, limit], [0, limit], color=MUTED, lw=0.9, ls=(0, (4, 2)), zorder=3)
    ax.scatter(
        fisher_a,
        npe_a,
        s=3.0,
        color=NPE,
        alpha=0.35,
        linewidths=0,
        zorder=2,
        rasterized=True,
    )
    quantile_bands(ax, fisher_a, npe_a, np.linspace(0.01, 0.25, 11))
    ax.set_xlim(0, limit)
    ax.set_ylim(0, limit)
    ax.set_box_aspect(1)
    ax.set_xticks([0.0, 0.1, 0.2, 0.3])
    ax.set_yticks([0.0, 0.1, 0.2, 0.3])
    ax.set_xlabel(r"Local Fisher width $\sigma_a^{\mathrm{CRB}}$")
    ax.set_ylabel(r"NPE posterior width $\sigma_a$")
    ax.text(
        0.04,
        0.97,
        rf"Spearman $\rho$ = {rho:.2f}"
        + "\n"
        + f"median ratio {median_ratio:.2f}"
        + "\n"
        + f"$n$ = {int(inside.sum()):,}",
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=6.3,
        color=SOFT_INK,
        linespacing=1.35,
    )
    panel_title(ax, "Widths track the Fisher map")
    panel_label(ax, "c", x=-0.2, y=1.0)

    save_figure(fig, out_dir, "neural-posterior", dpi, pdf)


def reference_window(
    npe_a: np.ndarray,
    npe_i: np.ndarray,
    a_grid: np.ndarray,
    i_grid: np.ndarray,
    mass: np.ndarray,
    truth: tuple[float, float],
) -> tuple[tuple[float, float], tuple[float, float]]:
    level = hpd_levels(mass, [0.95])[0]
    ia, ii = np.nonzero(mass >= level)
    a_lo = min(float(np.quantile(npe_a, 0.02)), float(a_grid[ia.min()]), truth[0])
    a_hi = max(float(np.quantile(npe_a, 0.98)), float(a_grid[ia.max()]), truth[0])
    i_lo = min(float(np.quantile(npe_i, 0.02)), float(i_grid[ii.min()]), truth[1])
    i_hi = max(float(np.quantile(npe_i, 0.98)), float(i_grid[ii.max()]), truth[1])
    span_a = max(a_hi - a_lo, 0.16)
    span_i = max(i_hi - i_lo, 12.0)
    mid_a, mid_i = 0.5 * (a_lo + a_hi), 0.5 * (i_lo + i_hi)
    half_a, half_i = 0.58 * span_a, 0.58 * span_i
    x_range = (max(0.0, mid_a - half_a), min(A_MAX, mid_a + half_a))
    y_range = (max(I_LO, mid_i - half_i), min(I_HI, mid_i + half_i))
    return x_range, y_range


def display_sigma(
    mass: np.ndarray, a_grid: np.ndarray, c_grid: np.ndarray, fraction: float = 0.06
) -> tuple[float, float]:
    pa, pc = mass.sum(axis=1), mass.sum(axis=0)
    sd_a = float(np.sqrt(np.sum(pa * a_grid**2) - np.sum(pa * a_grid) ** 2))
    sd_c = float(np.sqrt(np.sum(pc * c_grid**2) - np.sum(pc * c_grid) ** 2))
    return (
        fraction * sd_a / float(a_grid[1] - a_grid[0]),
        fraction * sd_c / float(c_grid[1] - c_grid[0]),
    )


def nice_step(span: float, target: int = 4) -> float:
    raw = span / target
    magnitude = 10 ** np.floor(np.log10(raw))
    for multiple in (1.0, 2.0, 2.5, 5.0, 10.0):
        if raw <= multiple * magnitude:
            return float(multiple * magnitude)
    return float(10 * magnitude)


def render_reference_posteriors(ref_dir: Path, out_dir: Path, dpi: int, pdf: bool) -> None:
    data = np.load(ref_dir / "posteriors.npz")
    summary = json.loads((ref_dir / "summary.json").read_text())
    a_grid, c_grid = data["a"], data["c"]
    a_display = np.linspace(0.0, A_MAX, len(a_grid))
    i_display = np.degrees(np.arccos(np.linspace(C_LO, C_HI, len(c_grid))))[::-1]
    i_grid = np.degrees(np.arccos(c_grid))[::-1]
    order = showcase_cases(summary)
    rng = np.random.default_rng(11)
    shown = 2500

    fig = plt.figure(figsize=(FIG_WIDTH, 2.75))
    gs = GridSpec(1, 3, figure=fig, wspace=0.32, left=0.08, right=0.985, top=0.8, bottom=0.15)

    for col, k in enumerate(order):
        ax = fig.add_subplot(gs[0, col])
        truth_a, truth_i = summary["cases"][k]["truth"]
        samples = data["samples"][:, k].astype(float)
        pick = rng.choice(len(samples), size=shown, replace=False)
        npe_a, npe_i = samples[pick, 0], samples[pick, 1]
        mass = data["reference_mass"][k]
        display_mass = gaussian_filter(
            mass, sigma=display_sigma(mass, a_grid, c_grid), mode="nearest"
        )[:, ::-1]

        x_range, y_range = reference_window(
            samples[:, 0], samples[:, 1], a_grid, i_grid, display_mass, (truth_a, truth_i)
        )

        ax.scatter(
            npe_a,
            npe_i,
            s=1.4,
            color=NPE,
            alpha=0.4,
            linewidths=0,
            zorder=1,
            rasterized=True,
        )
        exact_90, exact_50 = hpd_levels(display_mass, [0.9, 0.5])
        ax.contour(
            a_display,
            i_display,
            display_mass.T,
            levels=[exact_90, exact_50],
            colors=[EXACT],
            linewidths=[0.8, 1.4],
            zorder=3,
        )
        ax.scatter(
            truth_a,
            truth_i,
            marker="*",
            s=60,
            color=INK,
            edgecolor="white",
            linewidth=0.6,
            zorder=5,
        )

        ax.set_xlim(*x_range)
        ax.set_ylim(*y_range)
        ax.set_box_aspect(1)
        ax.xaxis.set_major_locator(MaxNLocator(nbins=4, steps=[1, 2, 2.5, 5, 10]))
        step = nice_step(y_range[1] - y_range[0])
        first = np.ceil(y_range[0] / step) * step
        ticks = np.arange(first, y_range[1] + 1e-9, step)
        ax.set_yticks(ticks)
        ax.set_yticklabels([degree_label(v) for v in ticks])
        ax.set_xlabel(r"Spin $a$")
        if col == 0:
            ax.set_ylabel(r"Inclination $i$")
        panel_title(ax, rf"$a$ = {truth_a:.2f},  $i$ = {degree_label(truth_i)}")
        panel_label(ax, "abc"[col], x=-0.2, y=1.0)

    handles = [
        Line2D(
            [0],
            [0],
            marker="o",
            lw=0,
            markersize=3.2,
            color=NPE,
            alpha=0.7,
            label="NPE samples",
        ),
        Line2D([0], [0], color=EXACT, lw=1.4, label="Exact posterior 50%"),
        Line2D([0], [0], color=EXACT, lw=0.8, label="Exact posterior 90%"),
        Line2D(
            [0],
            [0],
            marker="*",
            lw=0,
            markersize=7.5,
            color=INK,
            markeredgecolor="white",
            markeredgewidth=0.5,
            label="Truth",
        ),
    ]
    fig.legend(
        handles=handles,
        loc="upper center",
        bbox_to_anchor=(0.53, 0.995),
        ncol=4,
        columnspacing=2.0,
        handlelength=1.6,
    )
    save_figure(fig, out_dir, "reference-posteriors", dpi, pdf)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Regenerate publication-quality figures for the README and paper."
    )
    parser.add_argument("--out", type=Path, default=ROOT / "assets/research")
    parser.add_argument("--crb", type=Path, default=ROOT / "results/m2_production_9/crb_grid.npz")
    parser.add_argument(
        "--pilot",
        type=Path,
        default=ROOT
        / "runs/local_pilot_20260912/review/phase_assessment_20260926/pilot_dev1000.npz",
    )
    parser.add_argument(
        "--reference", type=Path, default=ROOT / "runs/reference_refinement_20260926"
    )
    parser.add_argument("--dpi", type=int, default=300)
    parser.add_argument("--pdf", action="store_true")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    configure_style()
    crb = dict(np.load(args.crb))
    render_synthetic_observations(crb, args.out, args.dpi, args.pdf)
    render_fisher_information(crb, args.out, args.dpi, args.pdf)
    render_neural_posterior(crb, args.pilot, args.out, args.dpi, args.pdf)
    render_reference_posteriors(args.reference, args.out, args.dpi, args.pdf)
    print(f"Wrote 4 figures to {args.out}")


if __name__ == "__main__":
    main()
