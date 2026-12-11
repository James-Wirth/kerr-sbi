import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from scipy.interpolate import RegularGridInterpolator
from scipy.stats import spearmanr

from kerr_sbi.study import PROJECT_ROOT

ROOT = PROJECT_ROOT
SIGMA_N = 20.0
C_LO = float(np.cos(np.radians(80.0)))
C_HI = float(np.cos(np.radians(5.0)))

BLUE = "#1d63dc"
BLUE_LIGHT = "#5b93f0"
ORANGE = "#e8682c"
SLATE = "#cfd5df"
INK = "#1f2430"
MUTED = "#596273"
GRID = "#e5e8ef"


def configure_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans", "Helvetica Neue", "Arial"],
            "mathtext.fontset": "dejavusans",
            "font.size": 9.5,
            "axes.titlesize": 10.5,
            "axes.titleweight": "normal",
            "axes.labelsize": 9.5,
            "axes.labelcolor": INK,
            "axes.edgecolor": "#4b5262",
            "axes.linewidth": 0.8,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "xtick.color": INK,
            "ytick.color": INK,
            "xtick.labelsize": 8.5,
            "ytick.labelsize": 8.5,
            "xtick.major.width": 0.75,
            "ytick.major.width": 0.75,
            "legend.fontsize": 8.5,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "savefig.facecolor": "white",
            "savefig.bbox": "tight",
            "savefig.pad_inches": 0.12,
        }
    )


def save_figure(fig: plt.Figure, out_dir: Path, stem: str, dpi: int, pdf: bool) -> None:
    fig.savefig(out_dir / f"{stem}.png", dpi=dpi)
    if pdf:
        fig.savefig(out_dir / f"{stem}.pdf")
    plt.close(fig)


def cell_edges(centers: np.ndarray, lower: float, upper: float) -> np.ndarray:
    mids = 0.5 * (centers[:-1] + centers[1:])
    return np.concatenate(([lower], mids, [upper]))


def hpd_levels(mass: np.ndarray, levels: list[float]) -> list[float]:
    flat = np.sort(mass.ravel())[::-1]
    cum = np.cumsum(flat)
    return sorted(
        float(flat[min(int(np.searchsorted(cum, level)), len(flat) - 1)]) for level in levels
    )


def render_synthetic_observations(
    crb: dict[str, np.ndarray], out_dir: Path, dpi: int, pdf: bool
) -> None:
    spins, incls = crb["spins"], crb["inclinations_deg"]
    rng = np.random.default_rng(7)
    picks = [(0, 1), (7, 1), (0, 7), (7, 7)]
    cleans = [crb["centers"][ia, ii] for ia, ii in picks]
    noisies = [img + SIGMA_N * rng.standard_normal(img.shape) for img in cleans]
    clean_vmax = max(float(np.arcsinh(img / 0.55).max()) for img in cleans)

    fig, axes = plt.subplots(2, 4, figsize=(9.6, 5.05), constrained_layout=True)
    for col, ((ia, ii), clean, noisy) in enumerate(zip(picks, cleans, noisies, strict=True)):
        clean_img = np.arcsinh(clean / 0.55)
        noisy_img = np.arcsinh(noisy / SIGMA_N)

        ax0 = axes[0, col]
        ax0.imshow(
            clean_img,
            cmap="inferno",
            interpolation="nearest",
            vmin=0.0,
            vmax=clean_vmax,
        )
        ax0.set_title(rf"$a = {spins[ia]:.2f},\; i = {incls[ii]:.0f}$°", pad=7, color=INK)

        ax1 = axes[1, col]
        ax1.imshow(
            noisy_img,
            cmap="gray",
            interpolation="nearest",
            vmin=-2.4,
            vmax=2.4,
        )

        for ax in (ax0, ax1):
            ax.set_xticks([])
            ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_visible(True)
                spine.set_edgecolor("#2c3240")
                spine.set_linewidth(0.8)

    axes[0, 0].set_ylabel("Noiseless image\n(asinh stretch)", labelpad=8)
    axes[1, 0].set_ylabel("Noisy observation\n" + r"($\sigma_n = 20$)", labelpad=8)
    save_figure(fig, out_dir, "synthetic-observations", dpi, pdf)


def render_fisher_information(
    crb: dict[str, np.ndarray], out_dir: Path, dpi: int, pdf: bool
) -> None:
    spins, incls = crb["spins"], crb["inclinations_deg"]
    scale = SIGMA_N / crb["noise_levels"][0]
    marginal = crb["marginal_std"][0] * scale
    conditional = crb["conditional_std"][0] * scale
    ratio = marginal[..., 0] / conditional[..., 0]

    x_edges = cell_edges(incls, 5.0, 80.0)
    y_edges = cell_edges(spins, 0.0, 0.98)

    fig, axes = plt.subplots(1, 3, figsize=(11.4, 3.55), constrained_layout=True)
    panels = [
        (marginal[..., 0], r"(a) Spin CRB $\sigma_a^{\mathrm{CRB}}$", "viridis_r", None, None),
        (
            marginal[..., 1],
            r"(b) Inclination CRB $\sigma_i^{\mathrm{CRB}}$ (deg)",
            "viridis_r",
            None,
            None,
        ),
        (
            ratio,
            r"(c) Spin degeneracy (joint / known-$i$)",
            "PuBu",
            1.0,
            float(np.ceil(ratio.max() * 100) / 100),
        ),
    ]
    for ax, (values, title, cmap, vmin, vmax) in zip(axes, panels, strict=True):
        mesh = ax.pcolormesh(
            x_edges,
            y_edges,
            values,
            cmap=cmap,
            vmin=vmin,
            vmax=vmax,
            edgecolors="white",
            linewidth=0.45,
        )
        ax.set_title(title, pad=8)
        ax.set_xlabel("Inclination (deg)")
        ax.set_xlim(5.0, 80.0)
        ax.set_ylim(0.0, 0.98)
        ax.set_xticks([10, 25, 40, 55, 70])
        ax.set_yticks([0.0, 0.25, 0.5, 0.75, 0.98])
        ax.set_yticklabels(["0.00", "0.25", "0.50", "0.75", "0.98"])
        for spine in ax.spines.values():
            spine.set_visible(True)
            spine.set_edgecolor("#4b5262")
            spine.set_linewidth(0.8)
        cbar = fig.colorbar(mesh, ax=ax, shrink=0.92, pad=0.03, aspect=18)
        cbar.outline.set_linewidth(0.6)
        cbar.outline.set_edgecolor("#4b5262")
        cbar.ax.tick_params(labelsize=8)
    axes[0].set_ylabel(r"Spin $a$")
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

    bins = [5, 30, 45, 65, 80]
    labels, rmse_bin, prior_rmse, cov_bin = [], [], [], []
    for b0, b1 in zip(bins[:-1], bins[1:], strict=True):
        sel = (truth[:, 1] >= b0) & (truth[:, 1] < b1)
        labels.append(f"{b0}–{b1}°")
        rmse_bin.append(float(np.sqrt(np.mean((mean[sel, 0] - truth[sel, 0]) ** 2))))
        prior_rmse.append(float(np.sqrt(np.mean((0.49 - truth[sel, 0]) ** 2))))
        cov_bin.append(float(covered[sel, 0].mean()))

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

    fig, axes = plt.subplots(
        1,
        3,
        figsize=(12.2, 3.75),
        constrained_layout=True,
        gridspec_kw={"width_ratios": [1.14, 1.0, 1.0]},
    )

    ax = axes[0]
    ax.grid(True, color=GRID, linewidth=0.7, linestyle="-", zorder=0)
    ax.plot([0, 0.98], [0, 0.98], color="#6f7787", lw=1.1, ls="--", zorder=1)
    sc = ax.scatter(
        truth[:, 0],
        mean[:, 0],
        c=truth[:, 1],
        s=11,
        cmap="viridis",
        alpha=0.82,
        edgecolors="none",
        zorder=2,
        rasterized=True,
    )
    ax.set_xlim(-0.02, 1.0)
    ax.set_ylim(-0.02, 1.0)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xticks([0.0, 0.25, 0.5, 0.75, 0.98])
    ax.set_xticklabels(["0.00", "0.25", "0.50", "0.75", "0.98"])
    ax.set_yticks([0.0, 0.25, 0.5, 0.75, 0.98])
    ax.set_yticklabels(["0.00", "0.25", "0.50", "0.75", "0.98"])
    ax.set_xlabel(r"True spin $a$")
    ax.set_ylabel(r"NPE posterior mean $\hat{a}$")
    ax.set_title("(a) Spin recovery", pad=8)
    ax.text(
        0.04,
        0.93,
        f"RMSE = {spin_rmse:.2f}\n$n$ = {len(truth):,}",
        transform=ax.transAxes,
        va="top",
        ha="left",
        fontsize=8.0,
        color=INK,
        bbox=dict(boxstyle="round,pad=0.3", facecolor="white", edgecolor="#d5dae3", alpha=0.92),
    )
    cbar = fig.colorbar(sc, ax=ax, shrink=0.88, pad=0.03, aspect=20)
    cbar.set_label("Inclination (deg)", fontsize=8.5)
    cbar.outline.set_linewidth(0.6)
    cbar.outline.set_edgecolor("#4b5262")
    cbar.ax.tick_params(labelsize=8)

    ax = axes[1]
    ax.grid(True, axis="y", color=GRID, linewidth=0.7, zorder=0)
    x = np.arange(len(labels))
    width = 0.36
    ax.bar(
        x - width / 2 - 0.015,
        prior_rmse,
        width,
        color=SLATE,
        edgecolor="#adb5c4",
        linewidth=0.6,
        label="Prior mean",
        zorder=2,
    )
    ax.bar(
        x + width / 2 + 0.015,
        rmse_bin,
        width,
        color=BLUE,
        edgecolor="#154fb3",
        linewidth=0.6,
        label="NPE",
        zorder=2,
    )
    for xi, (val, cov) in enumerate(zip(rmse_bin, cov_bin, strict=True)):
        ax.text(
            xi + width / 2 + 0.015,
            val + 0.009,
            f"{100 * cov:.0f}%",
            ha="center",
            va="bottom",
            fontsize=8.0,
            color=INK,
        )
    ax.set_xticks(x, labels)
    ax.set_ylim(0.0, 0.385)
    ax.set_yticks([0.0, 0.1, 0.2, 0.3])
    ax.set_xlabel("True inclination bin")
    ax.set_ylabel("Spin RMSE")
    ax.set_title("(b) Spin error by inclination\n(bar labels: 90% interval coverage)", pad=8)
    ax.legend(frameon=False, loc="upper right", ncol=2, handlelength=1.4, columnspacing=1.0)

    ax = axes[2]
    ax.grid(True, color=GRID, linewidth=0.7, zorder=0)
    ax.plot([0, 0.3], [0, 0.3], color="#6f7787", lw=1.1, ls="--", zorder=1, label="1:1")
    ax.plot([0, 0.3], [0, 0.21], color="#a9b1bf", lw=0.9, ls=":", zorder=1, label="0.7× Fisher")
    ax.scatter(
        fisher_a,
        npe_a,
        s=11,
        color=BLUE,
        alpha=0.45,
        edgecolors="none",
        zorder=2,
        rasterized=True,
    )
    ax.set_xlim(0.0, 0.30)
    ax.set_ylim(0.0, 0.30)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xticks([0.0, 0.1, 0.2, 0.3])
    ax.set_yticks([0.0, 0.1, 0.2, 0.3])
    ax.set_xlabel(r"Local Fisher $\sigma_a^{\mathrm{CRB}}$")
    ax.set_ylabel(r"NPE posterior $\sigma_a$")
    ax.set_title("(c) Widths track Fisher estimate", pad=8)
    ax.text(
        0.04,
        0.93,
        rf"Spearman $\rho = {rho:.2f}$" + f"\n$n$ = {int(inside.sum()):,}",
        transform=ax.transAxes,
        va="top",
        ha="left",
        fontsize=8.0,
        color=INK,
        bbox=dict(boxstyle="round,pad=0.3", facecolor="white", edgecolor="#d5dae3", alpha=0.92),
    )
    ax.legend(frameon=False, loc="lower right", handlelength=1.8, fontsize=8.0)

    save_figure(fig, out_dir, "neural-posterior", dpi, pdf)


def render_reference_posteriors(ref_dir: Path, out_dir: Path, dpi: int, pdf: bool) -> None:
    data = np.load(ref_dir / "posteriors.npz")
    summary = json.loads((ref_dir / "summary.json").read_text())
    a, c = data["a"], data["c"]
    cdf_diff = np.asarray(summary["npe_vs_reference"]["marginal_cdf_change"])

    fig, axes = plt.subplots(
        2, 3, figsize=(10.2, 6.2), sharex=True, sharey=True, constrained_layout=True
    )
    for k, ax in enumerate(axes.ravel()):
        case = summary["cases"][k]
        samples = data["samples"][:, k].astype(float)
        cos_samples = np.cos(np.radians(samples[:2000, 1]))
        ax.grid(True, color=GRID, linewidth=0.7, zorder=0)
        ax.scatter(
            samples[:2000, 0],
            cos_samples,
            s=3.5,
            color=ORANGE,
            alpha=0.28,
            edgecolors="none",
            zorder=2,
            rasterized=True,
        )
        mass = data["reference_mass"][k]
        levels = hpd_levels(mass, [0.9, 0.5])
        ax.contour(
            a,
            c,
            mass.T,
            levels=[levels[0]],
            colors=[BLUE_LIGHT],
            linewidths=[1.35],
            linestyles=["--"],
            zorder=3,
        )
        ax.contour(
            a,
            c,
            mass.T,
            levels=[levels[1]],
            colors=[BLUE],
            linewidths=[1.6],
            zorder=4,
        )
        ta, ti = case["truth"]
        tc = float(np.cos(np.radians(ti)))
        ax.plot(
            ta,
            tc,
            marker="+",
            color="#11151d",
            ms=8.5,
            mew=1.8,
            zorder=5,
            path_effects=[pe.Stroke(linewidth=3.2, foreground="white"), pe.Normal()],
        )
        ax.set_xlim(-0.02, 1.00)
        ax.set_ylim(C_LO - 0.02, C_HI + 0.02)
        ax.set_xticks([0.0, 0.25, 0.5, 0.75, 0.98])
        ax.set_xticklabels(["0.00", "0.25", "0.50", "0.75", "0.98"])
        ax.set_yticks([0.2, 0.4, 0.6, 0.8, 1.0])
        ax.set_title(rf"$a = {ta:.2f},\; i = {ti:.0f}$°", pad=7)

        mean_a = float(samples[:, 0].mean())
        mean_c = float(np.cos(np.radians(samples[:, 1])).mean())
        badge_x = 0.96 if mean_a < 0.49 else 0.04
        badge_ha = "right" if mean_a < 0.49 else "left"
        badge_y = 0.05 if mean_c > 0.58 else 0.94
        badge_va = "bottom" if mean_c > 0.58 else "top"
        ax.text(
            badge_x,
            badge_y,
            rf"$\Delta\mathrm{{CDF}}$: {cdf_diff[k, 0]:.2f} / {cdf_diff[k, 1]:.2f}",
            transform=ax.transAxes,
            ha=badge_ha,
            va=badge_va,
            fontsize=8.0,
            color=INK,
            bbox=dict(
                boxstyle="round,pad=0.28", facecolor="white", edgecolor="#d5dae3", alpha=0.92
            ),
            zorder=6,
        )

    for ax in axes[1]:
        ax.set_xlabel(r"Spin $a$")
    for ax in axes[:, 0]:
        ax.set_ylabel(r"$\cos i$")

    handles = [
        Line2D([0], [0], color=BLUE, lw=1.6, label="Exact 50% HPD"),
        Line2D([0], [0], color=BLUE_LIGHT, lw=1.35, ls="--", label="Exact 90% HPD"),
        Line2D(
            [0],
            [0],
            marker="o",
            color="none",
            markerfacecolor=ORANGE,
            markeredgecolor="none",
            markersize=6.0,
            alpha=0.8,
            label="NPE posterior samples",
        ),
        Line2D([0], [0], marker="+", color="#11151d", lw=0, markersize=8, mew=1.8, label="Truth"),
    ]
    fig.legend(
        handles=handles,
        loc="outside upper center",
        ncol=4,
        frameon=False,
        columnspacing=1.6,
        handletextpad=0.5,
    )
    save_figure(fig, out_dir, "reference-posteriors", dpi, pdf)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Regenerate polished publication figures for the README and research assets."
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
