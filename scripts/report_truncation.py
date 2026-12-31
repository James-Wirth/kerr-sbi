import argparse
import csv
import json
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from kerr_sbi.config import load_config
from kerr_sbi.persistence import file_sha256, write_json
from kerr_sbi.radius import isco_radius
from kerr_sbi.study import (
    PROJECT_ROOT,
    git_head,
    load_verified_protocol,
    require,
    snapshot_files,
    utc_now,
    validate_run_name,
    verify_files,
    write_protocol,
)
from kerr_sbi.truncation import bootstrap_contrast


def counts(sample: np.ndarray) -> dict:
    keys = [
        "isco_covered",
        "free_covered",
        "narrow_miss",
        "alarm",
        "silent_miss",
        "bf_alarm",
        "residual_alarm",
        "spatial_alarm",
        "log_silent_miss",
        "beta_silent_miss",
        "silent_bf3",
        "silent_bf30",
        "log_free_covered",
        "beta_free_covered",
    ]
    return dict(n=sample.size, **{key: int(sample[key].sum()) for key in keys})


def summaries(d: np.ndarray, checks: dict, options: dict) -> tuple[dict, list[dict]]:
    levels = options["fractions"]
    target = levels.index(options["validation_fraction"])
    stable = d["stable"]
    checked = np.ones(len(d), bool)
    for item in checks["checks"]:
        checked[item["pair"]] &= item["passed"]
    both = stable[:, 0] & stable[:, target] & stable[:, -1]
    subsets = dict(
        all=np.ones_like(stable),
        screened=stable,
        common=np.broadcast_to(both[:, None, :], stable.shape),
        spot_checked=np.broadcast_to(checked[:, None, None], stable.shape),
        joint=np.broadcast_to((both & checked[:, None])[:, None, :], stable.shape),
    )
    summary = {}
    for name, mask in subsets.items():
        summary[name] = [counts(d[:, k][mask[:, k]]) for k in range(len(levels))]
    values = d["silent_miss"]
    contrasts = {}
    for key, idx in [("isco", 0), ("outer", -1)]:
        contrasts[key] = bootstrap_contrast(
            values, idx, target, options["bootstrap"], options["seed"]
        )
    common = summary["common"]
    direction = common[target]["silent_miss"] > max(
        common[0]["silent_miss"], common[-1]["silent_miss"]
    )
    summary["contrasts"] = contrasts
    summary["primary_pass"] = direction and all(x["ci95"][0] > 0 for x in contrasts.values())
    summary["validation_pass"] = checks["passed"]
    summary["flips"] = {
        model: {
            key: int((d[f"{model}_{key}"] != d[key]).sum())
            for key in ["silent_miss", "alarm", "narrow_miss", "isco_covered", "free_covered"]
        }
        for model in ["old", "mid"]
    }
    summary["screen"] = {
        key: int(d[key].sum())
        for key in [
            "old_quadrature",
            "old_refinement",
            "new_refinement",
            "new_quadrature",
            "fine_quadrature",
            "stable",
        ]
    }
    cells = []
    for j, pair in enumerate(d):
        for block in pair:
            row = block[0]
            cells.append(
                {
                    **{
                        name: row[name]
                        for name in (
                            "pair",
                            "spin",
                            "inclination",
                            "t",
                            "radius",
                            "control_spin",
                            "distance",
                            "power",
                            "original_error",
                            "augmented_error",
                            "control_error",
                        )
                    },
                    "exact_match": row["radius"] <= 6,
                    "checks_pass": checked[j],
                    "stable": int(block["stable"].sum()),
                    "fit_mean": block["isco_mean"].mean(),
                    "fit_median_std": np.median(block["isco_std"]),
                    "free_mean": block["free_mean"].mean(),
                    "median_log_bf": np.median(block["log_bf"]),
                    **counts(block),
                }
            )
    summary["mechanism"] = []
    for k, t in enumerate(levels):
        group = d[:, k]
        first = group[:, 0]
        means = group["isco_mean"].mean(1)
        summary["mechanism"].append(
            dict(
                t=t,
                exact_matches=int((first["radius"] <= 6.0).sum()),
                distance=np.quantile(first["distance"], [0, 0.5, 1]).tolist(),
                power=np.quantile(first["power"], [0, 0.5, 1]).tolist(),
                mae_to_truth=float(np.abs(means - first["spin"]).mean()),
                mae_to_control=float(np.abs(means - first["control_spin"]).mean()),
                closer_to_control=int(
                    (np.abs(means - first["control_spin"]) < np.abs(means - first["spin"])).sum()
                ),
            )
        )
    return summary, cells


def risk_plot(out: Path, d: np.ndarray, o: dict) -> None:
    x = np.array(o["fractions"])
    focal = o["validation_fraction"]
    fig, axes = plt.subplots(1, 2, figsize=(11.8, 5.3))
    fig.subplots_adjust(left=0.075, right=0.977, top=0.76, bottom=0.27, wspace=0.22)
    fig.text(
        0.075, 0.915, "When can a biased spin estimate pass unnoticed?", size=17, weight="bold"
    )
    fig.text(
        0.075,
        0.85,
        "Synthetic disks   ·   12 spin and inclination pairs   ·   40 matched noise draws per pair",
        size=11,
    )
    for ax in axes:
        ax.set_xticks(x, [f"{t:g}" for t in x])
        ax.set_ylim(0, 103)
        ax.set_yticks(range(0, 101, 20), [f"{n}%" for n in range(0, 101, 20)])
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", alpha=0.18)
        ax.set_axisbelow(True)
        ax.axvline(focal, color="#738695", linestyle=":", lw=1)
    axes[0].set_title("90% spin interval contains the truth", fontsize=11)
    for label, key, color in [
        ("ISCO fit", "isco_covered", "#213751"),
        ("Free radius", "free_covered", "#257668"),
    ]:
        axes[0].plot(x, 100 * d[key].mean((0, 2)), marker="o", label=label, color=color)
    axes[1].set_title("Narrow ISCO interval misses the truth", fontsize=11)
    missed = 100 * d["silent_miss"].mean((0, 2))
    warned = 100 * d["narrow_miss"].mean((0, 2)) - missed
    axes[1].bar(x, missed, color="#ae472b", label="No warning", width=0.085)
    axes[1].bar(x, warned, bottom=missed, color="#95b6c9", label="Warning", width=0.085)
    for ax in axes:
        ax.legend(loc="lower center", bbox_to_anchor=(0.5, -0.31), ncol=2, frameon=False)
    fig.text(0.52, 0.081, "Fraction of the distance from the ISCO to 8 M", ha="center", size=11)
    fig.text(
        0.52,
        0.024,
        "All draws shown. Each percentage uses all 480 observations at that radius.",
        ha="center",
        size=9,
    )
    fig.savefig(out, dpi=150)
    plt.close(fig)


def matching_plot(out: Path, d: np.ndarray, o: dict) -> None:
    middle = d[:, o["fractions"].index(o["validation_fraction"])]
    fig, axes = plt.subplots(1, 3, figsize=(11.8, 5.1), sharex=True, sharey=True)
    fig.subplots_adjust(left=0.09, right=0.98, top=0.76, bottom=0.29, wspace=0.13)
    fig.text(0.09, 0.91, "Which spin does the ISCO fit recover?", weight="bold", size=17)
    fig.text(
        0.09, 0.842, "Disk edge at 37.5% of the way to 8 M   ·   Means over 40 noise draws", size=11
    )
    for ax, inc in zip(axes, o["inclinations"], strict=True):
        selected = middle[middle["inclination"][:, 0] == inc]
        spin = selected["spin"][:, 0]
        ax.plot([0.3, 1], [0.3, 1], color="#798a99", ls="--", label="True spin")
        ax.plot(
            spin,
            selected["control_spin"][:, 0],
            color="#257668",
            marker="s",
            label="Same-edge spin",
        )
        ax.errorbar(
            spin,
            selected["isco_mean"].mean(1),
            yerr=selected["isco_mean"].std(1, ddof=1),
            color="#ae472b",
            marker="o",
            capsize=3,
            label="Inferred spin ± 1 SD",
        )
        ax.set_title(f"Inclination {inc}°", size=11)
        ax.spines[["top", "right"]].set_visible(False)
        ax.set_xticks(spin, [f"{a:g}" for a in spin], fontsize=9)
        ax.set_xlim(0.29, 1)
        ax.set_ylim(-0.04, 1.04)
        ax.grid(axis="y", alpha=0.18)
    axes[0].set_ylabel("Spin")
    axes[1].set_xlabel("Injected spin")
    fig.legend(
        *axes[0].get_legend_handles_labels(),
        loc="lower center",
        bbox_to_anchor=(0.5, 0.052),
        ncol=3,
        frameon=False,
    )
    fig.text(
        0.5,
        0.026,
        "Same-edge spin sets the ISCO at the true edge. Bars show scatter across draws.",
        ha="center",
        size=9,
    )
    fig.savefig(out, dpi=150)
    plt.close(fig)


def plot_pair(out: Path, data: Path, row: np.void, o: dict, sigma: float) -> None:
    pair = row["pair"]
    with np.load(data / f"pair_{pair:02d}.npz") as f:
        indices = [o["fractions"].index(o["validation_fraction"]), -1]
        injections = f["direct"][indices].astype(float)
        controls = f["controls"][indices].astype(float)
        spins = f["spins"][indices]
        radii = f["radii"][indices]
    differences = (injections - controls) / sigma
    high = max(injections.max(), controls.max())
    limit = np.max(np.abs(differences))
    fig, axes = plt.subplots(2, 3, figsize=(9, 7.25))
    fig.subplots_adjust(left=0.13, right=0.91, top=0.785, bottom=0.13, wspace=0.12, hspace=0.23)
    fig.text(0.09, 0.935, "A smaller spin can reproduce the inner edge", size=16, weight="bold")
    fig.text(
        0.09,
        0.883,
        f"Injected spin {row['spin']:.2f}  ·  Inclination {row['inclination']}°  ·  "
        "Noiseless images after blurring and normalization",
        size=10,
    )
    for j, head in enumerate(["Truncated disk", "ISCO disk", "Difference / pixel noise SD"]):
        axes[0, j].text(0.5, 1.19, head, ha="center", transform=axes[0, j].transAxes, weight="bold")
    for k in range(2):
        for idx, frames in enumerate([injections, controls]):
            im = axes[k, idx].imshow(
                frames[k], vmin=0, vmax=high, cmap="inferno", interpolation="nearest"
            )
        diff = axes[k, 2].imshow(
            differences[k], vmin=-limit, vmax=limit, cmap="RdBu_r", interpolation="nearest"
        )
        axes[k, 0].set_title(f"Edge at {radii[k]:.2f} M", size=10)
        axes[k, 1].set_title(f"Spin {spins[k]:.3f}, edge at {isco_radius(spins[k]):.2f} M", size=10)
        axes[k, 2].set_title(f"D = {np.linalg.norm(differences[k]):.2f}", size=10)
        axes[k, 0].set_ylabel(["Moderate", "Severe"][k], weight="bold", labelpad=12)
        for ax in axes[k]:
            ax.set_xticks([])
            ax.set_yticks([])
    fig.colorbar(
        im,
        cax=fig.add_axes([0.16, 0.085, 0.43, 0.014]),
        orientation="horizontal",
        label="Intensity / image mean",
    )
    fig.colorbar(
        diff,
        cax=fig.add_axes([0.69, 0.085, 0.20, 0.014]),
        orientation="horizontal",
        label="Signed difference",
    )
    fig.savefig(out, dpi=150)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checks", type=validate_run_name, required=True)
    parser.add_argument("--run", type=validate_run_name, required=True)
    args = parser.parse_args()
    root = PROJECT_ROOT
    check = root / "runs" / args.checks
    validation = load_verified_protocol(check)
    source = root / "runs" / validation["source"]
    analysis = load_verified_protocol(source)
    parent = load_verified_protocol(root / "runs" / analysis["source"])
    for spec in (validation, analysis, parent, parent["source"]):
        verify_files(spec["inputs"], root)
    o = analysis["options"]
    checks = json.loads((check / "summary.json").read_text())
    pairs = json.loads((source / "complete.json").read_text())["pairs"]
    require(len(checks["checks"]) == 2 * len(pairs), "missing spot checks")
    out = root / "runs" / args.run
    out.mkdir()
    inputs = [
        Path(__file__).resolve(),
        check / "protocol.json",
        check / "summary.json",
        source / "complete.json",
        source / "protocol.json",
    ]
    write_protocol(
        out,
        dict(
            head=git_head(),
            created=utc_now(),
            checks=args.checks,
            inputs={str(p.relative_to(root)): file_sha256(p) for p in inputs},
        ),
    )
    snapshot_files(inputs, out / "snapshot", indexed=True)
    rows = []
    for j, pair in enumerate(pairs):
        verify_files(pair["outputs"], source)
        rows.append(
            np.genfromtxt(
                source / f"pair_{j:02d}.csv", delimiter=",", names=True, dtype=None, encoding="utf8"
            )
        )
    d = np.stack(rows).reshape(len(rows), len(o["fractions"]), o["draws"])
    require(
        np.array_equal(d["t"][0, :, 0], o["fractions"])
        and np.all(d["draw"] == np.arange(o["draws"])),
        "unexpected order",
    )
    summary, cells = summaries(d, checks, o)
    direct_dir = root / "data/reference" / analysis["source"]
    sigma = load_config()["observation"]["sigma_n"]
    distances = []
    for j, record in enumerate(pairs):
        filename = f"pair_{j:02d}.npz"
        verify_files({filename: record["input"]["sha256"]}, direct_dir)
        with np.load(direct_dir / filename) as f:
            direct = f["direct"].astype(float)
            residual = (direct - direct[0]).reshape(len(direct), -1)
            distances.extend(np.linalg.norm(residual, axis=1) / sigma)
    for cell, distance in zip(cells, distances, strict=True):
        cell["same_spin_distance"] = distance
    target = o["validation_fraction"]
    middle = [c for c in cells if c["t"] == target]
    summary["additional_comparison"] = {
        "median_same_spin": float(np.median([c["same_spin_distance"] for c in middle])),
        "median_ratio": float(np.median([c["distance"] / c["same_spin_distance"] for c in middle])),
        "improved": sum(int(c["distance"] < c["same_spin_distance"]) for c in middle),
    }
    with (out / "cells.csv").open("x", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(cells[0]))
        writer.writeheader()
        writer.writerows(cells)
    example = (len(o["spins"]) // 2) * len(o["inclinations"]) + len(o["inclinations"]) // 2
    plot_pair(
        out / "pair.png", direct_dir, d[example, 0, 0], o, load_config()["observation"]["sigma_n"]
    )
    risk_plot(out / "risk.png", d, o)
    matching_plot(out / "matching.png", d, o)
    write_json(out / "summary.json", summary)
    print(summary["contrasts"], summary["primary_pass"])


if __name__ == "__main__":
    main()
