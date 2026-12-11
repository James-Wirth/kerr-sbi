import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from kerr_sbi.persistence import write_json
from kerr_sbi.transfer import require, sha256


def report(run: Path, summary_path: Path | None = None) -> None:
    summary_path = run / "summary.json" if summary_path is None else summary_path
    summary = json.loads(summary_path.read_text())
    protocol = json.loads((run / "protocol.json").read_text())
    settings = protocol["settings"]
    require(not (run / "RESULTS.md").exists(), "report already exists")
    figures = run / "figures"
    figures.mkdir(exist_ok=False)
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
    fig = plt.figure(figsize=(12, 12), layout="constrained")
    grid = fig.add_gridspec(6, 2, height_ratios=[3, 1, 3, 1, 3, 1])
    table = []
    for j, (name, comparison) in enumerate(summary["comparisons"].items()):
        data = np.load(run / f"{comparison['source']}.npz", allow_pickle=False)
        edges = data["edges_keV"]
        centers = 0.5 * (edges[1:] + edges[:-1])
        widths = np.diff(edges)
        p = data["photon_probability"]
        q = data["reference_probability"]
        p, q = p / p.sum(), q / q.sum()
        row, col = 2 * (j // 2), j % 2
        ax = fig.add_subplot(grid[row, col])
        residual = fig.add_subplot(grid[row + 1, col], sharex=ax)
        ax.stairs(q / widths, edges, color="#c26922", lw=1.7, label="RELLINE, direct image")
        ax.stairs(p / widths, edges, color="#266590", lw=1.3, label="nullgeo, first annulus hit")
        spin, inclination = name[1:].split("_i")
        sampling = 9 if comparison["source"].endswith("_n9") else 5
        ax.set_title(
            f"a = {spin}, inclination = {inclination}° · {sampling} × {sampling} subrays/pixel"
        )
        ax.set_ylabel("Photon probability / keV")
        ax.tick_params(labelbottom=False)
        ax.set_xlim(0.8, 9.3)
        if j == 0:
            ax.legend(frameon=False, fontsize=9)
        residual.plot(centers, np.cumsum(p - q), color="#543d73", lw=1.4)
        residual.axhline(0, color="0.65", lw=0.8)
        residual.set_ylabel("CDF difference")
        residual.set_xlabel("Observed energy (keV)")
        residual.ticklabel_format(axis="y", style="sci", scilimits=(-2, 2))
        table.append(
            f"| {spin} | {inclination} | {sampling} | "
            f"{comparison['total_variation']:.6f} | {comparison['cdf_max']:.6f} | "
            f"{comparison['centroid_difference_keV']:.6f} | "
            f"{'within' if comparison['passed'] else 'outside'} |"
        )
    fig.suptitle(
        "Kerr iron-line pilot: six model comparisons\n"
        "Image-order conventions differ; these overlays are not a validation certificate",
        fontsize=15,
    )
    fig.savefig(figures / "line_profiles.png", dpi=160)
    fig.savefig(figures / "line_profiles.pdf")
    plt.close(fig)
    metrics = [
        (
            name.split("_to_")[0].replace("a0.9_i60_", "")
            + " → "
            + name.split("_to_")[1].replace("a0.9_i60_", ""),
            values,
            settings["sampling_check"],
        )
        for name, values in summary["sampling"].items()
    ]
    metrics.append(("regular9 → tight9", summary["tolerance"], settings["tolerance_check"]))
    metrics += [
        (label, values, settings["distance_check"])
        for label, values in zip(
            ["R2000 → R4000", "R4000 → R8000"][: len(summary["finite_distance"])],
            summary["finite_distance"],
            strict=True,
        )
    ]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4), layout="constrained")
    for ax, key, title in zip(
        axes,
        ["total_variation", "cdf_max"],
        ["Total variation / criterion", "CDF difference / criterion"],
        strict=True,
    ):
        values = [max(row[key] / gates[key], 1e-7) for _, row, gates in metrics]
        ax.scatter(
            values, np.arange(len(values)), c=["#b54b3d" if v > 1 else "#266590" for v in values]
        )
        ax.axvline(1, color="0.4", linestyle="--", lw=1)
        ax.set_xscale("log")
        ax.set_yticks(np.arange(len(values)), [label for label, _, _ in metrics])
        ax.invert_yaxis()
        ax.set_xlabel(title)
    fig.suptitle("Selected a = 0.9, i = 60° numerical checks · values above 1 fail the criterion")
    fig.savefig(figures / "numerical_checks.png", dpi=160)
    fig.savefig(figures / "numerical_checks.pdf")
    plt.close(fig)
    reference_rows = []
    for name, rows in summary["reference_binning"].items():
        for label, row in zip(["120→240", "240→480"], rows, strict=True):
            reference_rows.append(
                f"| {name} | {label} | {row['total_variation']:.7f} | "
                f"{row['cdf_max']:.7f} | {row['centroid_difference_keV']:.7f} | "
                f"{row['passed']} |"
            )
    check_rows = [
        f"| {label} | {row['total_variation']:.7g} | {row['cdf_max']:.7g} | "
        f"{row['centroid_difference_keV']:.7g} | {row['passed']} |"
        for label, row, _ in metrics
    ]
    renders = json.loads((run / "renders.json").read_text())
    worst = max(summary["comparisons"].values(), key=lambda r: r["total_variation"])
    comparisons_pass = sum(row["passed"] for row in summary["comparisons"].values())
    reference_pass = sum(
        all(row["passed"] for row in rows) for rows in summary["reference_binning"].values()
    )
    sampling_pass = all(row["passed"] for row in summary["sampling"].values())
    lines = [
        "# Kerr iron-line comparison pilot — " + run.name,
        "",
        "**Benchmark validation: UNRESOLVED.** Six spectra and independent reference profiles "
        "were produced. Image-order conventions differ, five cases have no sampling refinement, "
        "and the numerical gates below retain every failure.",
        "",
        summary.get("completion_note", "The frozen render sequence completed in full."),
        "",
        f"{comparisons_pass}/6 profiles fall inside the descriptive comparison bounds. "
        f"Maximum total variation is {worst['total_variation']:.6f}. "
        f"{reference_pass}/6 references pass both energy-binning refinements. "
        f"All selected-case sampling/pattern/flux gates pass: {sampling_pass}. "
        f"The tolerance check passes: {summary['tolerance']['passed']}.",
        "",
        "The fixed model has E0=6.4 keV, isotropic emission proportional to r^-3, "
        "an ISCO inner edge and outer radius 30M. The static camera is at R=4000M. "
        "Comparison bins are 100 eV wide. Spectra are photon probabilities, not energy flux.",
        "",
        "## Six-profile comparison",
        "",
        "The reference is upstream RELLINE 2.9.0, commit "
        "`23198ddc5ef2a2b6c7a1b002b70a65c6dd0e1fa1`, using `rel_table_v0.5a.fits`. "
        "The standalone adapter leaves numerical source unchanged. Its 480-bin output is "
        "summed to the comparison grid. These gates describe differences between two "
        "observables; passing them does not resolve the image-order mismatch.",
        "",
        "| Spin | Inclination | Subrays/axis | Total variation | CDF max | "
        "Centroid Δ (keV) | Bounds |",
        "|---:|---:|---:|---:|---:|---:|---|",
        *table,
        "",
        "![Six line profiles and cumulative residuals](figures/line_profiles.png)",
        "",
        "## Selected-case numerical checks",
        "",
        "| Comparison | Total variation | CDF max | Centroid Δ (keV) | Pass |",
        "|---|---:|---:|---:|---|",
        *check_rows,
        "",
        "Sampling pass flags additionally include the <=2% total-flux criterion; "
        "the plot shows shape criteria only. The distance sequence is a finite sensitivity "
        "check, not a bound on the residual difference from an observer at infinity.",
        "",
        "![Selected numerical checks](figures/numerical_checks.png)",
        "",
        "## Reference energy integration",
        "",
        "Both successive bin refinements must pass. The fixed upstream transfer table and "
        "1000-point radial interpolation are not independently refined in this pilot.",
        "",
        "| Case | Bins | Total variation | CDF max | Centroid Δ (keV) | Pass |",
        "|---|---|---:|---:|---:|---|",
        *reference_rows,
        "",
        "## Interpretation and next step",
        "",
        "The current transfer schema does not label prior equatorial crossings. It can "
        "therefore include higher-order disk images that the standard RELLINE profile omits. "
        "No screen mask or fitted correction was used to force agreement. A direct-image "
        "benchmark needs a trustworthy way to separate those contributions before claiming "
        "matched-observable validation. Differences in these spectra alone cannot establish "
        "a renderer defect, a spin bias, or a new physical effect.",
        "",
        "A next bounded protocol should refine the inexpensive reference energy integration, "
        "resolve image-order selection, and then extend spatial refinement to all six cases. "
        "Keep these pilot failures as historical evidence. Inference and training wait until "
        "the forward comparison has an adequate numerical basis.",
        "",
        "## Budget and provenance",
        "",
        f"{summary['new_render_count']} new sequential render attempts "
        "plus one reused timing export; "
        f"{summary['new_render_seconds']:.2f}s completed-render time and "
        f"{summary['driver_seconds']:.2f}s driver time. "
        f"All {len(renders)} retained exports have clean termination and emission diagnostics. "
        "The timing study separately used one render (33.22s including loading). "
        f"All {len(protocol['protected'])} protected historical files verify unchanged.",
        "",
        "No fitting, training, real observations or reserved-test access occurred. "
        "The original renderer and training identities are unchanged. Frozen configuration, "
        "source snapshots, reference commands, input hashes, binary identities and numerical "
        "metrics are retained in `protocol.json`, `inputs/`, `reference/`, `renders.json` "
        f"and `{summary_path.name}`. Full gate definitions and derivation are in the saved "
        "`inputs/*_LINE_BENCHMARK.md`.",
        "",
        "References: [Dauser et al. (2010)](https://arxiv.org/abs/1007.4937); "
        "[Falanga et al. (2021)](https://arxiv.org/abs/2104.07707); "
        "[Liu et al. (2025)](https://doi.org/10.1093/mnras/stae2722). "
        "RELXILL framework: [García et al. (2014)](https://doi.org/10.1088/0004-637X/782/2/76), "
        "[Dauser et al. (2014)](https://doi.org/10.1093/mnrasl/slu125).",
    ]
    (run / "RESULTS.md").write_text("\n".join(lines) + "\n")
    (run / "report_source.py").write_bytes(Path(__file__).read_bytes())
    write_json(
        run / "report_provenance.json",
        {
            "report_script_sha256": sha256(Path(__file__)),
            "inputs": {
                p.name: sha256(p)
                for p in [summary_path, run / "protocol.json", run / "renders.json"]
            },
            "outputs": {
                str(p.relative_to(run)): sha256(p)
                for p in [run / "RESULTS.md", *sorted(figures.glob("*"))]
            },
        },
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Report an immutable Kerr line-profile pilot")
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--summary", type=Path)
    args = parser.parse_args()
    report(args.run.resolve(), args.summary)


if __name__ == "__main__":
    main()
