import argparse
import json
import subprocess
import time
import tomllib
from pathlib import Path

import matplotlib
import numpy as np
import tomli_w
from matplotlib.colors import BoundaryNorm, ListedColormap

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from kerr_sbi.line_quadrature import (
    affine_cell_spectrum,
    crossing_spectra,
    primary_crossing_counts,
)
from kerr_sbi.line_spectrum import (
    compare_profiles,
    line_scene,
    line_spectrum,
    profile_distance,
    solid_angle_weights,
)
from kerr_sbi.persistence import write_json
from kerr_sbi.study import (
    PROJECT_ROOT,
    git_head,
    git_status,
    hash_training_identity,
    hash_tree,
    load_verified_protocol,
    renderer_repo_path,
    snapshot_files,
    utc_now,
    validate_run_name,
    verify_files,
    wall_deadline,
    write_protocol,
)
from kerr_sbi.study import (
    check_budget as _check_budget,
)
from kerr_sbi.transfer import Transfer, require, sha256

ROOT = PROJECT_ROOT
PARENT = ROOT / "runs/line_benchmark_20261011"
REFERENCE = ROOT / "runs/line_reference_refinement_20261011"


def check_budget(destination: Path, start: float, settings: dict) -> int:
    _, size = _check_budget(
        destination, start, settings["max_seconds"], settings["storage_budget_bytes"]
    )
    return size


def freeze(
    destination: Path,
    parent_dir: Path = PARENT,
    reference_dir: Path = REFERENCE,
    settings_path: Path = ROOT / "configs/line_compatibility.toml",
    renderer_repo: Path | None = None,
) -> None:
    require(not destination.exists(), "run directory already exists")
    parent = json.loads((parent_dir / "protocol.json").read_text())
    audit = json.loads((parent_dir / "audit_verified.json").read_text())
    verify_files(parent["protected"])
    verify_files(audit["input_hashes"])
    settings = tomllib.loads(settings_path.read_text())
    repo = renderer_repo_path(renderer_repo)
    protected_dirs = [ROOT / "runs", ROOT / ".tools"]
    if repo is not None and (repo / "crates").exists():
        protected_dirs.append(repo / "crates")
    protected = hash_tree(protected_dirs) | hash_training_identity(ROOT)
    inputs = [
        Path(__file__),
        ROOT / "src/kerr_sbi/line_quadrature.py",
        ROOT / "src/kerr_sbi/line_spectrum.py",
        ROOT / "src/kerr_sbi/transfer.py",
        ROOT / "src/kerr_sbi/study.py",
        ROOT / "src/kerr_sbi/visibility.py",
        ROOT / "tests/test_line_quadrature.py",
        ROOT / "tests/test_line_compatibility.py",
        settings_path,
        ROOT / "uv.lock",
        ROOT / "docs/LINE_COMPATIBILITY.md",
    ]
    destination.mkdir(parents=True)
    snapshot_files(inputs, destination / "inputs", indexed=True)
    rows = [
        {
            "name": f"a{spin:g}_i60_map",
            "scene": line_scene(
                parent["settings"],
                spin,
                settings["map_inclination_deg"],
                settings["map_supersample"],
                settings["map_distance"],
            ),
        }
        for spin in settings["map_spins"]
    ]
    require(len(rows) == settings["new_render_budget"], "render budget mismatch")
    protocol = {
        "frozen_utc": utc_now(),
        "settings": settings,
        "renders": rows,
        "renderer": parent["renderer"],
        "parent": str(parent_dir),
        "input_hashes": {str(path): sha256(path) for path in inputs},
        "protected": protected,
        "source_commit": git_head(ROOT),
        "working_tree": git_status(ROOT),
        "renderer_git_status": git_status(repo, porcelain=True),
        "reference": str(reference_dir),
        "scope": "Two coarse primary-map interface checks; retained regular-grid affine-cell "
        "diagnostics. No spatial convergence certificate or matched supersampled claim.",
        "runtime_model": {
            "R2000_regular9_seconds": 50.41525991699746,
            "R4000_regular9_seconds": 102.7102521669949,
            "observed_distance_ratio": 102.7102521669949 / 50.41525991699746,
            "R8000_linear_projection_seconds": 2 * 102.7102521669949,
            "R8000_attempts": 0,
            "reason": "Observed nearly linear distance cost with dl_max=5; old 180s cap is "
            "below the approximately 205s linear projection. No retry in this study.",
        },
    }
    write_protocol(destination, protocol)
    print(f"Frozen {len(rows)} sequential renders; 600s wall, 80MB storage caps", flush=True)


def load_retained(parent_dir: Path = PARENT) -> dict:
    return {
        row["name"]: Transfer.load(Path(row["command"][-1]))
        for row in json.loads((parent_dir / "renders.json").read_text())
    }


def map_study(
    destination: Path,
    protocol: dict,
    retained: dict,
    edges: np.ndarray,
    reference_dir: Path = REFERENCE,
) -> list:
    settings, records = protocol["settings"], []
    binary = protocol["renderer"]["binary_path"]
    require(sha256(Path(binary)) == protocol["renderer"]["binary_sha256"], "renderer changed")
    for row in protocol["renders"]:
        directory = destination / row["name"]
        directory.mkdir()
        configured = row["scene"] | {
            "output": [
                {"path": str(directory / "order.csv"), "kind": "image-order", "format": "csv"},
                {"path": str(directory / "redshift.csv"), "kind": "redshift", "format": "csv"},
            ]
        }
        config = directory / "scene.toml"
        config.write_text(tomli_w.dumps(configured))
        command = [binary, "render", str(config), "--transfer-export", str(directory / "transfer")]
        write_json(directory / "attempt.json", {"command": command, "started_utc": utc_now()})
        start = time.monotonic()
        with (directory / "render.log").open("x") as log:
            subprocess.run(
                command,
                stdout=log,
                stderr=log,
                check=True,
                timeout=settings["render_timeout_seconds"],
            )
        seconds = time.monotonic() - start
        transfer = Transfer.load(directory / "transfer")
        require(
            transfer.metadata["git_revision"] == protocol["renderer"]["source_commit"],
            "build mismatch",
        )
        counts = primary_crossing_counts(transfer, directory / "order.csv")
        g_map = np.loadtxt(directory / "redshift.csv", delimiter=",").ravel()
        np.testing.assert_allclose(
            g_map,
            transfer.samples["g"],
            rtol=0,
            atol=settings["map_energy_absolute_tolerance"],
            equal_nan=True,
        )
        reference_name = row["name"].replace("_map", "")
        old = retained[reference_name + ("_n9" if reference_name == "a0.9_i60" else "_base")]
        n = old.metadata["resolved_scene"]["camera"]["supersample"]
        centers = old.samples[old.samples["sample_index"] == (n * n // 2)]
        require(
            np.array_equal(centers["has_intersection"], transfer.samples["has_intersection"]),
            "nested-grid hit mismatch",
        )
        require(
            np.array_equal(centers["outcome"], transfer.samples["outcome"]),
            "nested outcome mismatch",
        )
        for name, tolerance in (
            ("g", settings["map_energy_absolute_tolerance"]),
            ("radius", settings["map_radius_absolute_tolerance"]),
        ):
            np.testing.assert_allclose(
                centers[name], transfer.samples[name], rtol=0, atol=tolerance, equal_nan=True
            )
        parts = crossing_spectra(transfer, counts, edges)
        all_spectrum = parts["all"]
        np.testing.assert_allclose(
            parts["direct"]["bin_flux"] + parts["higher_order"]["bin_flux"],
            all_spectrum.bin_flux,
            rtol=settings["partition_relative_tolerance"],
            atol=0,
        )
        reference = np.load(reference_dir / f"{reference_name}.npz")["reference_probability"]
        record = {
            "name": row["name"],
            "seconds": seconds,
            "command": command,
            "diagnostics": transfer.diagnostics(),
            "map_alignment_passed": True,
            "nested_grid_passed": True,
            "partition_passed": True,
            "direct_hits": parts["direct"]["hits"],
            "higher_order_hits": parts["higher_order"]["hits"],
            "higher_order_flux_fraction": parts["higher_order"]["total_flux"]
            / all_spectrum.total_flux,
            "hit_crossing_counts": {
                str(k): int(np.sum((counts == k) & (transfer.samples["has_intersection"] == 1)))
                for k in np.unique(counts)
            },
            "direct_vs_all": profile_distance(
                parts["direct"]["bin_flux"], all_spectrum.bin_flux, edges
            ),
            "direct_vs_reference_descriptive": compare_profiles(
                parts["direct"]["bin_flux"], reference, edges, settings["comparison"]
            ),
            "sampling_converged": False,
        }
        np.savez(
            directory / "spectra.npz",
            edges_keV=edges,
            all_flux=all_spectrum.bin_flux,
            direct_flux=parts["direct"]["bin_flux"],
            higher_flux=parts["higher_order"]["bin_flux"],
        )
        write_json(directory / "result.json", record)
        records.append(record)
        print(
            f"Map {row['name']}: {seconds:.2f}s; {record['higher_order_hits']} higher-order hits",
            flush=True,
        )
    return records


def quadrature_study(
    destination: Path,
    protocol: dict,
    retained: dict,
    edges: np.ndarray,
    parent_dir: Path = PARENT,
    reference_dir: Path = REFERENCE,
) -> dict:
    settings = protocol["settings"]
    spectra = {name: line_spectrum(transfer, edges) for name, transfer in retained.items()}
    cells, details = {}, {}
    reference = np.load(reference_dir / "a0.9_i60.npz")["reference_probability"]
    for name in settings["quadrature_sources"]:
        cells[name], details[name] = affine_cell_spectrum(retained[name], edges)
        require(
            cells[name].outside_fraction <= settings["outside_fraction_max"], "cell band overflow"
        )
        details[name]["vs_reference_descriptive"] = compare_profiles(
            cells[name].probability, reference, edges, settings["comparison"]
        )
        details[name]["point_vs_reference_descriptive"] = compare_profiles(
            spectra[name].probability, reference, edges, settings["comparison"]
        )
    comparisons = {}
    for method, collection in (("point", spectra), ("cell", cells)):
        for first, second, gate in (
            ("base", "n7", "sampling_check"),
            ("n7", "n9", "sampling_check"),
            ("n9", "jitter", "sampling_check"),
            ("n9", "tight", "tolerance_check"),
            ("R2000", "n9", "distance_check"),
        ):
            a = collection["a0.9_i60_" + first]
            b = collection.get("a0.9_i60_" + second, spectra["a0.9_i60_" + second])
            metrics = compare_profiles(a.probability, b.probability, edges, settings[gate])
            metrics["relative_flux_change"] = abs(a.total_flux - b.total_flux) / b.total_flux
            if gate == "sampling_check":
                metrics["passed"] &= (
                    metrics["relative_flux_change"] <= settings["sampling_relative_flux_max"]
                )
            metrics["interpretation"] = (
                "cell-to-point pattern diagnostic"
                if method == "cell" and second == "jitter"
                else "same estimator"
            )
            comparisons[f"{method}_{first}_to_{second}"] = metrics
    historical = json.loads((parent_dir / "analysis_verified.json").read_text())
    for first, second in (("base", "n7"), ("n7", "n9"), ("n9", "jitter")):
        saved = historical["sampling"][f"a0.9_i60_{first}_to_a0.9_i60_{second}"]
        for metric in settings["sampling_check"]:
            require(
                abs(comparisons[f"point_{first}_to_{second}"][metric] - saved[metric]) < 1e-12,
                "retained sampling audit does not reproduce",
            )
    radial = {}
    for suffix in ("base", "n7", "n9", "jitter"):
        transfer = retained["a0.9_i60_" + suffix]
        s = transfer.samples
        mass = transfer.intensity(3, 3) * solid_angle_weights(transfer)
        edges_r = [transfer.metadata["effective_r_in"], 4, 8, 15, 30.000000001]
        profiles = [
            np.histogram(
                6.4
                * s["g"][(s["has_intersection"] == 1) & (s["radius"] >= lo) & (s["radius"] < hi)],
                bins=edges,
                weights=mass[
                    (s["has_intersection"] == 1) & (s["radius"] >= lo) & (s["radius"] < hi)
                ],
            )[0]
            / mass.sum()
            for lo, hi in zip(edges_r[:-1], edges_r[1:], strict=True)
        ]
        radial[suffix] = np.array(profiles)
    radial_differences = {
        f"{first}_to_{second}": (0.5 * np.abs(radial[first] - radial[second]).sum(axis=1)).tolist()
        for first, second in (("base", "n7"), ("n7", "n9"), ("n9", "jitter"))
    }
    arrays = {"edges_keV": edges, "reference": reference}
    arrays.update({f"point_{k}": v.probability for k, v in spectra.items()})
    arrays.update({f"cell_{k}": v.probability for k, v in cells.items()})
    arrays.update({f"radial_{k}": v for k, v in radial.items()})
    np.savez(destination / "quadrature.npz", **arrays)
    return {
        "comparisons": comparisons,
        "cell_details": details,
        "radial_half_l1": radial_differences,
        "historical_sampling_reproduced": True,
        "image_order_matched": False,
        "jitter_cell_estimator_supported": False,
        "benchmark_validated": False,
    }


def figures(destination: Path, maps: list, quadrature: dict) -> None:
    (destination / "figures").mkdir()
    data = np.load(destination / "quadrature.npz")
    x = (data["edges_keV"][:-1] + data["edges_keV"][1:]) / 2
    fig, axes = plt.subplots(2, 2, figsize=(12, 7), constrained_layout=True)
    for column, method in enumerate(("point", "cell")):
        axes[0, column].plot(x, data["reference"], color="black", label="RELLINE 3840→120")
        for suffix, n in (("base", 5), ("n7", 7), ("n9", 9)):
            y = data[f"{method}_a0.9_i60_{suffix}"]
            axes[0, column].plot(x, y, lw=1, label=f"{n}×{n}")
            axes[1, column].plot(x, y - data["reference"], lw=1)
        axes[0, column].set_title(f"{method.capitalize()} quadrature; full first-hit observable")
        axes[0, column].set_ylabel("Photon probability per 100 eV")
        axes[0, column].legend(fontsize=8)
        axes[1, column].axhline(0, color="black", lw=0.5)
        axes[1, column].set_ylabel("Probability minus RELLINE")
        axes[1, column].set_xlabel("Energy (keV)")
        for ax in axes[:, column]:
            ax.set_xlim(1, 9)
    fig.savefig(destination / "figures/quadrature.png", dpi=150)
    plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), constrained_layout=True)
    keys = ("base_to_n7", "n7_to_n9", "n9_to_jitter")
    for offset, method in ((-0.18, "point"), (0.18, "cell")):
        values = [quadrature["comparisons"][f"{method}_{key}"]["total_variation"] for key in keys]
        axes[0].bar(np.arange(3) + offset, values, width=0.36, label=method)
    axes[0].axhline(0.02, color="black", ls="--", label="Frozen TV bound")
    axes[0].set_xticks(range(3), ["5→7", "7→9", "9→point jitter9"])
    axes[0].set_ylabel("Total variation")
    axes[0].set_title("Cell/jitter comparison changes estimator")
    axes[0].legend(fontsize=8)
    for key, values in quadrature["radial_half_l1"].items():
        axes[1].plot(range(4), values, "o-", label=key)
    axes[1].set_xticks(range(4), ["ISCO–4", "4–8", "8–15", "15–30"])
    axes[1].set_xlabel("Emission radius (M); no image-order attribution")
    axes[1].set_ylabel("Half L1 of radial contribution / full flux")
    axes[1].set_title("Radial contributions can cancel")
    axes[1].legend(fontsize=8)
    fig.savefig(destination / "figures/sampling.png", dpi=150)
    plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), constrained_layout=True)
    cmap = ListedColormap(["#eeeeee", "#3877ac", "#ee9933", "#993399"])
    norm = BoundaryNorm([-1.5, -0.5, 0.5, 1.5, 2.5], cmap.N)
    for ax, record in zip(axes, maps, strict=True):
        directory = destination / record["name"]
        transfer = Transfer.load(directory / "transfer")
        counts = primary_crossing_counts(transfer, directory / "order.csv")
        hits = transfer.samples["has_intersection"].astype(bool)
        classification = np.where(hits, np.minimum(counts, 2), -1).reshape(64, 64)
        im = ax.imshow(classification, extent=[-35, 35, -35, 35], cmap=cmap, norm=norm)
        ax.set_title(
            f"{record['name']}: 64² rays, unconverged\n"
            f"HO photon fraction {record['higher_order_flux_fraction']:.3%}"
        )
        ax.set_xlabel("Local screen u × R (M)")
        ax.set_ylabel("Local screen v × R (M)")
    bar = fig.colorbar(im, ax=axes, ticks=[-1, 0, 1, 2], shrink=0.8)
    bar.ax.set_yticklabels(["Miss", "0 prior", "1 prior", "≥2 prior"])
    fig.savefig(destination / "figures/crossings.png", dpi=150)
    plt.close(fig)


def execute(destination: Path) -> None:
    require(not (destination / "execution.json").exists(), "run already attempted")
    protocol = load_verified_protocol(destination)
    verify_files(protocol["input_hashes"])
    verify_files(protocol["protected"])
    parent_dir = Path(protocol.get("parent", str(PARENT)))
    reference_dir = Path(protocol.get("reference", str(REFERENCE)))
    start = time.monotonic()
    write_json(destination / "execution.json", {"started_utc": utc_now()})
    try:
        with wall_deadline(protocol["settings"]["max_seconds"], "study wall budget exceeded"):
            retained = load_retained(parent_dir)
            edges = np.load(reference_dir / "a0.9_i60.npz")["edges_keV"]
            maps = map_study(destination, protocol, retained, edges, reference_dir)
            check_budget(destination, start, protocol["settings"])
            quadrature = quadrature_study(
                destination, protocol, retained, edges, parent_dir, reference_dir
            )
            write_json(destination / "quadrature.json", quadrature)
            figures(destination, maps, quadrature)
            verify_files(protocol["protected"])
            size = check_budget(destination, start, protocol["settings"])
            summary = {
                "maps": maps,
                "quadrature": quadrature,
                "new_render_count": len(maps),
                "render_seconds": sum(row["seconds"] for row in maps),
                "execution_seconds": time.monotonic() - start,
                "bytes_before_summary": size,
                "protected_files_checked": len(protocol["protected"]),
                "protected_unchanged": True,
                "matched_supersampled_comparison": "unsupported; prior crossings absent per subray",
                "spatial_convergence": "unresolved; reconstruction diagnostic only",
                "benchmark_validated": False,
            }
            write_json(destination / "summary.json", summary)
            check_budget(destination, start, protocol["settings"])
            write_json(
                destination / "products.json",
                {
                    str(p.relative_to(destination)): sha256(p)
                    for p in destination.rglob("*")
                    if p.is_file()
                },
            )
            print(
                json.dumps(
                    {
                        k: summary[k]
                        for k in (
                            "new_render_count",
                            "render_seconds",
                            "execution_seconds",
                            "protected_files_checked",
                        )
                    }
                ),
                flush=True,
            )
    except BaseException as exc:
        write_json(
            destination / "failure.json",
            {"type": type(exc).__name__, "message": str(exc), "seconds": time.monotonic() - start},
        )
        raise


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run image-order map probes and affine-cell quadrature diagnostics."
    )
    parser.add_argument("--run", required=True)
    parser.add_argument("--freeze", action="store_true")
    parser.add_argument("--parent", type=Path, default=PARENT)
    parser.add_argument("--reference", type=Path, default=REFERENCE)
    parser.add_argument("--settings", type=Path, default=ROOT / "configs/line_compatibility.toml")
    parser.add_argument("--renderer-repo", type=Path, default=None)
    args = parser.parse_args()
    destination = ROOT / "runs" / validate_run_name(args.run)
    if args.freeze:
        freeze(destination, args.parent, args.reference, args.settings, args.renderer_repo)
    else:
        execute(destination)


if __name__ == "__main__":
    main()
