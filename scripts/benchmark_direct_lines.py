import argparse
import json
import subprocess
import time
import tomllib
from pathlib import Path

import matplotlib
import numpy as np
import tomli_w

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from kerr_sbi.direct_line import OrderedTransfer, expanded_grid_comparison, ordered_line_spectrum
from kerr_sbi.line_spectrum import (
    compare_profiles,
    line_scene,
    line_spectrum,
    solid_angle_weights,
)
from kerr_sbi.persistence import write_json
from kerr_sbi.study import (
    PROJECT_ROOT,
    check_budget,
    git_head,
    git_status,
    hash_tree,
    load_verified_protocol,
    snapshot_files,
    utc_now,
    validate_run_name,
    verify_files,
    wall_deadline,
    write_protocol,
)
from kerr_sbi.transfer import Transfer, require, sha256

ROOT = PROJECT_ROOT
PARENT = ROOT / "runs/line_benchmark_20261011"
COMPATIBILITY = ROOT / "runs/line_compatibility_20261011"
REFERENCE = ROOT / "runs/line_reference_refinement_20261011"


def plan(settings: dict) -> list[dict]:
    rows = []

    def append(name, width, distance, spin, shifted=False, tight=False, timeout=None):
        configured = line_scene(
            settings | {"width": width},
            spin,
            settings["inclination"],
            1,
            distance,
            jitter=shifted,
            tight=tight,
        )
        rows.append(
            {
                "name": name,
                "scene": configured,
                "timeout_seconds": timeout or settings["normal_timeout"],
                "estimated_seconds": 102.7102521669949 * (width / 576) ** 2 * distance / 4000,
            }
        )

    spin, distance = settings["selected_spin"], settings["distance"]
    for width in settings["widths"]:
        append(f"regular{width}", width, distance, spin)
    width = settings["widths"][-1]
    append("shifted", width, distance, spin, shifted=True)
    append("tight", width, distance, spin, tight=True)
    append("near", width, settings["near_distance"], spin, timeout=settings["near_timeout"])
    append("far", width, settings["far_distance"], spin, timeout=settings["far_timeout"])
    append("control", settings["widths"][0], distance, settings["control_spin"])
    return rows


def validate_settings(settings: dict) -> None:
    parent = tomllib.loads((ROOT / "configs/line_benchmark.toml").read_text())
    for key in (
        "sampling_check",
        "comparison",
        "tolerance_check",
        "distance_check",
        "sampling_relative_flux_max",
        "outside_fraction_max",
        "r_out",
        "emissivity_index",
        "rest_energy_keV",
        "screen_half_width",
        "distance",
        "selected_spin",
    ):
        require(settings[key] == parent[key], f"changed inherited acceptance: {key}")
    require(settings["widths"] == [576, 704, 832], "unexpected frozen grid sequence")
    require(settings["primary_estimator"] == "direct_cell", "primary estimator changed")
    require(len(plan(settings)) == settings["new_render_budget"] == 8, "render budget mismatch")


def freeze(
    destination: Path,
    compatibility_dir: Path = COMPATIBILITY,
    settings_path: Path = ROOT / "configs/line_direct.toml",
) -> None:
    require(not destination.exists(), "run directory already exists")
    settings = tomllib.loads(settings_path.read_text())
    validate_settings(settings)
    previous = json.loads((compatibility_dir / "protocol.json").read_text())
    verify_files(previous["protected"])
    verify_files(previous["input_hashes"])
    verify_files(
        json.loads((compatibility_dir / "delivery_hashes.json").read_text()),
        root=compatibility_dir,
    )
    protected = dict(previous["protected"]) | hash_tree([ROOT / "runs", ROOT / ".tools"])
    inputs = [
        Path(__file__),
        ROOT / "src/kerr_sbi/direct_line.py",
        ROOT / "src/kerr_sbi/line_quadrature.py",
        ROOT / "src/kerr_sbi/line_spectrum.py",
        ROOT / "src/kerr_sbi/transfer.py",
        ROOT / "src/kerr_sbi/study.py",
        ROOT / "src/kerr_sbi/visibility.py",
        ROOT / "src/kerr_sbi/persistence.py",
        ROOT / "tests/test_direct_line.py",
        ROOT / "tests/test_direct_benchmark.py",
        settings_path,
        ROOT / "docs/LINE_DIRECT.md",
        ROOT / "uv.lock",
    ]
    destination.mkdir(parents=True)
    snapshot_files(inputs, destination / "inputs", indexed=True)
    renders = plan(settings)
    protocol = {
        "frozen_utc": utc_now(),
        "settings": settings,
        "renders": renders,
        "renderer": previous["renderer"],
        "protected": protected,
        "input_hashes": {str(p): sha256(p) for p in inputs},
        "source_commit": git_head(ROOT),
        "working_tree": git_status(ROOT),
        "scope": "Selected direct-image study, a=0.9 i=60, plus one a=0 diagnostic. "
        "No six-case certification, inference, training or reserved-test access.",
        "resolution_permission": "Explicit approval for 576–832 pixel maps required before "
        "execution (CLAUDE.md section 2).",
        "estimated_render_seconds": sum(r["estimated_seconds"] for r in renders),
        "runtime_scaling": "102.7103s at 576 squared rays and R4000; "
        "scale by width squared and camera distance. "
        "Observed R4000/R2000 runtime ratio 2.037; R8000 receives an 840s cap.",
    }
    write_protocol(destination, protocol)
    print(
        f"Prepared {len(renders)} renders; projected {protocol['estimated_render_seconds']:.1f}s. "
        "No renders started."
    )


def budget(destination: Path, start: float, settings: dict) -> float:
    remaining, _ = check_budget(
        destination, start, settings["max_seconds"], settings["storage_budget_bytes"]
    )
    return remaining


def run_render(destination: Path, row: dict, protocol: dict, remaining: float) -> tuple:
    directory = destination / row["name"]
    directory.mkdir()
    config = row["scene"] | {
        "output": [
            {"path": str(directory / "order.csv"), "kind": "image-order", "format": "csv"},
            {"path": str(directory / "redshift.csv"), "kind": "redshift", "format": "csv"},
        ]
    }
    (directory / "scene.toml").write_text(tomli_w.dumps(config))
    binary = protocol["renderer"]["binary_path"]
    require(sha256(Path(binary)) == protocol["renderer"]["binary_sha256"], "renderer changed")
    command = [
        binary,
        "render",
        str(directory / "scene.toml"),
        "--transfer-export",
        str(directory / "transfer"),
    ]
    timeout = min(row["timeout_seconds"], remaining)
    write_json(
        directory / "attempt.json",
        {"command": command, "timeout_seconds": timeout, "started_utc": utc_now()},
    )
    start = time.monotonic()
    print(f"Rendering {row['name']} (cap {timeout:.1f}s)", flush=True)
    with (directory / "render.log").open("x") as log:
        subprocess.run(command, stdout=log, stderr=log, check=True, timeout=timeout)
    seconds = time.monotonic() - start
    write_json(directory / "render_completed.json", {"seconds": seconds})
    ordered = OrderedTransfer.load(directory, protocol["settings"]["map_g_atol"])
    require(
        ordered.transfer.metadata["git_revision"] == protocol["renderer"]["source_commit"],
        "export build mismatch",
    )
    return ordered, dict(
        name=row["name"],
        seconds=seconds,
        command=command,
        diagnostics=ordered.transfer.diagnostics(),
        map_alignment_passed=True,
    )


def reduce_render(
    directory: Path, ordered: OrderedTransfer, settings: dict, edges: np.ndarray
) -> tuple:
    arrays, metrics, results = {"edges_keV": edges}, {}, {}
    for selection in ("all", "direct"):
        for method in ("point", "cell"):
            key = f"{selection}_{method}"
            spectrum, detail = ordered_line_spectrum(
                ordered, edges, method=method, image_order=selection
            )
            require(
                spectrum.outside_fraction <= settings["outside_fraction_max"], "out-of-band flux"
            )
            results[key] = spectrum
            arrays[key] = spectrum.probability
            metrics[key] = dict(
                **detail,
                total_flux=spectrum.total_flux,
                mean_energy_keV=spectrum.mean_energy_keV,
                outside_fraction=spectrum.outside_fraction,
            )
    samples = ordered.transfer.samples
    higher = (samples["has_intersection"] == 1) & (ordered.prior_crossings > 0)
    mass = ordered.transfer.intensity(3, 3) * solid_angle_weights(ordered.transfer)
    high_bins = np.histogram(6.4 * samples["g"][higher], bins=edges, weights=mass[higher])[0]
    np.testing.assert_allclose(
        results["all_point"].bin_flux,
        results["direct_point"].bin_flux + high_bins,
        rtol=settings["partition_relative_tolerance"],
        atol=1e-20,
    )
    arrays.update(
        higher_flux=high_bins,
        direct_flux=results["direct_point"].bin_flux,
        all_flux=results["all_point"].bin_flux,
        crossing_counts=ordered.prior_crossings,
        hit=samples["has_intersection"],
    )
    w, h = ordered.transfer.metadata["width"], ordered.transfer.metadata["height"]
    ring = (samples["pixel_index"] % w == 0) | (samples["pixel_index"] % w == w - 1)
    ring |= (samples["pixel_index"] // w == 0) | (samples["pixel_index"] // w == h - 1)
    metrics["outer_ring_hits"] = int(np.sum(ring & (samples["has_intersection"] == 1)))
    require(metrics["outer_ring_hits"] == 0, "emitting screen edge hits")
    np.savez(directory / "spectra.npz", **arrays)
    return results, metrics


def assess(spectra: dict, records: dict, protocol: dict, edges: np.ndarray, bridge: dict) -> dict:
    settings = protocol["settings"]
    widths = [f"regular{n}" for n in settings["widths"]]
    pairs = [
        (widths[0], widths[1], "sampling_check"),
        (widths[1], widths[2], "sampling_check"),
        (widths[2], "shifted", "sampling_check"),
        (widths[2], "tight", "tolerance_check"),
        ("near", widths[2], "distance_check"),
        (widths[2], "far", "distance_check"),
    ]
    comparisons = {}
    for estimator in ("direct_cell", "direct_point", "all_cell", "all_point"):
        comparisons[estimator] = {}
        for first, second, gate in pairs:
            key = f"{first}_to_{second}"
            if first not in spectra or second not in spectra:
                comparisons[estimator][key] = {
                    "status": "unsupported: missing export",
                    "passed": False,
                }
                continue
            a, b = spectra[first][estimator], spectra[second][estimator]
            result = compare_profiles(a.probability, b.probability, edges, settings[gate])
            result["relative_flux_change"] = abs(a.total_flux - b.total_flux) / b.total_flux
            if gate == "sampling_check":
                result["passed"] &= (
                    result["relative_flux_change"] <= settings["sampling_relative_flux_max"]
                )
            if gate == "distance_check":
                result["flux_gate_applied"] = False
            comparisons[estimator][key] = result
    reference_checks = {}
    for name in spectra:
        spin = settings["control_spin"] if name == "control" else settings["selected_spin"]
        reference = np.load(REFERENCE / f"a{spin:g}_i60.npz")["reference_probability"]
        reference_checks[name] = {
            estimator: compare_profiles(value.probability, reference, edges, settings["comparison"])
            for estimator, value in spectra[name].items()
        }
    tolerance_labels = {"passed": False, "status": "unsupported: missing export"}
    if widths[2] in records and "tight" in records:
        a = np.load(Path(records[widths[2]]["directory"]) / "spectra.npz")
        b = np.load(Path(records["tight"]["directory"]) / "spectra.npz")
        both = (a["hit"] == 1) & (b["hit"] == 1)
        tolerance_labels = {
            "hit_changes": int(np.sum(a["hit"] != b["hit"])),
            "hit_crossing_count_changes": int(
                np.sum(a["crossing_counts"][both] != b["crossing_counts"][both])
            ),
        }
        tolerance_labels["passed"] = all(v == 0 for v in tolerance_labels.values())
    primary = settings["primary_estimator"]
    selected_pass = (
        bool(bridge.get("passed"))
        and tolerance_labels["passed"]
        and all(c["passed"] for c in comparisons[primary].values())
        and reference_checks.get(widths[2], {}).get(primary, {}).get("passed", False)
    )
    return dict(
        comparisons=comparisons,
        reference_comparisons=reference_checks,
        tolerance_labels=tolerance_labels,
        bridge=bridge,
        selected_case_numerical_checks_passed=selected_pass,
        all_six_cases_checked=False,
        benchmark_validated=False,
        reference_table_and_radial_error="unrefined",
        infinity_error_bound="not established",
    )


def publish(
    destination: Path,
    protocol: dict,
    spectra: dict,
    records: dict,
    assessment: dict,
    seconds: float,
    failure: dict | None,
    preservation: dict,
) -> None:
    attempts = len(list(destination.glob("*/attempt.json")))
    completed = [json.loads(p.read_text()) for p in destination.glob("*/render_completed.json")]
    summary = dict(
        **assessment,
        renders=records,
        render_count=len(records),
        render_attempts=attempts,
        completed_renderer_processes=len(completed),
        completed_renderer_seconds=sum(row["seconds"] for row in completed),
        render_seconds=sum(r["seconds"] for r in records.values()),
        execution_seconds=seconds,
        failure=failure,
        preservation=preservation,
    )
    write_json(destination / "summary.json", summary)
    text = [
        "# Matched direct-image line study",
        "",
        f"Selected-case finite checks: {assessment['selected_case_numerical_checks_passed']}.",
        "The full six-case benchmark remains unvalidated.",
        "",
        f"Render attempts: {attempts}; completed processes: {len(completed)}; "
        f"evaluated exports: {len(records)}/{protocol['settings']['new_render_budget']}.",
        f"Failure: {failure}.",
        "",
        "| Direct-cell check | TV | CDF max | Centroid difference (keV) | Pass |",
        "|---|---:|---:|---:|---|",
    ]
    for key, row in assessment["comparisons"]["direct_cell"].items():
        text.append(
            f"| {key} | {row.get('total_variation', 'unavailable')} | "
            f"{row.get('cdf_max', 'unavailable')} | "
            f"{row.get('centroid_difference_keV', 'unavailable')} | {row['passed']} |"
        )
    text += [
        "",
        "Primary estimator and thresholds were frozen before rendering. Both spatial",
        "steps, the same-estimator shifted pattern, tolerance, both distance steps, bridge,",
        "label stability and reference comparison are required for selected-case acceptance.",
        "The shift is a deterministic translated lattice, not an independent random ensemble.",
        "Finite camera checks do not bound the remaining error at infinity. The fixed",
        "RELLINE transfer table and radial interpolation have not been refined.",
        "",
        "Per-export all/direct profiles, photon fractions, fallback contributions and",
        "ray diagnostics are retained in summary.json and each spectra.npz.",
        "No inference, training, reserved-test use or external renderer modification.",
        "No in-place reruns; reproduce using a fresh --run and the frozen inputs.",
    ]
    if spectra:
        fig, axes = plt.subplots(2, 1, figsize=(10, 7), constrained_layout=True)
        for name in [f"regular{n}" for n in protocol["settings"]["widths"]]:
            if name not in spectra:
                continue
            s = spectra[name]["direct_cell"]
            x = (s.edges_keV[1:] + s.edges_keV[:-1]) / 2
            reference = np.load(REFERENCE / "a0.9_i60.npz")["reference_probability"]
            axes[0].plot(x, s.probability, label=name)
            axes[1].plot(x, s.probability - reference, label=name)
        if any(name.startswith("regular") for name in spectra):
            axes[0].plot(x, reference, color="black", label="RELLINE 3840→120")
        axes[0].set_ylabel("Direct photon probability / 100 eV")
        axes[1].set_ylabel("Probability minus RELLINE")
        axes[1].set_xlabel("Energy (keV)")
        axes[0].legend()
        axes[1].axhline(0, color="black", lw=0.5)
        fig.savefig(destination / "profiles.png", dpi=150)
        plt.close(fig)
        text += ["", "![Direct profiles and quantitative residuals](profiles.png)"]
    (destination / "RESULTS.md").write_text("\n".join(text) + "\n")


def execute(destination: Path) -> None:
    require(not (destination / "execution.json").exists(), "run already attempted")
    protocol = load_verified_protocol(destination)
    verify_files(protocol["input_hashes"])
    verify_files(protocol["protected"])
    settings = protocol["settings"]
    validate_settings(settings)
    edges = np.load(REFERENCE / "a0.9_i60.npz")["edges_keV"]
    start = time.monotonic()
    write_json(destination / "execution.json", {"started_utc": utc_now()})
    spectra, records, bridge, failure = {}, {}, {}, None
    try:
        with wall_deadline(settings["max_seconds"], "study work-phase time budget exhausted"):
            for row in protocol["renders"]:
                remaining = budget(destination, start, settings)
                ordered, record = run_render(destination, row, protocol, remaining)
                name, directory = row["name"], destination / row["name"]
                values, metrics = reduce_render(directory, ordered, settings, edges)
                spectra[name] = values
                records[name] = dict(**record, directory=str(directory), spectra=metrics)
                write_json(directory / "result.json", records[name])
                if name == f"regular{settings['widths'][0]}":
                    original = next(
                        r
                        for r in json.loads((PARENT / "renders.json").read_text())
                        if r["name"] == "a0.9_i60_n9"
                    )
                    retained = Transfer.load(Path(original["command"][-1]))
                    bridge = expanded_grid_comparison(
                        retained,
                        ordered.transfer,
                        settings["bridge_g_atol"],
                        settings["bridge_radius_atol"],
                    )
                    old_profile = line_spectrum(retained, edges).probability
                    bridge["profile_max_difference"] = float(
                        np.max(abs(old_profile - values["all_point"].probability))
                    )
                    bridge["passed"] &= (
                        bridge["profile_max_difference"] <= settings["bridge_profile_atol"]
                    )
                    write_json(destination / "bridge.json", bridge)
                    require(bridge["passed"], "expanded-grid representation bridge failed")
                budget(destination, start, settings)
                del ordered
    except BaseException as exc:
        failure = {
            "type": type(exc).__name__,
            "message": str(exc),
            "seconds": time.monotonic() - start,
        }
        write_json(destination / "failure.json", failure)
    preservation = {"passed": True, "files_checked": len(protocol["protected"])}
    try:
        verify_files(protocol["protected"])
    except (ValueError, OSError) as exc:
        preservation = {"passed": False, "error": str(exc)}
    if failure is None:
        try:
            budget(destination, start, settings)
        except ValueError as exc:
            failure = {
                "type": type(exc).__name__,
                "message": str(exc),
                "seconds": time.monotonic() - start,
            }
            write_json(destination / "failure.json", failure)
    assessment = assess(spectra, records, protocol, edges, bridge)
    if failure or not preservation["passed"]:
        assessment["selected_case_numerical_checks_passed"] = False
    publish(
        destination,
        protocol,
        spectra,
        records,
        assessment,
        time.monotonic() - start,
        failure,
        preservation,
    )
    write_json(
        destination / "products.json",
        {str(p.relative_to(destination)): sha256(p) for p in destination.rglob("*") if p.is_file()},
    )
    if failure or not preservation["passed"]:
        raise SystemExit(1)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Freeze or execute the one-ray-per-pixel matched direct-image line benchmark."
    )
    parser.add_argument("--run", required=True)
    parser.add_argument("--freeze", action="store_true")
    parser.add_argument("--compatibility", type=Path, default=COMPATIBILITY)
    parser.add_argument("--settings", type=Path, default=ROOT / "configs/line_direct.toml")
    args = parser.parse_args()
    destination = ROOT / "runs" / validate_run_name(args.run)
    if args.freeze:
        freeze(destination, args.compatibility, args.settings)
    else:
        execute(destination)


if __name__ == "__main__":
    main()
