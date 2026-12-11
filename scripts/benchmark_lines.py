import argparse
import json
import os
import subprocess
import time
import tomllib
from pathlib import Path

import numpy as np

from kerr_sbi.line_spectrum import compare_profiles, line_scene, line_spectrum
from kerr_sbi.persistence import write_json
from kerr_sbi.study import (
    PROJECT_ROOT,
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
from kerr_sbi.transfer import GeometryCache, geometry_key, require, sha256

ROOT = PROJECT_ROOT
scene = line_scene
compare = compare_profiles


def case_name(spin: float, inclination: float) -> str:
    return f"a{spin:g}_i{inclination:g}"


def plan(settings: dict) -> list[dict]:
    s, distance = settings, settings["distance"]
    rows = []
    for spin in s["spins"]:
        for inclination in s["inclinations"]:
            name = case_name(spin, inclination)
            rows.append(
                dict(
                    name=name + "_base",
                    case=name,
                    scene=line_scene(s, spin, inclination, s["sampling"][0], distance),
                )
            )
    spin, inclination = s["selected_spin"], s["selected_inclination"]
    name = case_name(spin, inclination)
    for n in s["sampling"][1:]:
        rows.append(
            dict(
                name=name + f"_n{n}",
                case=name,
                scene=line_scene(s, spin, inclination, n, distance),
            )
        )
    n = s["sampling"][-1]
    rows.extend(
        [
            dict(
                name=name + "_jitter",
                case=name,
                scene=line_scene(s, spin, inclination, n, distance, jitter=True),
            ),
            dict(
                name=name + "_tight",
                case=name,
                scene=line_scene(s, spin, inclination, n, distance, tight=True),
            ),
        ]
    )
    for radius in s["distance_checks"]:
        rows.append(
            dict(
                name=name + f"_R{radius:g}",
                case=name,
                scene=line_scene(s, spin, inclination, n, radius),
            )
        )
    return rows


def freeze(args: argparse.Namespace, destination: Path) -> None:
    require(not destination.exists(), "run directory already exists")
    settings = tomllib.loads(args.settings.read_text())
    require(settings["image_order_matched"] is False, "image-order equivalence is not established")
    require(len(settings["sampling"]) == 3, "two successive sampling refinements required")
    require(settings["reference_bin_factors"] == [1, 2, 4], "reference factors must be 1,2,4")
    identity = json.loads(args.renderer_identity.read_text())
    reference = json.loads(args.reference_identity.read_text())
    verify_files(reference["files"])
    require(sha256(Path(identity["binary_path"])) == identity["binary_sha256"], "renderer changed")
    rows = plan(settings)
    cached = args.timing_run.resolve() / "geometry"
    selected = case_name(settings["selected_spin"], settings["selected_inclination"])
    for row in rows:
        row["reuse"] = row["name"] == selected + "_base"
        if row["reuse"]:
            path = cached / geometry_key(row["scene"], identity) / "cache.json"
            require(path.exists(), "timing geometry does not match frozen study")
    require(
        sum(not r["reuse"] for r in rows) == settings["new_render_budget"], "render budget mismatch"
    )
    protected = hash_tree(
        [
            *[p for p in (ROOT / "runs").iterdir() if p.is_dir()],
            ROOT / ".tools/nullgeo",
            args.renderer_identity.resolve().parent,
        ]
    )
    inputs = [
        Path(__file__),
        ROOT / "src/kerr_sbi/line_spectrum.py",
        ROOT / "src/kerr_sbi/transfer.py",
        ROOT / "src/kerr_sbi/study.py",
        ROOT / "src/kerr_sbi/persistence.py",
        ROOT / "src/kerr_sbi/visibility.py",
        ROOT / "tests/test_line_spectrum.py",
        ROOT / "tests/test_line_benchmark.py",
        ROOT / "docs/LINE_BENCHMARK.md",
        ROOT / "uv.lock",
        args.settings,
        args.renderer_identity,
        args.reference_identity,
    ]
    destination.mkdir()
    snapshot_files(inputs, destination / "inputs", indexed=True)
    protocol = dict(
        frozen_utc=utc_now(),
        settings=settings,
        renders=rows,
        renderer=identity,
        reference=reference,
        cached_geometry=str(cached),
        input_hashes={str(p.resolve()): sha256(p) for p in inputs},
        protected=protected,
        source_commit=git_head(ROOT),
        working_tree=git_status(ROOT),
        scope="Six-profile comparison pilot; numerical refinement only for a=0.9,i=60. "
        "Image-order conventions differ. No full validation, inference or training.",
    )
    write_protocol(destination, protocol)
    print(f"Frozen {len(rows)} exports, {settings['new_render_budget']} new renders", flush=True)


def reference_profiles(destination: Path, protocol: dict, edges: np.ndarray) -> tuple[dict, dict]:
    settings, identity = protocol["settings"], protocol["reference"]
    environment = {
        k: v
        for k, v in os.environ.items()
        if not k.startswith(("RELXILL", "RELLINE", "DEBUG_RELXILL"))
    }
    environment.update(RELXILL_TABLE_PATH=identity["table_directory"], RELLINE_PHYSICAL_NORM="0")
    directory = destination / "reference"
    directory.mkdir()
    products, checks, commands = {}, {}, []
    for spin in settings["spins"]:
        for inclination in settings["inclinations"]:
            name = case_name(spin, inclination)
            versions = []
            for factor in settings["reference_bin_factors"]:
                output = directory / f"{name}_bins{factor}.csv"
                command = [
                    identity["binary_path"],
                    str(output),
                    *map(
                        str,
                        [
                            spin,
                            inclination,
                            -1,
                            settings["r_out"],
                            settings["emissivity_index"],
                            settings["rest_energy_keV"],
                            settings["energy_min_keV"],
                            settings["energy_max_keV"],
                            settings["energy_bins"] * factor,
                        ],
                    ),
                ]
                with (directory / f"{name}_bins{factor}.log").open("x") as log:
                    subprocess.run(
                        command, env=environment, stdout=log, stderr=log, check=True, timeout=60
                    )
                data = np.loadtxt(output, delimiter=",", skiprows=1)
                expected = np.linspace(edges[0], edges[-1], settings["energy_bins"] * factor + 1)
                require(data.shape == (len(expected) - 1, 3), "reference shape mismatch")
                require(
                    np.allclose(
                        data[:, :2],
                        np.column_stack((expected[:-1], expected[1:])),
                        atol=1e-13,
                        rtol=0,
                    ),
                    "reference grid mismatch",
                )
                require(
                    np.isfinite(data).all() and np.all(data[:, 2] >= 0) and data[:, 2].sum() > 0,
                    "invalid reference",
                )
                versions.append(data[:, 2].reshape(-1, factor).sum(axis=1))
                commands.append(dict(command=command, sha256=sha256(output)))
                write_json(directory / "commands.json", commands)
            checks[name] = [
                compare_profiles(a, b, edges, settings["reference_binning"])
                for a, b in zip(versions[:-1], versions[1:], strict=True)
            ]
            products[name] = versions[-1]
    return products, checks


def run_exports(
    destination: Path,
    protocol: dict,
    references: dict,
    edges: np.ndarray,
    start: float,
) -> tuple[dict, list, dict, int]:
    settings, identity = protocol["settings"], protocol["renderer"]
    cache = GeometryCache(destination / "geometry", Path(identity["binary_path"]), identity)
    old_cache = GeometryCache(
        Path(protocol["cached_geometry"]), Path(identity["binary_path"]), identity
    )
    products, records, spectra, new_renders = {}, [], {}, 0
    for row in protocol["renders"]:
        name = row["name"]
        print(f"{name}: {'reuse' if row['reuse'] else 'render'}", flush=True)
        chosen = old_cache if row["reuse"] else cache
        key = geometry_key(row["scene"], identity)
        if row["reuse"]:
            require((chosen.root / key / "cache.json").exists(), "reuse cache disappeared")
        else:
            require(new_renders < settings["new_render_budget"], "render budget exhausted")
            projected = settings["width"] ** 2 * row["scene"]["camera"]["supersample"] ** 2 * 103
            used = sum(p.stat().st_size for p in destination.rglob("*") if p.is_file())
            require(
                used + projected + 2_000_000 < settings["storage_budget_bytes"], "storage guard"
            )
            new_renders += 1
        remaining = settings["max_seconds"] - (time.perf_counter() - start)
        transfer = chosen.get(row["scene"], timeout=min(settings["render_timeout"], remaining))
        spectrum = line_spectrum(
            transfer, edges, settings["rest_energy_keV"], settings["emissivity_index"]
        )
        require(spectrum.outside_fraction <= settings["outside_fraction_max"], "line outside band")
        products[name], spectra[name] = spectrum.probability, spectrum
        record = json.loads((chosen.root / key / "cache.json").read_text())
        records.append(
            dict(
                name=name,
                reused=row["reuse"],
                seconds=record["seconds"],
                command=record["command"],
                key=key,
                total_photon_flux=spectrum.total_flux,
                outside_fraction=spectrum.outside_fraction,
                mean_energy_keV=spectrum.mean_energy_keV,
                energy_std_keV=spectrum.energy_std_keV,
                diagnostics=transfer.diagnostics(),
            )
        )
        np.savez_compressed(
            destination / f"{name}.npz",
            edges_keV=edges,
            photon_probability=spectrum.probability,
            photon_flux=spectrum.bin_flux,
            reference_probability=references[row["case"]],
        )
        write_json(destination / "renders.json", records)
        print(f"{name}: {record['seconds']:.1f}s; clean export", flush=True)
    return products, records, spectra, new_renders


def execute(destination: Path) -> None:
    require(not (destination / "execution.json").exists(), "run already attempted")
    protocol = load_verified_protocol(destination)
    verify_files(protocol["input_hashes"])
    verify_files(protocol["reference"]["files"])
    settings = protocol["settings"]
    start = time.perf_counter()
    write_json(destination / "execution.json", dict(started_utc=utc_now()))
    try:
        with wall_deadline(settings["max_seconds"], "frozen study time budget exhausted"):
            edges = np.linspace(
                settings["energy_min_keV"], settings["energy_max_keV"], settings["energy_bins"] + 1
            )
            references, reference_checks = reference_profiles(destination, protocol, edges)
            write_json(destination / "reference_checks.json", reference_checks)
            products, records, spectra, new_renders = run_exports(
                destination, protocol, references, edges, start
            )
            selected = case_name(settings["selected_spin"], settings["selected_inclination"])
            n1, n2 = settings["sampling"][1:]
            finest = selected + f"_n{n2}"
            pairs = [
                (selected + "_base", selected + f"_n{n1}"),
                (selected + f"_n{n1}", finest),
                (finest, selected + "_jitter"),
            ]
            sampling = {}
            for a, b in pairs:
                metrics = compare_profiles(
                    products[a], products[b], edges, settings["sampling_check"]
                )
                flux_change = abs(spectra[a].total_flux / spectra[b].total_flux - 1)
                metrics.update(
                    relative_flux_change=flux_change,
                    passed=metrics["passed"]
                    and flux_change <= settings["sampling_relative_flux_max"],
                )
                sampling[f"{a}_to_{b}"] = metrics
            tolerance = compare_profiles(
                products[finest], products[selected + "_tight"], edges, settings["tolerance_check"]
            )
            distance_names = [
                selected + f"_R{settings['distance_checks'][0]:g}",
                finest,
                selected + f"_R{settings['distance_checks'][1]:g}",
            ]
            distances = [
                compare_profiles(products[a], products[b], edges, settings["distance_check"])
                for a, b in zip(distance_names[:-1], distance_names[1:], strict=True)
            ]
            comparisons = {
                name: dict(
                    source=finest if name == selected else name + "_base",
                    **compare_profiles(
                        products[finest if name == selected else name + "_base"],
                        reference,
                        edges,
                        settings["comparison"],
                    ),
                )
                for name, reference in references.items()
            }
            verify_files(protocol["protected"])
            summary = dict(
                reference_binning=reference_checks,
                comparisons=comparisons,
                sampling=sampling,
                tolerance=tolerance,
                finite_distance=distances,
                new_render_count=new_renders,
                new_render_seconds=sum(r["seconds"] for r in records if not r["reused"]),
                driver_seconds=time.perf_counter() - start,
                historical_artifacts_unchanged=True,
                image_order_matched=False,
                all_six_sampling_checked=False,
                benchmark_validated=False,
                status="comparison pilot only; image-order matching and five-case refinement open",
            )
            write_json(destination / "summary.json", summary)
            print(json.dumps(summary, indent=2), flush=True)
    except Exception as error:
        write_json(
            destination / "failure.json", dict(type=type(error).__name__, message=str(error))
        )
        raise


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Freeze or execute a bounded Kerr line-profile comparison pilot."
    )
    parser.add_argument("--run", required=True)
    parser.add_argument("--freeze", action="store_true")
    parser.add_argument("--settings", type=Path, default=ROOT / "configs/line_benchmark.toml")
    parser.add_argument("--renderer-identity", type=Path)
    parser.add_argument("--reference-identity", type=Path)
    parser.add_argument("--timing-run", type=Path)
    args = parser.parse_args()
    destination = ROOT / "runs" / validate_run_name(args.run)
    if args.freeze:
        require(
            all((args.renderer_identity, args.reference_identity, args.timing_run)),
            "freeze requires renderer/reference identities and timing run",
        )
        freeze(args, destination)
    else:
        execute(destination)


if __name__ == "__main__":
    main()
