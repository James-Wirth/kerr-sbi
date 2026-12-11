import argparse
import json
import time
import tomllib
from pathlib import Path

import numpy as np

from kerr_sbi.luminet import (
    compare_rings,
    compare_tolerance_samples,
    evaluate_transfer_rings,
    redshift,
    residual_metrics,
    ring_reference,
)
from kerr_sbi.persistence import file_sha256, write_json
from kerr_sbi.study import (
    PROJECT_ROOT,
    git_head,
    git_status,
    hash_tree,
    kerr_stylized_scene,
    load_verified_protocol,
    renderer_repo_path,
    snapshot_files,
    utc_now,
    validate_run_name,
    verify_binary_identity,
    verify_files,
    wall_deadline,
    write_protocol,
)
from kerr_sbi.transfer import GeometryCache, geometry_key

ROOT = PROJECT_ROOT
IDENTITY = ROOT / ".tools/nullgeo-transfer-c2a46a6-20261003/identity.json"
compare = compare_rings


def scene(settings: dict, distance: float, sampling: int, jitter: bool, tol: float) -> dict:
    return kerr_stylized_scene(
        spin=0.0,
        inclination_deg=settings["inclination"],
        distance=distance,
        width=settings["width"],
        screen_half_width=settings["screen_half_width"],
        supersample=sampling,
        jitter=jitter,
        r_in=0.0,
        r_out=settings["r_out"],
        emissivity_index=2.0,
        g_power=3.0,
        tolerance=tol,
    )


def plan(settings: dict) -> list[dict]:
    distance = settings["principal_distance"]
    normal, tight = settings["tolerance"], settings["tight_tolerance"]
    rows = [(f"R4000_n{n}", distance, n, False, normal) for n in settings["sampling"]]
    rows += [
        ("R4000_jitter7", distance, 7, True, normal),
        ("R4000_tight7", distance, 7, False, tight),
        ("R2000_n7", 2000.0, 7, False, normal),
        ("R1000_n7", 1000.0, 7, False, normal),
    ]
    return [
        dict(name=name, distance=r, scene=scene(settings, r, n, jitter, tol))
        for name, r, n, jitter, tol in rows
    ]


def compute_references(
    settings: dict, destination: Path
) -> tuple[np.ndarray, np.ndarray, dict, dict]:
    radii = np.asarray(settings["radii"])
    beta = np.linspace(0, 2 * np.pi, settings["angle_nodes"], endpoint=False)
    references, checks, archives = {}, {}, dict(beta=beta, radii=radii)
    for distance in [*settings["distances"], np.inf]:
        label = str(int(distance)) if np.isfinite(distance) else "infinity"
        b = ring_reference(
            radii, beta, settings["inclination"], distance, settings["reference_tolerance"]
        )
        tight = ring_reference(
            radii, beta, settings["inclination"], distance, settings["reference_tight_tolerance"]
        )
        z = redshift(radii[:, None], b * np.cos(beta), settings["inclination"])
        tight_z = redshift(radii[:, None], tight * np.cos(beta), settings["inclination"])
        checks[label] = dict(
            b_max=float(np.max(np.abs(b - tight))), z_max=float(np.max(np.abs(z - tight_z)))
        )
        if any(checks[label][k] > v for k, v in settings["reference_check"].items()):
            raise ValueError("independent reference tightening failed")
        references[label] = dict(b=b, z=z, valid=np.ones_like(b, dtype=bool))
        archives.update({label + "_b": b, label + "_z": z, label + "_tight_b": tight})
        print("Reference", label, checks[label], flush=True)
    np.savez_compressed(destination / "reference.npz", **archives)
    write_json(destination / "reference_checks.json", checks)
    return radii, beta, references, checks


def freeze(
    destination: Path,
    identity_path: Path = IDENTITY,
    settings_path: Path = ROOT / "configs/luminet.toml",
    renderer_repo: Path | None = None,
) -> None:
    if (destination / "protocol.json").exists():
        raise FileExistsError("protocol already frozen")
    settings = tomllib.loads(settings_path.read_text())
    identity = verify_binary_identity(identity_path, check_archive=True)
    protected = hash_tree([ROOT / ".tools", ROOT / "runs"], root=ROOT, exclude_dir=destination)
    inputs = [
        ROOT / "src/kerr_sbi/luminet.py",
        ROOT / "src/kerr_sbi/transfer.py",
        ROOT / "src/kerr_sbi/study.py",
        Path(__file__),
        settings_path,
        ROOT / "tests/test_luminet.py",
        ROOT / "uv.lock",
        identity_path,
        destination / "PROTOCOL.md",
        destination / "paper.pdf",
    ]
    snapshot_files(inputs, destination / "inputs")
    protocol = dict(
        frozen_utc=utc_now(),
        source_commit=git_head(ROOT),
        working_tree=git_status(ROOT),
        renderer_working_tree=git_status(renderer_repo_path(renderer_repo)),
        binary=identity,
        settings=settings,
        renders=plan(settings),
        inputs={str(p.relative_to(ROOT)): file_sha256(p) for p in inputs},
        protected=protected,
        paper_url="https://articles.adsabs.harvard.edu/pdf/1979A%26A....75..228L",
        retrieval_url="https://articles.adsabs.harvard.edu/cgi-bin/nph-iarticle_query?"
        "1979A%26A....75..228L&defaultprint=YES&filetype=.pdf",
        commands=[
            f".venv/bin/python scripts/replicate_luminet.py --run {destination.name} --freeze",
            f".venv/bin/python scripts/replicate_luminet.py --run {destination.name}",
        ],
    )
    write_protocol(destination, protocol)
    print("Frozen protocol", protocol["frozen_utc"], flush=True)


def execute(destination: Path) -> None:
    if (destination / "execution.json").exists():
        raise FileExistsError("execution already attempted; historical runs are immutable")
    start = time.perf_counter()
    protocol = load_verified_protocol(destination)
    verify_files(protocol["inputs"], root=ROOT)
    settings = protocol["settings"]
    with wall_deadline(settings["max_seconds"], "study computation ceiling reached"):
        write_json(
            destination / "execution.json",
            dict(started_utc=utc_now(), command=protocol["commands"][1]),
        )
        radii, beta, references, reference_checks = compute_references(settings, destination)
        cache = GeometryCache(
            destination / "geometry", Path(protocol["binary"]["binary_path"]), protocol["binary"]
        )
        products, metrics, renders, transfers = {}, {}, [], {}
        for entry in protocol["renders"]:
            if len(renders) >= settings["render_budget"]:
                raise RuntimeError("render budget exhausted")
            if (
                sum(p.stat().st_size for p in destination.rglob("*") if p.is_file())
                > settings["storage_budget_bytes"] - 100_000_000
            ):
                raise RuntimeError("storage guard")
            name, distance = entry["name"], entry["distance"]
            print("Render", name, "elapsed", time.perf_counter() - start, flush=True)
            transfer = cache.get(
                entry["scene"],
                timeout=min(
                    settings["render_timeout"],
                    settings["max_seconds"] - (time.perf_counter() - start),
                ),
            )
            transfers[name] = transfer
            metadata = json.loads(
                (
                    cache.root / geometry_key(entry["scene"], protocol["binary"]) / "cache.json"
                ).read_text()
            )
            renders.append(
                dict(
                    name=name,
                    seconds=metadata["seconds"],
                    command=metadata["command"],
                    key=metadata["key"],
                )
            )
            write_json(destination / "renders.json", renders)
            reference = references[str(int(distance))]
            product, metric, extras = evaluate_transfer_rings(
                transfer.samples,
                transfer.diagnostics(),
                distance,
                beta,
                radii,
                reference,
                settings,
            )
            np.savez_compressed(destination / f"{name}_analysis.npz", **product, **extras)
            products[name], metrics[name] = product, metric
            write_json(destination / "metrics_partial.json", metrics)
            print(name, metrics[name], flush=True)
        pairs = [
            ("R4000_n3", "R4000_n5"),
            ("R4000_n5", "R4000_n7"),
            ("R4000_n7", "R4000_jitter7"),
            ("R4000_n7", "R4000_tight7"),
        ]
        refinement = {
            f"{a}_to_{b}": compare_rings(products[a], products[b], settings["refinement"])
            for a, b in pairs
        }
        tolerance = compare_tolerance_samples(
            transfers["R4000_n7"].samples,
            transfers["R4000_tight7"].samples,
            settings["tolerance_check"],
        )
        finite = {
            label: [
                {
                    key: residual_metrics(
                        references[label][key][j] - references["infinity"][key][j]
                    )
                    for key in ("b", "z")
                }
                for j in range(len(radii))
            ]
            for label in ("1000", "2000", "4000")
        }
        distant_pass = all(
            finite["4000"][j][key]["max"] <= settings["distant"][key + "_max"]
            and finite["4000"][j][key]["max"]
            < finite["2000"][j][key]["max"]
            < finite["1000"][j][key]["max"]
            for j in range(len(radii))
            for key in ("b", "z")
        )
        protected_ok = all(
            file_sha256(ROOT / name) == digest for name, digest in protocol["protected"].items()
        )
        summary = dict(
            metrics=metrics,
            refinement=refinement,
            tolerance=tolerance,
            reference_checks=reference_checks,
            finite_distance=finite,
            distant_approximation_pass=bool(distant_pass),
            matched_pass=all(
                metrics[n]["matched"]["passed"] for n in ("R4000_n7", "R4000_jitter7")
            ),
            refinement_pass=all(row["passed"] for row in refinement.values()),
            conditional_pass=all(row["conditional"]["passed"] for row in metrics.values()),
            clean=all(row["clean"] for row in metrics.values()),
            historical_artifacts_unchanged=protected_ok,
            render_count=len(renders),
            render_seconds=sum(row["seconds"] for row in renders),
            driver_seconds=time.perf_counter() - start,
            artifact_bytes=sum(p.stat().st_size for p in destination.rglob("*") if p.is_file()),
        )
        summary["reproduced"] = (
            all(
                summary[k] for k in ("matched_pass", "refinement_pass", "conditional_pass", "clean")
            )
            and tolerance["passed"]
        )
        write_json(destination / "summary.json", summary)
        print(
            "Completed", {k: v for k, v in summary.items() if not isinstance(v, dict)}, flush=True
        )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Replicate Luminet (1979) Schwarzschild disk rings and redshifts."
    )
    parser.add_argument("--run", required=True)
    parser.add_argument("--freeze", action="store_true")
    parser.add_argument("--identity", type=Path, default=IDENTITY)
    parser.add_argument("--settings", type=Path, default=ROOT / "configs/luminet.toml")
    parser.add_argument("--renderer-repo", type=Path, default=None)
    args = parser.parse_args()
    destination = ROOT / "runs" / validate_run_name(args.run)
    if args.freeze:
        freeze(destination, args.identity, args.settings, args.renderer_repo)
    else:
        try:
            execute(destination)
        except Exception as exc:
            write_json(
                destination / "failure.json", dict(type=type(exc).__name__, message=str(exc))
            )
            raise


if __name__ == "__main__":
    main()
