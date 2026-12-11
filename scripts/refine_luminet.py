import argparse
import json
import shutil
import time
import tomllib
from copy import deepcopy
from pathlib import Path

import numpy as np

from kerr_sbi.luminet import (
    compare_rings,
    compare_tolerance_samples,
    evaluate_transfer_rings,
)
from kerr_sbi.persistence import file_sha256, write_json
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
from kerr_sbi.transfer import GeometryCache, geometry_key

ROOT = PROJECT_ROOT
IDENTITY = ROOT / ".tools/nullgeo-transfer-c2a46a6-20261003/identity.json"
compare = compare_rings


def render_plan(parent: dict) -> list[dict]:
    base = next(row["scene"] for row in parent["renders"] if row["name"] == "R4000_n7")
    rows = []
    for name, jitter, tolerance in [
        ("R4000_n9", False, parent["settings"]["tolerance"]),
        ("R4000_jitter9", True, parent["settings"]["tolerance"]),
        ("R4000_tight9", False, parent["settings"]["tight_tolerance"]),
    ]:
        scene = deepcopy(base)
        scene["camera"].update(supersample=9, supersample_max=9, jitter=jitter)
        scene["integrator"]["tol"] = tolerance
        rows.append(dict(name=name, scene=scene))
    return rows


def require_cached(cache: GeometryCache, scene: dict) -> None:
    path = cache.root / geometry_key(scene, cache.identity) / "cache.json"
    if not path.is_file():
        raise FileNotFoundError(f"required cache absent; rerender forbidden: {path}")


def freeze(
    destination: Path,
    identity_path: Path = IDENTITY,
    settings_path: Path = ROOT / "configs/luminet_refinement.toml",
) -> None:
    if (destination / "protocol.json").exists():
        raise FileExistsError("already frozen")
    settings = tomllib.loads(settings_path.read_text())
    if settings["sampling"] != [5, 7, 9] or settings["render_budget"] != 3:
        raise ValueError("not the authorized continuation")
    old = ROOT / "runs" / settings["parent"]
    verify_files(json.loads((old / "artifact_manifest.json").read_text()), root=old)
    parent = json.loads((old / "protocol.json").read_text())
    if file_sha256(Path(parent["binary"]["binary_path"])) != parent["binary"]["binary_sha256"]:
        raise ValueError("binary identity mismatch")
    if json.loads(identity_path.read_text()) != parent["binary"]:
        raise ValueError("adjacent identity mismatch")
    protected = dict(parent["protected"]) | hash_tree([old], root=ROOT)
    verify_files(protected, root=ROOT)
    inputs = [
        Path(__file__),
        settings_path,
        ROOT / "scripts/replicate_luminet.py",
        ROOT / "src/kerr_sbi/luminet.py",
        ROOT / "src/kerr_sbi/transfer.py",
        ROOT / "src/kerr_sbi/study.py",
        ROOT / "tests/test_luminet_refinement.py",
        ROOT / "uv.lock",
        destination / "PROTOCOL.md",
        old / "artifact_manifest.json",
    ]
    snapshots = destination / "inputs"
    snapshot_files(inputs, snapshots)
    shutil.copy2(old / "PROTOCOL.md", snapshots / "original_PROTOCOL.md")
    protocol = dict(
        frozen_utc=utc_now(),
        settings=settings,
        parent=parent,
        parent_path=str(old),
        renders=render_plan(parent),
        source_commit=git_head(ROOT),
        working_tree=git_status(ROOT),
        inputs={str(p.relative_to(ROOT)): file_sha256(p) for p in inputs},
        protected=protected,
        commands=[
            f".venv/bin/python scripts/refine_luminet.py --run {destination.name} --freeze",
            f".venv/bin/python scripts/refine_luminet.py --run {destination.name}",
        ],
    )
    write_protocol(destination, protocol)
    print("Frozen", protocol["frozen_utc"], flush=True)


def execute(destination: Path) -> None:
    if (destination / "execution.json").exists():
        raise FileExistsError("execution already attempted")
    start = time.perf_counter()
    protocol = load_verified_protocol(destination)
    verify_files({**protocol["inputs"], **protocol["protected"]}, root=ROOT)
    cfg, parent = protocol["settings"], protocol["parent"]
    settings, old = parent["settings"], Path(protocol["parent_path"])
    with wall_deadline(
        cfg["max_seconds"] - (time.perf_counter() - start), "continuation deadline reached"
    ):
        write_json(
            destination / "execution.json",
            dict(started_utc=utc_now(), command=protocol["commands"][1]),
        )
        saved = np.load(old / "reference.npz")
        reference = dict(
            b=saved["4000_b"], z=saved["4000_z"], valid=np.ones_like(saved["4000_b"], dtype=bool)
        )
        beta, radii, distance = saved["beta"], saved["radii"], settings["principal_distance"]
        binary = Path(parent["binary"]["binary_path"])
        old_cache = GeometryCache(old / "geometry", binary, parent["binary"])
        cache = GeometryCache(destination / "geometry", binary, parent["binary"])
        reused = [row for row in parent["renders"] if row["name"] in ("R4000_n5", "R4000_n7")]
        products, transfers, metrics, attempts = {}, {}, {}, []
        for row in reused + protocol["renders"]:
            name, scene = row["name"], row["scene"]
            is_reused = name in ("R4000_n5", "R4000_n7")
            if is_reused:
                require_cached(old_cache, scene)
                transfer = old_cache.get(scene)
            else:
                if len(attempts) >= cfg["render_budget"]:
                    raise RuntimeError("render budget exhausted")
                size = sum(p.stat().st_size for p in destination.rglob("*") if p.is_file())
                if size + 50_000_000 > cfg["storage_budget_bytes"]:
                    raise RuntimeError("storage ceiling")
                attempts.append(dict(name=name, state="started"))
                write_json(destination / "renders.json", attempts)
                print("Render", name, "elapsed", time.perf_counter() - start, flush=True)
                transfer = cache.get(
                    scene,
                    timeout=min(
                        cfg["render_timeout"], cfg["max_seconds"] - (time.perf_counter() - start)
                    ),
                )
                record = json.loads(
                    (cache.root / geometry_key(scene, parent["binary"]) / "cache.json").read_text()
                )
                attempts[-1].update(
                    state="completed",
                    seconds=record["seconds"],
                    command=record["command"],
                    key=record["key"],
                )
                write_json(destination / "renders.json", attempts)
            transfers[name] = transfer
            product, metric, extras = evaluate_transfer_rings(
                transfer.samples,
                transfer.diagnostics(),
                distance,
                beta,
                radii,
                reference,
                settings,
            )
            if is_reused:
                original = np.load(old / f"{name}_analysis.npz")
                for key, value in product.items():
                    np.testing.assert_array_equal(value, original[key])
            products[name] = product
            metrics[name] = metric | dict(
                reused=is_reused,
                reused_arrays_exact=True if is_reused else None,
            )
            np.savez_compressed(destination / f"{name}_analysis.npz", **product, **extras)
            write_json(destination / "metrics_partial.json", metrics)
            print(name, metrics[name], flush=True)
        pairs = [
            ("R4000_n5", "R4000_n7"),
            ("R4000_n7", "R4000_n9"),
            ("R4000_n9", "R4000_jitter9"),
            ("R4000_n9", "R4000_tight9"),
        ]
        refinement = {
            f"{a}_to_{b}": compare_rings(products[a], products[b], settings["refinement"])
            for a, b in pairs
        }
        tolerance = compare_tolerance_samples(
            transfers["R4000_n9"].samples,
            transfers["R4000_tight9"].samples,
            settings["tolerance_check"],
            assert_same_nodes=True,
        )
        old_summary = json.loads((old / "summary.json").read_text())
        summary = dict(
            metrics=metrics,
            refinement=refinement,
            tolerance=tolerance,
            finite_distance=old_summary["finite_distance"],
            reference_checks=old_summary["reference_checks"],
            distant_approximation_pass=old_summary["distant_approximation_pass"],
            matched_pass=all(
                metrics[n]["matched"]["passed"] for n in ("R4000_n9", "R4000_jitter9")
            ),
            refinement_pass=all(r["passed"] for r in refinement.values()),
            conditional_pass=all(r["conditional"]["passed"] for r in metrics.values()),
            clean=all(r["clean"] for r in metrics.values()),
            render_count=len(attempts),
            render_seconds=sum(r["seconds"] for r in attempts),
            historical_artifacts_unchanged=all(
                file_sha256(ROOT / name) == digest for name, digest in protocol["protected"].items()
            ),
            driver_seconds=time.perf_counter() - start,
            artifact_bytes=sum(p.stat().st_size for p in destination.rglob("*") if p.is_file()),
        )
        summary["reproduced"] = (
            all(
                summary[k]
                for k in (
                    "matched_pass",
                    "refinement_pass",
                    "conditional_pass",
                    "clean",
                    "historical_artifacts_unchanged",
                )
            )
            and tolerance["passed"]
            and summary["distant_approximation_pass"]
        )
        write_json(destination / "summary.json", summary)
        print(
            "Completed", {k: v for k, v in summary.items() if not isinstance(v, dict)}, flush=True
        )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run the 5->7->9 Luminet (1979) sampling continuation."
    )
    parser.add_argument("--run", required=True)
    parser.add_argument("--freeze", action="store_true")
    parser.add_argument("--identity", type=Path, default=IDENTITY)
    parser.add_argument("--settings", type=Path, default=ROOT / "configs/luminet_refinement.toml")
    args = parser.parse_args()
    destination = ROOT / "runs" / validate_run_name(args.run)
    if args.freeze:
        freeze(destination, args.identity, args.settings)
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
