import argparse
import json
from pathlib import Path

import numpy as np

from kerr_sbi.config import load_config
from kerr_sbi.persistence import exclusive_lock, file_sha256, write_json
from kerr_sbi.radius import RadiusCache, RadiusMesh, physical_radius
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
from kerr_sbi.truncation import isco_mesh


def validate(source: Path, run: Path, resume: bool) -> None:
    root = PROJECT_ROOT
    fit = load_verified_protocol(source)
    o = fit["options"]
    upstream = root / "runs" / fit["source"]
    protocol = load_verified_protocol(upstream)
    for spec in [fit, protocol, protocol["source"]]:
        verify_files(spec["inputs"], root)
    ledger = json.loads((upstream / "complete.json").read_text())
    pairs = json.loads((source / "complete.json").read_text())["pairs"]
    require(ledger["pairs"] == [item["input"] for item in pairs], "inconsistent pair ledger")
    require(ledger["renders"] + 2 * len(pairs) <= o["max_renders"], "render budget exceeded")
    freeze = source / "freeze.json"
    verify_files({"augmented.npz": json.loads(freeze.read_text())["sha256"]}, source)
    with np.load(source / "augmented.npz") as f:
        mesh = RadiusMesh(**dict(f))
    edge = isco_mesh(mesh)
    data = root / "data/reference" / run.name
    if resume:
        frozen = load_verified_protocol(run)
        require(
            frozen["source"] == source.name and not (run / "summary.json").exists(),
            "invalid resume",
        )
        verify_files(frozen["inputs"], root)
    else:
        require(
            not data.exists() and not any(p.name != ".lock" for p in run.iterdir()), "used name"
        )
        files = [
            Path(__file__).resolve(),
            source / "protocol.json",
            source / "complete.json",
            freeze,
            upstream / "complete.json",
        ]
        write_protocol(
            run,
            dict(
                source=source.name,
                head=git_head(),
                created=utc_now(),
                inputs={str(p.relative_to(root)): file_sha256(p) for p in files},
            ),
        )
        snapshot_files(files, run / "snapshot", indexed=True)
    cfg = load_config()
    cache = RadiusCache(data / "renders", cfg)
    identity = root / "data/reference" / upstream.name / "renders/identity.json"
    require(cache.identity == json.loads(identity.read_text()), "validation provenance changed")
    threshold = protocol["source"]["options"]["screen"]["image"]
    checks = []
    for j, item in enumerate(pairs):
        verify_files(item["outputs"], source)
        with np.load(source / f"pair_{j:02d}.npz") as f:
            points = f["selected"]
        expected = [edge.interpolate(points[:1, :2])[0], mesh.interpolate(points[1:])[0]]
        radii = physical_radius(points, o["radius_max"])
        for name, p, radius, model in zip(["isco", "free"], points, radii, expected, strict=True):
            inc = float(np.degrees(np.arccos(p[1])))
            image = cache.image(float(p[0]), inc, float(radius))
            discrepancy = float(np.linalg.norm(image - model) / cfg["observation"]["sigma_n"])
            checks.append(
                dict(
                    pair=j,
                    fit=name,
                    point=p.tolist(),
                    error=discrepancy,
                    passed=discrepancy <= threshold,
                )
            )
            write_json(run / "progress.json", checks)
            print(j, name, round(discrepancy, 4), flush=True)
    write_json(
        run / "summary.json",
        dict(
            checks=checks,
            passed=sum(r["passed"] for r in checks),
            renders=len(list(cache.directory.glob("*.pfm"))),
            finished=utc_now(),
        ),
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", required=True, type=validate_run_name)
    parser.add_argument("--run", required=True, type=validate_run_name)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    run = PROJECT_ROOT / "runs" / args.run
    with exclusive_lock(run / ".lock"):
        validate(PROJECT_ROOT / "runs" / args.source, run, args.resume)


if __name__ == "__main__":
    main()
