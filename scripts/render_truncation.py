import argparse
import json
import tomllib
from itertools import product
from pathlib import Path

import numpy as np
from scipy.optimize import brentq

from kerr_sbi.config import load_config
from kerr_sbi.persistence import exclusive_lock, file_sha256, write_json
from kerr_sbi.radius import RadiusCache, isco_radius, physical_radius
from kerr_sbi.study import (
    PROJECT_ROOT,
    git_head,
    git_status,
    load_verified_protocol,
    require,
    snapshot_files,
    utc_now,
    validate_run_name,
    verify_files,
    write_protocol,
)


def matching_spin(radius: float, maximum: float) -> float:
    if radius >= isco_radius(0.0):
        return 0.0
    return brentq(lambda a: float(isco_radius(a)) - radius, 0.0, maximum)


def prepare(run: Path, data: Path, resume: bool) -> tuple[dict, RadiusCache]:
    root = PROJECT_ROOT
    settings = root / "configs/truncation.toml"
    options = tomllib.loads(settings.read_text())
    source = root / "runs" / validate_run_name(options["source"])
    parent = load_verified_protocol(source)
    verify_files(parent["inputs"], root)
    verify_files(parent["meshes"], root)
    inputs = [
        Path(__file__).resolve(),
        settings,
        root / "docs/MODERATE_TRUNCATION.md",
        source / "protocol.json",
        source / "complete.json",
    ]
    require(options["radius_max"] == parent["options"]["radius_max"], "radius limit mismatch")
    require(
        len(options["spins"]) * len(options["inclinations"]) * (2 * len(options["fractions"]))
        <= options["max_renders"],
        "design exceeds render budget",
    )
    if resume:
        protocol = load_verified_protocol(run)
        verify_files(protocol["inputs"], root)
        require(not (run / "complete.json").exists(), "completed render run")
    else:
        require(
            not data.exists() and not any(p.name != ".lock" for p in run.iterdir()),
            "use a fresh name",
        )
        write_protocol(
            run,
            dict(
                created=utc_now(),
                head=git_head(),
                status=git_status(),
                options=options,
                source=parent,
                training=0,
                inputs={str(p.relative_to(root)): file_sha256(p) for p in inputs},
            ),
        )
        snapshot_files(inputs, run / "snapshot", indexed=True)
    cache = RadiusCache(data / "renders", load_config())
    identity = root / "data/reference" / options["source"] / "sharp/identity.json"
    require(cache.identity == json.loads(identity.read_text()), "render identities differ")
    return options, cache


def collect(run: Path, data: Path, resume: bool) -> None:
    o, cache = prepare(run, data, resume)
    ledger = []
    for j, (a, i) in enumerate(product(o["spins"], o["inclinations"])):
        points = np.array([[a, np.cos(np.deg2rad(i)), t] for t in o["fractions"]])
        radii = physical_radius(points, o["radius_max"])
        spins = [
            a if t == 0 else matching_spin(r, a) for r, t in zip(radii, points[:, 2], strict=True)
        ]
        direct = np.stack([cache.image(a, i, float(r)) for r in radii])
        controls = np.stack([cache.image(b, i, float(isco_radius(b))) for b in spins])
        np.testing.assert_array_equal(direct[0], controls[0])
        out = data / f"pair_{j:02d}.npz"
        values = dict(points=points, radii=radii, spins=spins, direct=direct, controls=controls)
        if out.exists():
            with np.load(out) as saved:
                for key, v in values.items():
                    np.testing.assert_array_equal(saved[key], v)
        else:
            np.savez(out, **values)
        ledger.append(dict(pair=j, spin=a, inclination=i, sha256=file_sha256(out)))
        write_json(run / "progress.json", ledger)
        print(utc_now(), j, a, i, flush=True)
    count = len(list(cache.directory.glob("*.pfm")))
    require(count + 2 * len(ledger) <= o["max_renders"], "render budget exceeded")
    write_json(run / "complete.json", dict(pairs=ledger, renders=count, finished=utc_now()))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", type=validate_run_name, required=True)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    run = PROJECT_ROOT / "runs" / args.run
    with exclusive_lock(run / ".lock"):
        collect(run, PROJECT_ROOT / "data/reference" / args.run, args.resume)


if __name__ == "__main__":
    main()
