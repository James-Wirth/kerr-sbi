import argparse
import json
import tomllib
from itertools import product
from pathlib import Path

import numpy as np

from kerr_sbi.config import load_config
from kerr_sbi.persistence import exclusive_lock, file_sha256, write_json
from kerr_sbi.radius import RadiusCache, physical_radius
from kerr_sbi.simulator import build_scene
from kerr_sbi.study import (
    PROJECT_ROOT,
    git_head,
    git_status,
    load_verified_protocol,
    require,
    snapshot_files,
    utc_now,
    validate_run_name,
    verify_binary_identity,
    verify_files,
    write_protocol,
)
from kerr_sbi.transfer import GeometryCache, geometry_key


def collect(run: Path, data: Path, settings: Path, resume: bool) -> None:
    root = PROJECT_ROOT
    options = tomllib.loads(settings.read_text())
    cfg = load_config()
    pairs = list(product(options["spins"], options["inclinations"]))
    fractions = options["fractions"]
    require(fractions[0] == 0 and fractions[-1] == 1, "missing endpoints")
    budget = len(pairs) * (len(fractions) + 1)
    require(budget <= options["render_budget"], "render budget exceeded")
    prior_identity = root / "data/reference/radius_20260926/renders/identity.json"
    transfer_identity = root / options["identity"]
    binary = verify_binary_identity(transfer_identity, check_archive=True)
    sources = [
        Path(__file__).resolve(),
        settings,
        root / "uv.lock",
        root / "configs/default.toml",
        root / "configs/scene_template.toml",
        root / "docs/RESEARCH_PLAN.md",
        prior_identity,
        transfer_identity,
    ]
    sources.extend(
        root / "src/kerr_sbi" / f"{name}.py"
        for name in (
            "radius",
            "reference",
            "config",
            "transfer",
            "study",
            "simulator",
            "provenance",
            "obs_model",
            "pfm",
            "persistence",
            "visibility",
        )
    )
    meshes = {}
    for stage in [1, 2]:
        ref = root / "runs" / validate_run_name(options["reference"])
        mesh = ref / f"mesh_{stage}.npz"
        meshes[str(mesh.relative_to(root))] = json.loads(
            (ref / f"mesh_{stage}_identity.json").read_text()
        )["sha256"]
    verify_files(meshes, root)
    if resume:
        protocol = load_verified_protocol(run)
        require(not (run / "complete.json").exists(), "already complete")
        verify_files(protocol["inputs"], root)
        require(protocol["options"] == options and protocol["meshes"] == meshes, "design changed")
    else:
        require(
            not data.exists() and not any(p.name != ".lock" for p in run.iterdir()),
            "use a fresh run name or --resume",
        )
        write_protocol(
            run,
            dict(
                created=utc_now(),
                head=git_head(),
                status=git_status(),
                options=options,
                expected_renders=budget,
                training=0,
                meshes=meshes,
                inputs={str(p.relative_to(root)): file_sha256(p) for p in sources},
            ),
        )
        snapshot_files(sources, run / "snapshot", indexed=True)
    cache = RadiusCache(data / "sharp", cfg)
    require(cache.identity == json.loads(prior_identity.read_text()), "PFM identity changed")
    transfer = GeometryCache(data / "geometry", Path(binary["binary_path"]), binary)
    records = []
    for j, (a, i) in enumerate(pairs):
        points = np.array([[a, np.cos(np.deg2rad(i)), t] for t in fractions])
        radii = physical_radius(points, options["radius_max"])
        images = np.stack([cache.image(a, i, float(r)) for r in radii])
        scene = tomllib.loads(build_scene(a, i, data / "unused.pfm", cfg))
        geometry = transfer.get(scene)
        diag = geometry.diagnostics()
        require(
            not any(
                diag[k]
                for k in (
                    "unfinished",
                    "invalid_radius",
                    "invalid_g",
                    "missing_g_at_hit",
                    "invalid_radiance",
                )
            ),
            f"invalid transfer rays: {diag}",
        )
        key = geometry_key(scene, binary)
        manifest = data / "geometry" / key / "cache.json"
        target = data / f"pair_{j:02d}.npz"
        if target.exists():
            with np.load(target) as saved:
                for field, values in (("images", images), ("points", points), ("radii", radii)):
                    np.testing.assert_array_equal(saved[field], values)
        else:
            np.savez(target, images=images, points=points, radii=radii)
        records.append(
            dict(
                pair=j,
                spin=a,
                inclination=i,
                geometry=key,
                cache_sha256=file_sha256(manifest),
                pair_sha256=file_sha256(target),
            )
        )
        write_json(run / "progress.json", records)
        print(utc_now(), j + 1, len(pairs), a, i, flush=True)
    require(
        len(list((data / "sharp").glob("*.pfm"))) == len(pairs) * len(fractions),
        "unexpected sharp count",
    )
    write_json(run / "complete.json", dict(finished=utc_now(), pairs=records, renders=budget))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", required=True, type=validate_run_name)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    name = args.run
    run = PROJECT_ROOT / "runs" / name
    data = PROJECT_ROOT / "data/reference" / name
    with exclusive_lock(run / ".lock"):
        collect(run, data, PROJECT_ROOT / "configs/edge_study.toml", args.resume)


if __name__ == "__main__":
    main()
