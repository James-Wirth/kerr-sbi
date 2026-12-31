import argparse
import csv
import io
import json
import time
from itertools import product
from pathlib import Path

import numpy as np

from kerr_sbi.config import load_config
from kerr_sbi.edge_study import LikelihoodGrid, apertures, compare, diagnose, injections
from kerr_sbi.persistence import atomic_text, exclusive_lock, file_sha256, write_json
from kerr_sbi.radius import RadiusMesh
from kerr_sbi.reference_mesh import ImageMesh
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
from kerr_sbi.transfer import Transfer


def grids(options: dict, sigma: float) -> tuple[dict, RadiusMesh]:
    screen = options["screen"]
    coarse, fine = screen["sizes"]
    collection = {}
    for stage in (1, 2):
        path = PROJECT_ROOT / "runs" / options["reference"] / f"mesh_{stage}.npz"
        with np.load(path) as f:
            mesh = RadiusMesh(**dict(f))
        edge = mesh.points[:, 2] == 0
        fixed = ImageMesh(
            mesh.points[edge, :2],
            mesh.images[edge].reshape(-1, *mesh.image_shape),
            mesh.bounds[:, :2],
        )
        for name, n in (
            [("previous", fine)] if stage == 1 else [("coarse", coarse), ("final", fine)]
        ):
            masks = (
                apertures(mesh.image_shape, screen["aperture_pixels"]) if name == "final" else None
            )
            collection[name] = (
                LikelihoodGrid(fixed, n, sigma, masks),
                LikelihoodGrid(mesh, n, sigma),
            )
    return collection, mesh


def analyze_pair(
    record: dict,
    data: Path,
    destination: Path,
    cfg: dict,
    options: dict,
    collection: dict,
    mesh: RadiusMesh,
) -> None:
    index = record["pair"]
    pair = data / f"pair_{index:02d}.npz"
    geometry = data / "geometry" / record["geometry"]
    verify_files(
        {str(pair): record["pair_sha256"], str(geometry / "cache.json"): record["cache_sha256"]}
    )
    cache = json.loads((geometry / "cache.json").read_text())
    verify_files(cache["files"], geometry)
    transfer = Transfer.load(geometry / "transfer")
    with np.load(pair) as f:
        sharp, points = f["images"], f["points"]
    a, i = record["spin"], record["inclination"]
    expected = np.array([[a, np.cos(np.deg2rad(i)), t] for t in options["fractions"]])
    np.testing.assert_allclose(points, expected)
    rows, images, control = injections(transfer, sharp, points, cfg, options)
    sigma = cfg["observation"]["sigma_n"]
    errors = (
        np.linalg.norm((mesh.interpolate(points) - sharp).reshape(len(points), -1), axis=1) / sigma
    )
    errors_by_fraction = dict(zip(points[:, 2], errors, strict=True))
    sharp_by_fraction = dict(zip(points[:, 2], sharp, strict=True))
    draws = options["draws"]
    rng = np.random.default_rng([options["seed"], index])
    noise = rng.normal(0, sigma, size=(draws, *mesh.image_shape))
    y = (images[:, None] + noise).reshape(-1, *mesh.image_shape)
    screen = options["screen"]
    truth = np.full(len(y), a)
    fixed, free = [grid.evaluate(y) for grid in collection["final"]]
    stats = diagnose(fixed, free, truth, mesh.bounds[:, 0], mesh.images.shape[1], screen)
    stable = np.ones(len(y), dtype=bool)
    for step in ("coarse", "previous"):
        for label, grid, target in zip(
            ("isco", "free"), collection[step], (fixed, free), strict=True
        ):
            changes = compare(grid.evaluate(y), target)
            for metric, delta in changes.items():
                stats[f"{step}_{label}_{metric}"] = delta
                stable &= delta <= screen[metric]
    require(all(np.isfinite(v).all() for v in stats.values()), "invalid inference result")
    stream = io.StringIO()
    writer = None
    for source, row in enumerate(rows):
        t = row["fraction"]
        error = control if row["family"] == "taper" else errors_by_fraction[t]
        delta = np.linalg.norm(images[source] - sharp_by_fraction[t]) / sigma
        for draw in range(draws):
            j = source * draws + draw
            values = dict(
                pair=index,
                source=source,
                spin=a,
                inclination=i,
                **row,
                draw=draw,
                image_check=error,
                distance_to_sharp=delta,
                transfer_check=control,
                stable=stable[j] and error <= screen["image"],
                **{key: v[j] for key, v in stats.items()},
            )
            if writer is None:
                writer = csv.DictWriter(stream, fieldnames=list(values))
                writer.writeheader()
            writer.writerow(values)
    np.savez(
        destination / f"pair_{index:02d}.npz",
        images=images,
        noise=noise,
        isco=fixed.mass,
        free=free.mass,
    )
    atomic_text(destination / f"pair_{index:02d}.csv", stream.getvalue())
    print(
        utc_now(),
        index,
        a,
        i,
        "transfer",
        round(control, 5),
        "stable grid",
        int(stable.sum()),
        "of",
        len(y),
        flush=True,
    )


def run_analysis(source: Path, run: Path, follow: bool, resume: bool) -> None:
    root = PROJECT_ROOT
    upstream = load_verified_protocol(source)
    options = upstream["options"]
    verify_files(upstream["inputs"], root)
    verify_files(upstream["meshes"], root)
    cfg = load_config()
    data = root / "data/reference" / source.name
    if resume:
        require(not (run / "complete.json").exists(), "analysis completed")
        frozen = load_verified_protocol(run)
        require(frozen["source"] == source.name, "source mismatch")
        verify_files(frozen["inputs"], root)
    else:
        require(not any(p.name != ".lock" for p in run.iterdir()), "analysis already exists")
        files = [
            Path(__file__).resolve(),
            root / "src/kerr_sbi/edge_study.py",
            root / "src/kerr_sbi/reference_mesh.py",
            source / "protocol.json",
            root / "tests/test_edge_study.py",
        ]
        write_protocol(
            run,
            dict(
                source=source.name,
                created=utc_now(),
                options=options,
                head=git_head(),
                status=git_status(),
                inputs={str(p.relative_to(root)): file_sha256(p) for p in files},
                log_evidence="relative to zero-signal Gaussian; normalized prior",
                noise="NumPy default_rng([seed,pair]) shared across profiles",
                scope="Exploratory screening, synthetic data only. Zero training or renders.",
            ),
        )
        snapshot_files(files, run / "snapshot", indexed=True)
    collection, mesh = grids(options, cfg["observation"]["sigma_n"])
    pairs = list(product(options["spins"], options["inclinations"]))
    results = []
    progress = run / "progress.json"
    previous = json.loads(progress.read_text()) if progress.exists() else []
    for index, (a, i) in enumerate(pairs):
        deadline = time.monotonic() + 900
        while True:
            path = source / "progress.json"
            records = json.loads(path.read_text()) if path.exists() else []
            if len(records) > index:
                break
            if not follow or time.monotonic() > deadline:
                print("Awaiting source pair", index, "resume with --resume")
                return
            time.sleep(5)
        record = records[index]
        require(
            (record["pair"], record["spin"], record["inclination"]) == (index, a, i),
            "unexpected source order",
        )
        if index < len(previous):
            require(previous[index]["input"] == record, "source changed")
            verify_files(previous[index]["outputs"], run)
            results.append(previous[index])
            continue
        analyze_pair(record, data, run, cfg, options, collection, mesh)
        files = [f"pair_{index:02d}.{ext}" for ext in ("csv", "npz")]
        results.append(dict(input=record, outputs={f: file_sha256(run / f) for f in files}))
        write_json(progress, results)
    finished = json.loads((source / "complete.json").read_text())
    require(finished["pairs"] == [item["input"] for item in results], "render ledger changed")
    write_json(run / "complete.json", dict(finished=utc_now(), pairs=results))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", required=True, type=validate_run_name)
    parser.add_argument("--run", required=True, type=validate_run_name)
    parser.add_argument("--follow", action="store_true")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    run = PROJECT_ROOT / "runs" / args.run
    with exclusive_lock(run / ".lock"):
        run_analysis(PROJECT_ROOT / "runs" / args.source, run, args.follow, args.resume)


if __name__ == "__main__":
    main()
