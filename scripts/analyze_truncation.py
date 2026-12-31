import argparse
import csv
import io
import json
import time
from itertools import product
from pathlib import Path

import numpy as np

from kerr_sbi.config import load_config
from kerr_sbi.edge_study import LikelihoodGrid, apertures, diagnose
from kerr_sbi.persistence import atomic_text, exclusive_lock, file_sha256, write_json
from kerr_sbi.radius import RadiusMesh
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
from kerr_sbi.truncation import (
    extend_mesh,
    isco_mesh,
    pair_power,
    posterior_point,
    radius_posteriors,
    screen_change,
)


def build_grids(parent: dict, run: Path, sigma: float) -> tuple:
    o = parent["options"]
    prior = parent["source"]["options"]
    root = PROJECT_ROOT
    path = root / "runs" / prior["reference"]
    with np.load(path / "mesh_1.npz") as f:
        first = RadiusMesh(**dict(f))
    with np.load(path / "mesh_2.npz") as f:
        original = RadiusMesh(**dict(f))
    old = json.loads((root / "runs" / o["source"] / "complete.json").read_text())["pairs"]
    mesh = extend_mesh(original, root / "data/reference" / o["source"], old)
    new = run / "augmented.npz"
    if not new.exists():
        np.savez(
            new,
            points=mesh.points,
            images=mesh.images.reshape(-1, *mesh.image_shape),
            bounds=mesh.bounds,
        )
        write_json(
            run / "freeze.json",
            dict(nodes=len(mesh.points), sha256=file_sha256(new), utc=utc_now()),
        )
    else:
        verify_files({str(new): json.loads((run / "freeze.json").read_text())["sha256"]})
        with np.load(new) as saved:
            np.testing.assert_array_equal(mesh.points, saved["points"])
            np.testing.assert_array_equal(mesh.images, saved["images"].reshape(mesh.images.shape))
    masks = apertures(mesh.image_shape, prior["screen"]["aperture_pixels"])
    small, base, large = o["sizes"]
    grids = {}
    for label, current, sizes in [
        ("first", first, [base]),
        ("original", original, [small, base]),
        ("aug", mesh, [small, base, large]),
    ]:
        face = isco_mesh(current)
        for size in sizes:
            grids[label, size] = (
                LikelihoodGrid(face, size, sigma, masks),
                LikelihoodGrid(current, size, sigma),
            )
    return original, mesh, grids


def fit(
    images: np.ndarray,
    points: np.ndarray,
    controls: np.ndarray,
    spins: np.ndarray,
    index: int,
    original: RadiusMesh,
    mesh: RadiusMesh,
    grids: dict,
    parent: dict,
    sigma: float,
) -> tuple[dict, np.ndarray, dict]:
    o = parent["options"]
    screen = parent["source"]["options"]["screen"]
    small, base, large = o["sizes"]
    draws = o["draws"]
    noise = np.random.default_rng([o["seed"], index]).normal(0, sigma, (draws, *mesh.image_shape))
    y = (images[:, None] + noise).reshape(-1, *mesh.image_shape)
    truth = np.repeat(points[:, 0], draws)
    bounds = mesh.bounds[:, 0]

    def truth_delta(a: np.ndarray, b: np.ndarray) -> np.ndarray:
        return np.linalg.norm((a - b).reshape(len(points), -1), axis=1) / sigma

    old_error = truth_delta(original.interpolate(points), images)
    new_error = truth_delta(mesh.interpolate(points), images)
    control_error = truth_delta(
        isco_mesh(mesh).interpolate(np.column_stack([spins, points[:, 1]])), controls
    )
    distance = truth_delta(controls, images)
    measures = dict(
        distance=distance,
        power=pair_power(distance, o["false_alarm"]),
        original_error=old_error,
        augmented_error=new_error,
        control_error=control_error,
    )
    values = {k: np.repeat(v, draws) for k, v in measures.items()}
    post = {}
    priors = {}
    alternatives = {}
    for key, (fixed, free) in grids.items():
        isco = fixed.evaluate(y)
        if key in [("aug", large), ("aug", base)]:
            radii = radius_posteriors(free, y, o["radius_max"])
            priors[key[1]] = radii
            marginalized = radii["uniform"]
        else:
            marginalized = free.evaluate(y)
        post[key] = (isco, marginalized)
    for name, k1, k2 in [
        ("old_quadrature", ("original", small), ("original", base)),
        ("old_refinement", ("first", base), ("original", base)),
        ("new_refinement", ("original", base), ("aug", base)),
        ("new_quadrature", ("aug", small), ("aug", base)),
        ("fine_quadrature", ("aug", base), ("aug", large)),
    ]:
        values[name] = screen_change(post[k1], post[k2], screen)
    values["stable"] = (values["original_error"] <= screen["image"]) & (
        values["augmented_error"] <= screen["image"]
    )
    for key in [
        "old_quadrature",
        "old_refinement",
        "new_refinement",
        "new_quadrature",
        "fine_quadrature",
    ]:
        values["stable"] &= values[key]
    for name, (isco, free) in [
        ("old", post["original", base]),
        ("mid", post["aug", base]),
        ("final", post["aug", large]),
    ]:
        d = diagnose(isco, free, truth, bounds, mesh.images.shape[1], screen)
        if name == "final":
            values.update(d)
        else:
            for flag in ["alarm", "silent_miss", "narrow_miss", "isco_covered", "free_covered"]:
                values[f"{name}_{flag}"] = d[flag]
    for name in ["beta", "log"]:
        for n in (base, large):
            d = diagnose(
                post["aug", n][0], priors[n][name], truth, bounds, mesh.images.shape[1], screen
            )
            if n == base:
                values[f"mid_{name}_silent_miss"] = d["silent_miss"]
            else:
                for k in ("free_covered", "log_bf", "alarm", "silent_miss"):
                    values[f"{name}_{k}"] = d[k]
        alternatives[name] = priors[large][name].mass
    for cutoff in (3, 30):
        values[f"silent_bf{cutoff}"] = values["narrow_miss"] & ~(
            values["residual_alarm"] | values["spatial_alarm"] | (values["log_bf"] > np.log(cutoff))
        )
    rng = np.random.default_rng([o["validation_seed"], index])
    obs = y[o["fractions"].index(o["validation_fraction"]) * draws]
    selected = [
        posterior_point(grid, obs, mesh.bounds[:, :dim], rng)
        for grid, dim in zip(grids["aug", base], (2, 3), strict=True)
    ]
    selected = np.stack([np.r_[selected[0], 0.0], selected[1]])
    require(all(np.isfinite(v).all() for v in values.values()), "nonfinite values")
    return (
        values,
        selected,
        dict(
            isco=post["aug", large][0].mass,
            free=post["aug", large][1].mass,
            noise=noise,
            **alternatives,
        ),
    )


def run(source: Path, run: Path, follow: bool, resume: bool) -> None:
    root = PROJECT_ROOT
    parent = load_verified_protocol(source)
    for spec in [parent, parent["source"]]:
        verify_files(spec["inputs"], root)
    verify_files(parent["source"]["meshes"], root)
    o = parent["options"]
    cfg = load_config()
    sigma = cfg["observation"]["sigma_n"]
    if resume:
        frozen = load_verified_protocol(run)
        require(
            frozen["source"] == source.name and not (run / "complete.json").exists(),
            "invalid resume",
        )
        verify_files(frozen["inputs"], root)
    else:
        require(not any(p.name != ".lock" for p in run.iterdir()), "use fresh run name")
        files = [
            Path(__file__).resolve(),
            source / "protocol.json",
            root / "tests/test_truncation.py",
            *[
                root / "src/kerr_sbi" / f"{name}.py"
                for name in ("edge_study", "reference_mesh", "truncation")
            ],
        ]
        write_protocol(
            run,
            dict(
                created=utc_now(),
                head=git_head(),
                status=git_status(),
                source=source.name,
                options=o,
                inputs={str(p.relative_to(root)): file_sha256(p) for p in files},
            ),
        )
        snapshot_files(files, run / "snapshot", indexed=True)
    original, mesh, grids = build_grids(parent, run, sigma)
    data = root / "data/reference" / source.name
    progress = run / "progress.json"
    completed = json.loads(progress.read_text()) if progress.exists() else []
    for j, (a, i) in enumerate(product(o["spins"], o["inclinations"])):
        deadline = time.monotonic() + 900
        while True:
            status = source / "progress.json"
            ledger = json.loads(status.read_text()) if status.is_file() else []
            if len(ledger) > j:
                break
            require(
                follow and time.monotonic() < deadline, "waiting for renders, resume with --resume"
            )
            time.sleep(4)
        row = ledger[j]
        require((j, a, i) == (row["pair"], row["spin"], row["inclination"]), "input order changed")
        file = data / f"pair_{j:02d}.npz"
        verify_files({str(file): row["sha256"]})
        if j < len(completed):
            require(completed[j]["input"] == row, "input changed")
            verify_files(completed[j]["outputs"], run)
            continue
        with np.load(file) as f:
            radii, spins, points = f["radii"], f["spins"], f["points"]
            values, selected, arrays = fit(
                f["direct"], points, f["controls"], spins, j, original, mesh, grids, parent, sigma
            )
        stream = io.StringIO()
        writer = None
        for k, t in enumerate(o["fractions"]):
            for d in range(o["draws"]):
                idx = k * o["draws"] + d
                result = dict(
                    pair=j,
                    spin=a,
                    inclination=i,
                    t=t,
                    radius=radii[k],
                    control_spin=spins[k],
                    draw=d,
                    **{key: v[idx] for key, v in values.items()},
                )
                if writer is None:
                    writer = csv.DictWriter(stream, fieldnames=list(result))
                    writer.writeheader()
                writer.writerow(result)
        csv_path = run / f"pair_{j:02d}.csv"
        archive = run / f"pair_{j:02d}.npz"
        atomic_text(csv_path, stream.getvalue())
        np.savez(archive, selected=selected, **arrays)
        completed.append(
            dict(input=row, outputs={p.name: file_sha256(p) for p in [csv_path, archive]})
        )
        write_json(progress, completed)
        print(utc_now(), j, a, i, "stable", values["stable"].sum(), flush=True)
    write_json(run / "complete.json", dict(pairs=completed, finished=utc_now()))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", type=validate_run_name, required=True)
    parser.add_argument("--source", type=validate_run_name, required=True)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--follow", action="store_true")
    args = parser.parse_args()
    dest = PROJECT_ROOT / "runs" / args.run
    with exclusive_lock(dest / ".lock"):
        run(PROJECT_ROOT / "runs" / args.source, dest, args.follow, args.resume)


if __name__ == "__main__":
    main()
