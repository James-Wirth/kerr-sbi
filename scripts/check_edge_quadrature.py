import argparse
import json
import time
from pathlib import Path

import numpy as np

from kerr_sbi.config import load_config
from kerr_sbi.edge_study import LikelihoodGrid, apertures, diagnose
from kerr_sbi.persistence import file_sha256, write_json
from kerr_sbi.radius import RadiusMesh
from kerr_sbi.reference_mesh import ImageMesh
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


def refine(source: Path, run: Path, follow: bool) -> None:
    root = PROJECT_ROOT
    protocol = load_verified_protocol(source)
    verify_files(protocol["inputs"], root)
    upstream = load_verified_protocol(root / "runs" / protocol["source"])
    verify_files(upstream["inputs"], root)
    verify_files(upstream["meshes"], root)
    options = protocol["options"]
    n = 2 * options["screen"]["sizes"][-1]
    count = len(options["spins"]) * len(options["inclinations"])
    if not follow:
        require((source / "complete.json").is_file(), "incomplete analysis")
    files = [Path(__file__).resolve(), source / "protocol.json"]
    run.mkdir()
    write_protocol(
        run,
        dict(
            source=source.name,
            head=git_head(),
            created=utc_now(),
            size=n,
            inputs={str(f.relative_to(root)): file_sha256(f) for f in files},
            scope="Post hoc quadrature sensitivity for every sharp injection."
            " No additional renders. Original screen remains unchanged.",
        ),
    )
    snapshot_files(files, run / "snapshot", indexed=True)
    with np.load(root / "runs" / options["reference"] / "mesh_2.npz") as f:
        mesh = RadiusMesh(**dict(f))
    edge = mesh.points[:, 2] == 0
    fixed = ImageMesh(
        mesh.points[edge, :2], mesh.images[edge].reshape(-1, *mesh.image_shape), mesh.bounds[:, :2]
    )
    masks = apertures(mesh.image_shape, options["screen"]["aperture_pixels"])
    sigma = load_config()["observation"]["sigma_n"]
    grids = [LikelihoodGrid(fixed, n, sigma, masks), LikelihoodGrid(mesh, n, sigma)]
    flags = ["isco_covered", "free_covered", "alarm", "narrow_miss", "silent_miss"]
    results = []
    for j in range(count):
        deadline = time.monotonic() + 900
        while True:
            pairs = json.loads((source / "progress.json").read_text())
            if len(pairs) > j:
                break
            require(follow and time.monotonic() < deadline, "analysis timed out")
            time.sleep(5)
        verify_files(pairs[j]["outputs"], source)
        table = np.genfromtxt(
            source / f"pair_{j:02d}.csv", delimiter=",", names=True, dtype=None, encoding="utf8"
        )
        sharp = table[table["family"] == "sharp"]
        require(len(sharp) == len(options["fractions"]) * options["draws"], "missing sharp draws")
        with np.load(source / f"pair_{j:02d}.npz") as f:
            y = f["images"][sharp["source"]] + f["noise"][sharp["draw"]]
        post = [grid.evaluate(y, batch_size=8) for grid in grids]
        values = diagnose(
            *post, sharp["spin"], mesh.bounds[:, 0], mesh.images.shape[1], options["screen"]
        )
        details = {}
        for t in options["fractions"]:
            group = (sharp["fraction"] == t) & sharp["interior"]
            details[str(t)] = {key: int(values[key][group].sum()) for key in flags}
        results.append(
            dict(
                pair=j,
                source_hashes=pairs[j]["outputs"],
                counts=details,
                flips={key: int((values[key] != sharp[key]).sum()) for key in flags},
                max_log_bf_change=float(np.abs(values["log_bf"] - sharp["log_bf"]).max()),
            )
        )
        write_json(run / "progress.json", results)
        print(utc_now(), j, results[-1]["flips"], flush=True)
    counts = {
        str(t): {k: sum(row["counts"][str(t)][k] for row in results) for k in flags}
        for t in options["fractions"]
    }
    flips = {k: sum(row["flips"][k] for row in results) for k in flags}
    write_json(run / "summary.json", dict(size=n, counts=counts, flips=flips, finished=utc_now()))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", required=True, type=validate_run_name)
    parser.add_argument("--run", required=True, type=validate_run_name)
    parser.add_argument("--follow", action="store_true")
    args = parser.parse_args()
    refine(PROJECT_ROOT / "runs" / args.source, PROJECT_ROOT / "runs" / args.run, args.follow)


if __name__ == "__main__":
    main()
