import argparse
import csv
import json
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from kerr_sbi.config import load_config
from kerr_sbi.persistence import file_sha256, write_json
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


def write_rows(path: Path, rows: list[dict]) -> None:
    with path.open("x", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def summarize(rows: np.ndarray, prior_std: float) -> dict:
    interior = rows[rows["interior"]]
    result = {"n": len(rows), "interior": len(interior)}
    for name in ["isco", "free"]:
        err = rows[name + "_mean"] - rows["spin"]
        result.update(
            {
                f"{name}_bias": float(err.mean()) if len(rows) else None,
                f"{name}_rmse": float(np.sqrt((err**2).mean())) if len(rows) else None,
                f"{name}_std_ratio": float(np.median(rows[name + "_std"]) / prior_std)
                if len(rows)
                else None,
                f"{name}_kl": float(np.median(rows[name + "_kl"])) if len(rows) else None,
                f"{name}_covered": int(interior[name + "_covered"].sum()),
            }
        )
    for flag in (
        "bf_alarm",
        "residual_alarm",
        "spatial_alarm",
        "alarm",
        "narrow_miss",
        "silent_miss",
    ):
        result[flag] = int(interior[flag].sum())
    return result


def by_cell(rows: np.ndarray, prior_std: float) -> list[dict]:
    fields = [
        "spin",
        "inclination",
        "family",
        "fraction",
        "radius",
        "q",
        "width",
        "distance_to_sharp",
    ]
    records = []
    for j in np.unique(rows["pair"]):
        block = rows[rows["pair"] == j]
        for src in np.unique(block["source"]):
            cell = block[block["source"] == src]
            info = {key: cell[key][0] for key in fields}
            for label, subset in (("all", cell), ("screened", cell[cell["stable"]])):
                records.append(dict(**info, subset=label, **summarize(subset, prior_std)))
    return records


def separation(source: Path, rows: np.ndarray, sigma: float) -> list[dict]:
    first = rows[rows["draw"] == 0]
    low, high = first["spin"].min(), first["spin"].max()
    fields = ["inclination", "fraction", "family", "width", "q"]
    records = []
    for i in np.unique(first["inclination"]):
        block = first[first["inclination"] == i]
        left, right = [block[block["spin"] == a] for a in (low, high)]
        for k in fields:
            np.testing.assert_array_equal(left[k], right[k])
        paths = [source / f"pair_{side['pair'][0]:02d}.npz" for side in (left, right)]
        with np.load(paths[0]) as lo, np.load(paths[1]) as hi:
            diff = lo["images"] - hi["images"]
        distance = np.linalg.norm(diff.reshape(len(diff), -1), axis=1) / sigma
        for item in left:
            records.append({**{k: item[k] for k in fields}, "distance": distance[item["source"]]})
    return records


def paired_coverage(rows: np.ndarray, draws: int, seed: int) -> dict:
    sample = rows[rows["interior"]]
    count = len(sample) // draws
    require(
        len(sample) == count * draws
        and np.array_equal(sample["draw"], np.tile(np.arange(draws), count)),
        "unpaired observations",
    )
    diff = sample["free_covered"].astype(float) - sample["isco_covered"]
    diff = diff.reshape(count, draws)
    indices = np.random.default_rng(seed).integers(draws, size=(2000, count, draws))
    distribution = diff[np.arange(count)[:, None], indices].mean((1, 2))
    return dict(delta=float(diff.mean()), ci95=np.quantile(distribution, [0.025, 0.975]).tolist())


def summarize_study(rows: np.ndarray, options: dict, prior_std: float) -> dict:
    result = {}
    for name, family in (
        ("sharp", rows[rows["family"] == "sharp"]),
        ("taper", rows[rows["family"] == "taper"]),
    ):
        result[name] = {}
        for t in np.unique(family["fraction"]):
            group = family[family["fraction"] == t]
            for width in np.unique(group["width"]):
                for q in np.unique(group["q"]):
                    part = group[(group["width"] == width) & (group["q"] == q)]
                    key = f"t={t:g},w={width:g},q={q:g}"
                    result[name][key] = dict(
                        all=summarize(part, prior_std),
                        screened=summarize(part[part["stable"]], prior_std),
                        coverage_gain=paired_coverage(part, options["draws"], options["seed"]),
                    )
    result["checks"] = dict(
        rows=len(rows),
        stable=int(rows["stable"].sum()),
        sharp_pass=int(rows["stable"][rows["family"] == "sharp"].sum()),
        taper_pass=int(rows["stable"][rows["family"] == "taper"].sum()),
        max_control=float(rows["transfer_check"].max()),
        image_failures=int(
            (
                (rows["image_check"] > options["screen"]["image"])
                & (rows["draw"] == 0)
                & (rows["family"] == "sharp")
            ).sum()
        ),
    )
    return result


def plot_map(path: Path, rows: np.ndarray, options: dict, prior: float) -> None:
    data = rows[rows["family"] == "sharp"]
    spins = options["spins"]
    incl = options["inclinations"]
    fig, axes = plt.subplots(2, 3, figsize=(11, 6.7), sharex=True, sharey=True)
    fig.subplots_adjust(left=0.09, right=0.89, bottom=0.16, top=0.82, wspace=0.08, hspace=0.13)
    fig.text(0.09, 0.935, "Spin uncertainty as the disk recedes", size=18, weight="bold")
    fig.text(
        0.09,
        0.884,
        f"Median posterior SD / prior SD   ·   {options['draws']} noise draws per cell",
        size=11,
    )
    for j, (t, title) in enumerate([(0, "At the ISCO"), (0.5, "Halfway to 8 M"), (1, "At 8 M")]):
        axes[0, j].set_title(title, fontsize=11)
        for k, model in enumerate(["isco", "free"]):
            ax = axes[k, j]
            matrix = np.empty((len(incl), len(spins)))
            for r, i in enumerate(incl):
                for c, a in enumerate(spins):
                    cell = data[
                        (data["spin"] == a) & (data["inclination"] == i) & (data["fraction"] == t)
                    ]
                    matrix[r, c] = np.median(cell[model + "_std"]) / prior
                    if cell["stable"].sum() < len(cell) / 2:
                        ax.scatter(c, r, marker="x", color="#d84f37", linewidths=1.8, s=40)
            im = ax.imshow(
                matrix, cmap="viridis_r", vmin=0, vmax=1.1, origin="lower", aspect="auto"
            )
            ax.set_xticks(range(len(spins)), [f"{a:g}" for a in spins], fontsize=9)
            ax.set_yticks(range(len(incl)), [f"{i}°" for i in incl])
            if j == 0:
                ax.set_ylabel(["ISCO fit", "Free radius"][k], fontsize=11)
            ax.tick_params(length=0, pad=5)
            for spine in ax.spines.values():
                spine.set_visible(False)
    fig.colorbar(im, cax=fig.add_axes([0.912, 0.16, 0.015, 0.66]))
    fig.text(0.49, 0.083, "True spin", ha="center")
    fig.text(
        0.09,
        0.028,
        "All draws shown.  ×  Fewer than half passed the joint numerical screen.",
        size=9,
    )
    fig.savefig(path, dpi=160)
    plt.close(fig)


def plot_profiles(path: Path, distances: list[dict]) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.9), sharey=True)
    fig.subplots_adjust(left=0.09, right=0.98, bottom=0.25, top=0.77, wspace=0.11)
    fig.text(0.09, 0.905, "Spin sensitivity and the emitting edge", fontsize=17, weight="bold")
    fig.text(
        0.09,
        0.84,
        "Noise-scaled image distance between spins 0 and 0.98 at emissivity index 2",
        fontsize=11,
    )
    for ax, t, title in zip(
        axes, [0.5, 1], ["Halfway from the ISCO to 8 M", "At 8 M"], strict=True
    ):
        for family, w, label, color, style in [
            ("sharp", 0, "Truncated disk", "#172944", "-"),
            ("taper", 0, "Opaque step", "#bd6236", "--"),
            ("taper", 0.25, "Taper, w = 0.25 M", "#33816f", "-"),
            ("taper", 1, "Taper, w = 1 M", "#84519a", "-"),
        ]:
            values = [
                d
                for d in distances
                if d["family"] == family and d["q"] == 2 and d["width"] == w and d["fraction"] == t
            ]
            x = [item["inclination"] for item in values]
            ax.plot(
                x, [d["distance"] for d in values], style, marker="o", label=label, c=color, ms=4
            )
        ax.set_xticks(x, [f"{i}°" for i in x])
        ax.set_title(title, fontsize=11)
        ax.set_xlabel("Inclination")
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", alpha=0.18)
        ax.set_ylim(bottom=0)
    axes[0].set_ylabel("Image distance")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=4, frameon=False)
    fig.savefig(path, dpi=160)
    plt.close(fig)


def plot_diagnostics(path: Path, results: dict) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 5.3))
    fig.subplots_adjust(left=0.085, right=0.965, bottom=0.24, top=0.74, wspace=0.26)
    fig.text(
        0.085,
        0.91,
        "When does the ISCO fit give a narrow, incorrect interval?",
        fontsize=16,
        weight="bold",
    )
    fig.text(
        0.085,
        0.85,
        "Sharp disks   ·   Interior spins only   ·   All draws, including unresolved fits",
        fontsize=10.5,
    )
    groups = list(results["sharp"].values())
    x = np.arange(len(groups))
    ticks = ["ISCO", "¼", "½", "¾", "8 M"]

    def rate(field: str) -> np.ndarray:
        return np.array([100 * group["all"][field] / group["all"]["interior"] for group in groups])

    axes[0].plot(x, rate("isco_covered"), "o-", label="ISCO fit", color="#172944")
    axes[0].plot(x, rate("free_covered"), "o-", label="Free radius", color="#33816f")
    axes[0].set_title("True spin inside the 90% interval", size=11)
    missed = rate("silent_miss")
    flagged = rate("narrow_miss") - missed
    axes[1].bar(x, missed, color="#b6532a", label="No warning", width=0.58)
    axes[1].bar(x, flagged, bottom=missed, color="#9cb6cf", label="Warning", width=0.58)
    axes[1].set_title("True spin outside a narrow ISCO interval", size=11)
    for ax in axes:
        ax.set_ylim(0, 105)
        ax.set_yticks(np.arange(0, 101, 20), [f"{n}%" for n in range(0, 101, 20)])
        ax.set_xticks(x, ticks)
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", alpha=0.18)
        ax.set_axisbelow(True)
        ax.legend(loc="lower center", bbox_to_anchor=(0.5, -0.30), ncol=2, frameon=False)
    fig.text(
        0.5,
        0.035,
        "True inner radius as a fraction of the distance from the ISCO to 8 M",
        ha="center",
        size=10,
    )
    fig.savefig(path, dpi=160)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=validate_run_name, required=True)
    parser.add_argument("--run", type=validate_run_name, required=True)
    args = parser.parse_args()
    root = PROJECT_ROOT
    source = root / "runs" / args.source
    run = root / "runs" / args.run
    protocol = load_verified_protocol(source)
    verify_files(protocol["inputs"], root)
    upstream = load_verified_protocol(root / "runs" / protocol["source"])
    verify_files(upstream["inputs"], root)
    verify_files(upstream["meshes"], root)
    options = protocol["options"]
    complete = source / "complete.json"
    pairs = json.loads(complete.read_text())["pairs"]
    require(len(pairs) == len(options["spins"]) * len(options["inclinations"]), "incomplete grid")
    files = [
        Path(__file__).resolve(),
        complete,
        source / "protocol.json",
        root / "configs/default.toml",
    ]
    run.mkdir()
    write_protocol(
        run,
        dict(
            created=utc_now(),
            source=args.source,
            head=git_head(),
            inputs={str(f.relative_to(root)): file_sha256(f) for f in files},
        ),
    )
    snapshot_files(files, run / "snapshot", indexed=True)
    tables = []
    for j, record in enumerate(pairs):
        verify_files(record["outputs"], source)
        tables.append(
            np.genfromtxt(
                source / f"pair_{j:02d}.csv", delimiter=",", names=True, dtype=None, encoding="utf8"
            )
        )
    rows = np.concatenate(tables)
    cfg = load_config()
    prior = (cfg["prior"]["a_max"] - cfg["prior"]["a_min"]) / np.sqrt(12)
    results = summarize_study(rows, options, prior)
    distances = separation(source, rows, cfg["observation"]["sigma_n"])
    write_rows(run / "separation.csv", distances)
    write_rows(run / "cells.csv", by_cell(rows, prior))
    plot_diagnostics(run / "diagnostics.png", results)
    plot_map(run / "uncertainty.png", rows, options, prior)
    plot_profiles(run / "profiles.png", distances)
    write_json(run / "summary.json", results)
    print(results["checks"])


if __name__ == "__main__":
    main()
