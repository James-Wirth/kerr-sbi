import json
import os
import shutil
import signal
import subprocess
import time
from collections.abc import Iterable, Mapping
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

from kerr_sbi.persistence import file_sha256, write_json

PROJECT_ROOT = Path(__file__).resolve().parents[2]
TRAINING_IDENTITY_FILES = (
    "src/kerr_sbi/data.py",
    "src/kerr_sbi/model.py",
    "src/kerr_sbi/train.py",
    "src/kerr_sbi/obs_model.py",
    "src/kerr_sbi/checkpoint.py",
    "src/kerr_sbi/inference.py",
    "src/kerr_sbi/persistence.py",
    "src/kerr_sbi/telemetry.py",
    "src/kerr_sbi/experiments.py",
    "configs/default.toml",
    "configs/scene_template.toml",
)


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def utc_now() -> str:
    return datetime.now(UTC).isoformat()


def validate_run_name(name: str) -> str:
    require(bool(name) and Path(name).name == name and name not in {".", ".."}, "invalid run name")
    return name


def verify_files(digests: Mapping[str, str], root: Path | None = None) -> None:
    for name, expected in digests.items():
        path = Path(name)
        if root is not None and not path.is_absolute():
            path = root / path
        require(path.is_file(), f"missing input: {name}")
        require(file_sha256(path) == expected, f"changed input: {name}")


def hash_tree(
    directories: Iterable[Path],
    root: Path | None = None,
    exclude_dir: Path | None = None,
) -> dict[str, str]:
    excluded = exclude_dir.resolve() if exclude_dir is not None else None
    digests: dict[str, str] = {}
    for directory in directories:
        if not directory.exists():
            continue
        for path in sorted(directory.rglob("*")):
            if not path.is_file() or "__pycache__" in path.parts:
                continue
            if path.name == ".DS_Store" or (
                path.name.startswith(".") and path.name.endswith(".lock")
            ):
                continue
            if excluded is not None and excluded in path.resolve().parents:
                continue
            key = str(path.relative_to(root)) if root is not None else str(path)
            digests[key] = file_sha256(path)
    return digests


def hash_training_identity(root: Path = PROJECT_ROOT, relative: bool = False) -> dict[str, str]:
    digests: dict[str, str] = {}
    for rel in TRAINING_IDENTITY_FILES:
        path = root / rel
        key = rel if relative else str(path)
        digests[key] = file_sha256(path)
    return digests


def snapshot_files(paths: Iterable[Path], destination: Path, indexed: bool = False) -> None:
    destination.mkdir(parents=True, exist_ok=True)
    for index, path in enumerate(paths):
        name = f"{index:02}_{path.name}" if indexed else path.name
        shutil.copy2(path, destination / name)


def git_head(repo: Path = PROJECT_ROOT) -> str:
    return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=repo, text=True).strip()


def git_status(repo: Path | None = PROJECT_ROOT, porcelain: bool = False) -> str | None:
    if repo is None or not repo.exists():
        return None
    flag = "--porcelain" if porcelain else "--short"
    return subprocess.check_output(["git", "status", flag], cwd=repo, text=True)


def renderer_repo_path(explicit: Path | None = None) -> Path | None:
    if explicit is not None:
        return explicit
    value = os.environ.get("NULLGEO_REPO")
    return Path(value) if value else None


def verify_binary_identity(identity_path: Path, check_archive: bool = False) -> dict[str, Any]:
    identity = json.loads(identity_path.read_text())
    require(
        file_sha256(Path(identity["binary_path"])) == identity["binary_sha256"],
        "renderer binary identity mismatch",
    )
    if check_archive:
        archive = identity_path.parent / "source.tar"
        require(
            file_sha256(archive) == identity["source_archive_sha256"],
            "renderer archive identity mismatch",
        )
    return identity


def write_protocol(destination: Path, protocol: dict[str, Any]) -> str:
    path = destination / "protocol.json"
    write_json(path, protocol)
    digest = file_sha256(path)
    (destination / "protocol.sha256").write_text(digest + "\n")
    return digest


def load_verified_protocol(destination: Path) -> dict[str, Any]:
    path = destination / "protocol.json"
    expected = (destination / "protocol.sha256").read_text().strip()
    require(file_sha256(path) == expected, "protocol changed")
    return json.loads(path.read_text())


def check_budget(
    destination: Path,
    start: float,
    max_seconds: float,
    max_bytes: int,
) -> tuple[float, int]:
    remaining = max_seconds - (time.monotonic() - start)
    require(remaining > 0, "wall budget exceeded")
    size = sum(p.stat().st_size for p in destination.rglob("*") if p.is_file())
    require(size <= max_bytes, "storage budget exceeded")
    return remaining, size


@contextmanager
def wall_deadline(seconds: float, message: str = "study deadline reached"):
    def handler(signum: int, frame: object) -> None:
        raise TimeoutError(message)

    previous = signal.signal(signal.SIGALRM, handler)
    signal.setitimer(signal.ITIMER_REAL, max(seconds, 1e-3))
    try:
        yield
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, previous)


def kerr_stylized_scene(
    *,
    spin: float,
    inclination_deg: float,
    distance: float,
    width: int,
    height: int | None = None,
    fov_deg: float | None = None,
    screen_half_width: float | None = None,
    supersample: int = 1,
    supersample_max: int | None = None,
    jitter: bool = False,
    r_in: float = 0.0,
    r_out: float = 15.0,
    emissivity_index: float = 2.0,
    g_power: float = 3.0,
    tolerance: float = 1e-9,
    max_steps: int = 20000,
) -> dict[str, Any]:
    if fov_deg is None:
        require(screen_half_width is not None, "fov_deg or screen_half_width is required")
        fov_deg = float(2 * np.rad2deg(np.arctan(screen_half_width / distance)))
    angle = np.deg2rad(inclination_deg)
    return {
        "metric": {"kind": "kerr", "mass": 1.0, "spin": float(spin)},
        "camera": {
            "position": [float(-distance * np.sin(angle)), 0.0, float(distance * np.cos(angle))],
            "fov_deg": float(fov_deg),
            "width": int(width),
            "height": int(width if height is None else height),
            "supersample": int(supersample),
            "supersample_max": int(supersample if supersample_max is None else supersample_max),
            "jitter": bool(jitter),
        },
        "disk": {
            "model": "stylized",
            "r_in": float(r_in),
            "r_out": float(r_out),
            "emissivity_index": float(emissivity_index),
            "g_power": float(g_power),
        },
        "sky": {"uniform": [0.0, 0.0, 0.0]},
        "integrator": {"tol": float(tolerance), "max_steps": int(max_steps)},
    }
