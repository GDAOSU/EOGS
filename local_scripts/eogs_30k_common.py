#!/usr/bin/env python3
"""Shared helpers for local EOGS 30k DSM trajectory experiments."""

from __future__ import annotations

import csv
import json
import os
import re
import shlex
import subprocess
from datetime import datetime
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence


EOGS_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = EOGS_ROOT.parents[1]
GS_DIR = EOGS_ROOT / "src" / "gaussiansplatting"

DEFAULT_SCENES = (
    "IARPA_001",
    "IARPA_002",
    "IARPA_003",
    "JAX_004",
    "JAX_068",
    "JAX_214",
    "JAX_260",
)
DEFAULT_STEPS = (
    50,
    100,
    150,
    200,
    300,
    400,
    500,
    700,
    1000,
    1500,
    2000,
    3000,
    4000,
    5000,
    7500,
    10000,
    15000,
    20000,
    25000,
    30000,
)
COARSE_CHECKPOINTS = (5000, 10000, 15000, 20000, 25000, 30000)

DEFAULT_DATA_ROOT = REPO_ROOT / "data" / "eogs"
DEFAULT_OUTPUT_BASE = REPO_ROOT / "ignore" / "EOGS_runs"
DEFAULT_CONFIG = EOGS_ROOT / "configs" / "experiment" / "gsplat_30k_dsm_trajectory.json"
DEFAULT_GSPLAT_PATH = EOGS_ROOT.parent / "gsplat"


def timestamp_tag() -> str:
    return datetime.now().strftime("eogs_gsplat30k_%Y%m%d_%H%M%S")


def backend_slug(backend: str) -> str:
    return "diff" if backend in {"diff", "diff_gaussian"} else backend


def iteration_label(iterations: int) -> str:
    if iterations % 1000 == 0:
        return f"{iterations // 1000}k"
    return str(iterations)


def scene_run_name(scene: str, backend: str, iterations: int, tag: str, prefix: str = "") -> str:
    parts = ["eogs"]
    if prefix:
        parts.append(prefix.strip("_"))
    parts.extend([scene, backend_slug(backend), iteration_label(iterations), tag])
    return "_".join(parts)


def command_str(cmd: Sequence[str | os.PathLike[str]]) -> str:
    return shlex.join(str(part) for part in cmd)


def git_rev(path: Path) -> str | None:
    try:
        return subprocess.check_output(
            ["git", "-C", str(path), "rev-parse", "HEAD"],
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
    except Exception:
        return None


def git_status(path: Path) -> str:
    try:
        return subprocess.check_output(
            ["git", "-C", str(path), "status", "--short"],
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
    except Exception as exc:
        return f"<unavailable: {exc}>"


def ensure_data_root(data_root: Path, scenes: Iterable[str]) -> None:
    missing: list[str] = []
    for scene in scenes:
        source = data_root / "affine_models" / scene
        truth = data_root / "truth" / scene
        images = data_root / "images" / scene
        for path in (
            source / "affine_models.json",
            source / "train.txt",
            source / "test.txt",
            truth / f"{scene}_DSM.tif",
            images,
        ):
            if not path.exists():
                missing.append(str(path))
    if missing:
        raise FileNotFoundError("Missing EOGS inputs:\n" + "\n".join(missing))


def latest_dsm_path(dsm_dir: Path) -> Path | None:
    if not dsm_dir.exists():
        return None
    files = sorted(path for path in dsm_dir.iterdir() if path.is_file())
    return files[-1] if files else None


def diff_path(eval_dir: Path, scene: str) -> Path | None:
    matches = sorted(eval_dir.glob(f"{scene}_rdsm_diff_*.tif"))
    return matches[-1] if matches else None


def parse_mae_from_diff(path: Path | None) -> float | None:
    if path is None:
        return None
    match = re.search(r"_diff_([0-9.eE+-]+)\.tif$", path.name)
    return float(match.group(1)) if match else None


def count_ply_vertices(ply_path: Path) -> int | None:
    if not ply_path.exists():
        return None
    with ply_path.open("rb") as handle:
        for raw_line in handle:
            line = raw_line.decode("ascii", errors="ignore").strip()
            if line.startswith("element vertex "):
                return int(line.split()[-1])
            if line == "end_header":
                break
    return None


def latest_checkpoint(run_dir: Path) -> Path | None:
    def key(path: Path) -> int:
        match = re.search(r"chkpnt(\d+)\.pth$", path.name)
        return int(match.group(1)) if match else -1

    matches = sorted(run_dir.glob("chkpnt*.pth"), key=key)
    return matches[-1] if matches else None


def training_complete(run_dir: Path, iteration: int) -> bool:
    point_cloud = run_dir / "point_cloud" / f"iteration_{iteration}" / "point_cloud.ply"
    color_correction = run_dir / "color_correction" / f"iteration_{iteration}" / "color_correction.pth"
    return point_cloud.exists() and color_correction.exists()


def eval_complete(run_dir: Path, scene: str, iteration: int) -> bool:
    eval_dir = run_dir / "dsm_eval" / f"iteration_{iteration}"
    return (eval_dir / f"{scene}_rdsm.tif").exists() and diff_path(eval_dir, scene) is not None


def write_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(jsonable(payload), indent=2, sort_keys=True) + "\n", encoding="utf-8")


def jsonable(value: Any) -> Any:
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, Mapping):
        return {str(k): jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [jsonable(v) for v in value]
    return value


def read_csv_rows(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        return []
    with path.open("r", newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def write_csv_rows(path: Path, fieldnames: Sequence[str], rows: Sequence[Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({name: row.get(name, "") for name in fieldnames})


def append_unique_csv(
    path: Path,
    fieldnames: Sequence[str],
    row: Mapping[str, Any],
    key_fields: Sequence[str],
) -> None:
    existing = read_csv_rows(path)
    row_key = tuple(str(row.get(field, "")) for field in key_fields)
    kept = [
        old
        for old in existing
        if tuple(str(old.get(field, "")) for field in key_fields) != row_key
    ]
    kept.append({name: row.get(name, "") for name in fieldnames})
    write_csv_rows(path, fieldnames, kept)


def flatten_json_record(record: Mapping[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for key, value in record.items():
        if isinstance(value, (str, int, float, bool)) or value is None:
            out[key] = value
        else:
            out[key] = json.dumps(jsonable(value), sort_keys=True)
    return out


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            stripped = line.strip()
            if stripped:
                rows.append(json.loads(stripped))
    return rows
