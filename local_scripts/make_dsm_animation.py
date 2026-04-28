#!/usr/bin/env python3
"""Create DSM and DSM-diff GIF animations from EOGS trajectory outputs."""

from __future__ import annotations

import argparse
import io
import math
from pathlib import Path
from typing import Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
import rasterio

from eogs_30k_common import (
    DEFAULT_SCENES,
    DEFAULT_STEPS,
    backend_slug,
    count_ply_vertices,
    diff_path,
    parse_mae_from_diff,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-root", type=Path, required=True)
    parser.add_argument("--scenes", nargs="+", default=list(DEFAULT_SCENES))
    parser.add_argument("--steps", nargs="+", type=int, default=list(DEFAULT_STEPS))
    parser.add_argument("--backend", default="gsplat")
    parser.add_argument("--kind", choices=("rdsm", "diff", "both"), default="both")
    parser.add_argument("--fps", type=float, default=3.0)
    return parser.parse_args()


def find_run_dir(run_root: Path, scene: str, backend: str) -> Path | None:
    pattern = f"eogs_{scene}_{backend_slug(backend)}_*"
    candidates = sorted((run_root / "runs").glob(pattern), key=lambda path: path.name)
    if not candidates:
        pattern = f"eogs_*_{scene}_{backend_slug(backend)}_*"
        candidates = sorted((run_root / "runs").glob(pattern), key=lambda path: path.name)
    return candidates[-1] if candidates else None


def read_raster(path: Path) -> np.ndarray:
    with rasterio.open(path) as dataset:
        return dataset.read(1).astype(np.float32)


def sample_finite(values: np.ndarray, limit: int = 50000) -> np.ndarray:
    finite = values[np.isfinite(values)]
    if finite.size > limit:
        stride = max(1, finite.size // limit)
        finite = finite[::stride]
    return finite


def color_limits(arrays: Sequence[np.ndarray], kind: str) -> tuple[float, float]:
    samples = [sample_finite(array) for array in arrays]
    samples = [sample for sample in samples if sample.size]
    if not samples:
        return 0.0, 1.0
    values = np.concatenate(samples)
    if kind == "diff":
        limit = float(np.nanpercentile(np.abs(values), 98))
        if not math.isfinite(limit) or limit == 0:
            limit = 1.0
        return -limit, limit
    vmin = float(np.nanpercentile(values, 2))
    vmax = float(np.nanpercentile(values, 98))
    if not math.isfinite(vmin) or not math.isfinite(vmax) or vmin == vmax:
        return 0.0, 1.0
    return vmin, vmax


def frame_image(
    array: np.ndarray,
    *,
    scene: str,
    backend: str,
    iteration: int,
    mae: float | None,
    num_splats: int | None,
    kind: str,
    vmin: float,
    vmax: float,
) -> Image.Image:
    cmap = "coolwarm" if kind == "diff" else "viridis"
    title_bits = [scene, backend, f"iter {iteration}"]
    if mae is not None:
        title_bits.append(f"MAE {mae:.3f}")
    if num_splats is not None:
        title_bits.append(f"{num_splats:,} splats")

    fig, ax = plt.subplots(figsize=(6, 5), constrained_layout=True)
    image = ax.imshow(array, cmap=cmap, vmin=vmin, vmax=vmax)
    ax.set_title(" | ".join(title_bits), fontsize=10)
    ax.set_axis_off()
    cbar = fig.colorbar(image, ax=ax, shrink=0.8)
    cbar.set_label("DSM diff (m)" if kind == "diff" else "DSM height")
    buffer = io.BytesIO()
    fig.savefig(buffer, format="png", dpi=120)
    plt.close(fig)
    buffer.seek(0)
    return Image.open(buffer).convert("RGB")


def collect_frames(run_dir: Path, scene: str, backend: str, steps: Sequence[int], kind: str) -> list[tuple[int, Path, float | None, int | None]]:
    frames: list[tuple[int, Path, float | None, int | None]] = []
    for step in steps:
        eval_dir = run_dir / "dsm_eval" / f"iteration_{step}"
        path = eval_dir / f"{scene}_rdsm.tif" if kind == "rdsm" else diff_path(eval_dir, scene)
        if path is None or not path.exists():
            continue
        point_cloud = run_dir / "point_cloud" / f"iteration_{step}" / "point_cloud.ply"
        frames.append((step, path, parse_mae_from_diff(diff_path(eval_dir, scene)), count_ply_vertices(point_cloud)))
    return frames


def make_animation(run_root: Path, scene: str, backend: str, steps: Sequence[int], kind: str, fps: float) -> Path | None:
    run_dir = find_run_dir(run_root, scene, backend)
    if run_dir is None:
        print(f"missing run for {scene} {backend}")
        return None
    frame_specs = collect_frames(run_dir, scene, backend, steps, kind)
    if not frame_specs:
        print(f"no {kind} frames for {scene} {backend}")
        return None

    arrays = [read_raster(path) for _, path, _, _ in frame_specs]
    vmin, vmax = color_limits(arrays, kind)
    frames = [
        frame_image(
            array,
            scene=scene,
            backend=backend,
            iteration=step,
            mae=mae,
            num_splats=num_splats,
            kind=kind,
            vmin=vmin,
            vmax=vmax,
        )
        for array, (step, _, mae, num_splats) in zip(arrays, frame_specs)
    ]

    out_dir = run_root / "animations"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{scene}_{backend_slug(backend)}_{kind}.gif"
    duration_ms = max(1, int(1000 / fps))
    frames[0].save(
        out_path,
        save_all=True,
        append_images=frames[1:],
        duration=duration_ms,
        loop=0,
    )
    print(f"wrote {out_path}")
    return out_path


def main() -> None:
    args = parse_args()
    kinds = ("rdsm", "diff") if args.kind == "both" else (args.kind,)
    for scene in args.scenes:
        for kind in kinds:
            make_animation(args.run_root.resolve(), scene, args.backend, args.steps, kind, args.fps)


if __name__ == "__main__":
    main()
