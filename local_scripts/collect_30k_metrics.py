#!/usr/bin/env python3
"""Collect MAE, splat-count, and diagnostics CSVs from an EOGS 30k run root."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any, Mapping, Sequence

from eogs_30k_common import (
    DEFAULT_SCENES,
    DEFAULT_STEPS,
    backend_slug,
    count_ply_vertices,
    diff_path,
    flatten_json_record,
    latest_dsm_path,
    parse_mae_from_diff,
    read_jsonl,
    write_csv_rows,
)


TRAJECTORY_FIELDS = (
    "run",
    "scene",
    "backend",
    "iteration",
    "mae",
    "pred_dsm",
    "rdsm",
    "diff",
)
SPLAT_FIELDS = ("run", "scene", "backend", "iteration", "num_splats", "point_cloud")
DIAGNOSTIC_FILES = (
    ("loss_schedule", "loss_schedule.jsonl"),
    ("render", "render.jsonl"),
    ("prune_boundary", "prune_boundary.jsonl"),
    ("support_trace", "support_trace.jsonl"),
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-root", type=Path, required=True)
    parser.add_argument("--scenes", nargs="+", default=list(DEFAULT_SCENES))
    parser.add_argument("--steps", nargs="+", type=int, default=list(DEFAULT_STEPS))
    parser.add_argument("--backend", default="gsplat")
    parser.add_argument("--include-missing", action="store_true")
    return parser.parse_args()


def find_run_dir(run_root: Path, scene: str, backend: str) -> Path | None:
    pattern = f"eogs_{scene}_{backend_slug(backend)}_*"
    candidates = sorted((run_root / "runs").glob(pattern), key=lambda path: path.name)
    if not candidates:
        pattern = f"eogs_*_{scene}_{backend_slug(backend)}_*"
        candidates = sorted((run_root / "runs").glob(pattern), key=lambda path: path.name)
    return candidates[-1] if candidates else None


def collect_scene_rows(
    run_root: Path,
    scene: str,
    backend: str,
    steps: Sequence[int],
    include_missing: bool,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    run_dir = find_run_dir(run_root, scene, backend)
    if run_dir is None:
        if include_missing:
            return (
                [
                    {
                        "run": "",
                        "scene": scene,
                        "backend": backend,
                        "iteration": step,
                        "mae": "",
                        "pred_dsm": "",
                        "rdsm": "",
                        "diff": "",
                    }
                    for step in steps
                ],
                [
                    {
                        "run": "",
                        "scene": scene,
                        "backend": backend,
                        "iteration": step,
                        "num_splats": "",
                        "point_cloud": "",
                    }
                    for step in steps
                ],
            )
        return [], []

    trajectory_rows: list[dict[str, Any]] = []
    splat_rows: list[dict[str, Any]] = []
    for step in steps:
        dsm_dir = run_dir / "test_opNone" / f"ours_{step}" / "dsm"
        pred_dsm = latest_dsm_path(dsm_dir)
        eval_dir = run_dir / "dsm_eval" / f"iteration_{step}"
        rdsm = eval_dir / f"{scene}_rdsm.tif"
        diff = diff_path(eval_dir, scene)
        point_cloud = run_dir / "point_cloud" / f"iteration_{step}" / "point_cloud.ply"
        complete = pred_dsm is not None and rdsm.exists() and diff is not None and point_cloud.exists()
        if not complete and not include_missing:
            continue
        trajectory_rows.append(
            {
                "run": run_dir.name,
                "scene": scene,
                "backend": backend,
                "iteration": step,
                "mae": parse_mae_from_diff(diff),
                "pred_dsm": str(pred_dsm) if pred_dsm else "",
                "rdsm": str(rdsm) if rdsm.exists() else "",
                "diff": str(diff) if diff else "",
            }
        )
        splat_rows.append(
            {
                "run": run_dir.name,
                "scene": scene,
                "backend": backend,
                "iteration": step,
                "num_splats": count_ply_vertices(point_cloud),
                "point_cloud": str(point_cloud) if point_cloud.exists() else "",
            }
        )
    return trajectory_rows, splat_rows


def collect_diagnostics(run_root: Path, scenes: Sequence[str], backend: str) -> dict[str, list[dict[str, Any]]]:
    outputs: dict[str, list[dict[str, Any]]] = {name: [] for name, _ in DIAGNOSTIC_FILES}
    for scene in scenes:
        run_dir = find_run_dir(run_root, scene, backend)
        if run_dir is None:
            continue
        for name, filename in DIAGNOSTIC_FILES:
            for record in read_jsonl(run_dir / "experiment_diagnostics" / filename):
                row = {
                    "run": run_dir.name,
                    "scene": scene,
                    "backend": backend,
                    **flatten_json_record(record),
                }
                outputs[name].append(row)
    return outputs


def union_fieldnames(rows: Sequence[Mapping[str, Any]], preferred: Sequence[str]) -> list[str]:
    seen = list(preferred)
    for row in rows:
        for key in row:
            if key not in seen:
                seen.append(key)
    return seen


def main() -> None:
    args = parse_args()
    run_root = args.run_root.resolve()
    metrics_dir = run_root / "metrics"
    metrics_dir.mkdir(parents=True, exist_ok=True)

    trajectory_rows: list[dict[str, Any]] = []
    splat_rows: list[dict[str, Any]] = []
    for scene in args.scenes:
        scene_trajectory, scene_splats = collect_scene_rows(
            run_root,
            scene,
            args.backend,
            args.steps,
            args.include_missing,
        )
        trajectory_rows.extend(scene_trajectory)
        splat_rows.extend(scene_splats)

    write_csv_rows(metrics_dir / "trajectory.csv", TRAJECTORY_FIELDS, trajectory_rows)
    write_csv_rows(metrics_dir / "splat_counts.csv", SPLAT_FIELDS, splat_rows)

    diagnostics = collect_diagnostics(run_root, args.scenes, args.backend)
    for name, rows in diagnostics.items():
        if not rows:
            continue
        fieldnames = union_fieldnames(rows, ("run", "scene", "backend", "iteration"))
        write_csv_rows(metrics_dir / f"diagnostics_{name}.csv", fieldnames, rows)

    print(f"wrote {metrics_dir / 'trajectory.csv'} ({len(trajectory_rows)} rows)")
    print(f"wrote {metrics_dir / 'splat_counts.csv'} ({len(splat_rows)} rows)")


if __name__ == "__main__":
    main()
