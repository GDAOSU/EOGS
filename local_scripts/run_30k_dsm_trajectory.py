#!/usr/bin/env python3
"""Run resumable EOGS 30k DSM trajectories for the gsplat backend."""

from __future__ import annotations

import argparse
import os
import queue
import shutil
import subprocess
import sys
import threading
import traceback
from pathlib import Path
from typing import Any, Sequence

from eogs_30k_common import (
    COARSE_CHECKPOINTS,
    DEFAULT_CONFIG,
    DEFAULT_DATA_ROOT,
    DEFAULT_GSPLAT_PATH,
    DEFAULT_OUTPUT_BASE,
    DEFAULT_SCENES,
    DEFAULT_STEPS,
    EOGS_ROOT,
    GS_DIR,
    REPO_ROOT,
    append_unique_csv,
    command_str,
    diff_path,
    ensure_data_root,
    eval_complete,
    git_rev,
    git_status,
    iteration_label,
    latest_checkpoint,
    latest_dsm_path,
    parse_mae_from_diff,
    scene_run_name,
    timestamp_tag,
    training_complete,
    count_ply_vertices,
    write_json,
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

CSV_LOCK = threading.Lock()
PRINT_LOCK = threading.Lock()


def default_gpus() -> list[str]:
    raw = os.environ.get("EOGS_GPUS", "0,1")
    return [part.strip() for part in raw.replace(";", ",").split(",") if part.strip()]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--python", type=Path, default=Path(sys.executable))
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--output-base", type=Path, default=DEFAULT_OUTPUT_BASE)
    parser.add_argument("--run-root", type=Path, default=None)
    parser.add_argument("--tag", default=None)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--gsplat-path", type=Path, default=DEFAULT_GSPLAT_PATH)
    parser.add_argument("--scenes", nargs="+", default=list(DEFAULT_SCENES))
    parser.add_argument("--steps", nargs="+", type=int, default=list(DEFAULT_STEPS))
    parser.add_argument("--iterations", type=int, default=max(DEFAULT_STEPS))
    parser.add_argument("--backend", default="gsplat", choices=("gsplat", "diff_gaussian"))
    parser.add_argument("--gpus", nargs="+", default=default_gpus())
    parser.add_argument("--skip-preflight", action="store_true")
    parser.add_argument("--smoke-first", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--smoke-only", action="store_true")
    parser.add_argument("--postprocess", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--refresh-sources", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def log_line(path: Path, message: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(message.rstrip() + "\n")


def run_cmd(
    cmd: Sequence[str | os.PathLike[str]],
    *,
    cwd: Path,
    env: dict[str, str],
    run_log: Path,
    worker_log: Path,
    dry_run: bool,
) -> None:
    rendered = command_str(cmd)
    if dry_run:
        with PRINT_LOCK:
            print(f"cd {cwd} && {rendered}")
        return

    log_line(worker_log, f"$ {rendered}")
    run_log.parent.mkdir(parents=True, exist_ok=True)
    with run_log.open("a", encoding="utf-8") as handle:
        handle.write(f"\n$ {rendered}\n")
        handle.flush()
        subprocess.run(
            [str(part) for part in cmd],
            cwd=str(cwd),
            env=env,
            stdout=handle,
            stderr=subprocess.STDOUT,
            check=True,
        )


def torch_lib_path() -> str | None:
    try:
        import torch

        return str(Path(torch.__file__).resolve().parent / "lib")
    except Exception:
        return None


TORCH_LIB = torch_lib_path()


def prepend_env_path(env: dict[str, str], name: str, values: Sequence[Path | str]) -> None:
    current = env.get(name, "")
    parts = [str(value) for value in values if str(value)]
    if current:
        parts.append(current)
    env[name] = os.pathsep.join(parts)


def env_for(args: argparse.Namespace, gpu: str) -> dict[str, str]:
    env = os.environ.copy()
    prepend_env_path(
        env,
        "PYTHONPATH",
        (
            GS_DIR,
            EOGS_ROOT,
            GS_DIR / "submodules" / "simple-knn",
            GS_DIR / "submodules" / "diff-gaussian-rasterization",
        ),
    )
    if TORCH_LIB:
        prepend_env_path(env, "LD_LIBRARY_PATH", (TORCH_LIB,))
    env["CUDA_VISIBLE_DEVICES"] = str(gpu)
    env["EOGS_EXPERIMENT_CONFIG"] = str(args.config.resolve())
    env["EOGS_RENDER_BACKEND"] = args.backend
    env["EOGS_GSPLAT_PATH"] = str(args.gsplat_path.resolve())
    env.setdefault("MAX_JOBS", "4")
    return env


def prepare_source_copy(args: argparse.Namespace, run_root: Path, scene: str, run_name: str) -> Path:
    source_root = args.data_root / "affine_models" / scene
    run_source = run_root / "sources" / run_name
    if args.refresh_sources and run_source.exists():
        shutil.rmtree(run_source)
    run_source.mkdir(parents=True, exist_ok=True)
    for filename in ("affine_models.json", "train.txt", "test.txt", "points3d.ply"):
        source_file = source_root / filename
        if source_file.exists():
            shutil.copy2(source_file, run_source / filename)
    return run_source


def append_metrics(
    run_root: Path,
    run_name: str,
    run_dir: Path,
    scene: str,
    backend: str,
    iteration: int,
    metrics_prefix: str = "",
) -> None:
    dsm_dir = run_dir / "test_opNone" / f"ours_{iteration}" / "dsm"
    pred_dsm = latest_dsm_path(dsm_dir)
    eval_dir = run_dir / "dsm_eval" / f"iteration_{iteration}"
    rdsm = eval_dir / f"{scene}_rdsm.tif"
    diff = diff_path(eval_dir, scene)
    point_cloud = run_dir / "point_cloud" / f"iteration_{iteration}" / "point_cloud.ply"

    trajectory_row = {
        "run": run_name,
        "scene": scene,
        "backend": backend,
        "iteration": iteration,
        "mae": parse_mae_from_diff(diff),
        "pred_dsm": str(pred_dsm) if pred_dsm else "",
        "rdsm": str(rdsm) if rdsm.exists() else "",
        "diff": str(diff) if diff else "",
    }
    splat_row = {
        "run": run_name,
        "scene": scene,
        "backend": backend,
        "iteration": iteration,
        "num_splats": count_ply_vertices(point_cloud),
        "point_cloud": str(point_cloud) if point_cloud.exists() else "",
    }
    with CSV_LOCK:
        metrics_dir = run_root / "metrics"
        append_unique_csv(
            metrics_dir / f"{metrics_prefix}trajectory.csv",
            TRAJECTORY_FIELDS,
            trajectory_row,
            ("run", "scene", "backend", "iteration"),
        )
        append_unique_csv(
            metrics_dir / f"{metrics_prefix}splat_counts.csv",
            SPLAT_FIELDS,
            splat_row,
            ("run", "scene", "backend", "iteration"),
        )


def train_command(
    args: argparse.Namespace,
    source: Path,
    run_dir: Path,
    scene: str,
    steps: Sequence[int],
    iterations: int,
) -> list[str]:
    checkpoint_iterations = [step for step in COARSE_CHECKPOINTS if step <= iterations]
    cmd = [
        str(args.python),
        "train.py",
        "-s",
        str(source),
        "--images",
        str(args.data_root / "images" / scene),
        "--eval",
        "-m",
        str(run_dir),
        "--sh_degree",
        "0",
        "--iterations",
        str(iterations),
        "--save_iterations",
        *[str(step) for step in steps if step <= iterations],
        "--experiment_config",
        str(args.config),
    ]
    if checkpoint_iterations:
        cmd.extend(["--checkpoint_iterations", *[str(step) for step in checkpoint_iterations]])
    checkpoint = latest_checkpoint(run_dir)
    if checkpoint is not None and not training_complete(run_dir, iterations):
        cmd.extend(["--start_checkpoint", str(checkpoint)])
    return cmd


def run_scene(
    args: argparse.Namespace,
    run_root: Path,
    scene: str,
    gpu: str,
    steps: Sequence[int],
    iterations: int,
    *,
    run_prefix: str = "",
    metrics_prefix: str = "",
) -> None:
    run_name = scene_run_name(scene, args.backend, iterations, run_root.name, prefix=run_prefix)
    run_dir = run_root / "runs" / run_name
    run_log = run_dir / "run.log"
    worker_log = run_root / "logs" / f"worker_gpu{gpu}.log"
    env = env_for(args, gpu)

    if args.dry_run:
        source = run_root / "sources" / run_name
    else:
        source = prepare_source_copy(args, run_root, scene, run_name)
        run_dir.mkdir(parents=True, exist_ok=True)

    if not training_complete(run_dir, iterations):
        run_cmd(
            train_command(args, source, run_dir, scene, steps, iterations),
            cwd=GS_DIR,
            env=env,
            run_log=run_log,
            worker_log=worker_log,
            dry_run=args.dry_run,
        )
    else:
        log_line(worker_log, f"{run_name}: training already complete")

    for step in steps:
        if step > iterations:
            continue
        point_cloud = run_dir / "point_cloud" / f"iteration_{step}" / "point_cloud.ply"
        if not args.dry_run and not point_cloud.exists():
            raise FileNotFoundError(f"Missing saved point cloud for {run_name} iteration {step}: {point_cloud}")

        if not eval_complete(run_dir, scene, step):
            dsm_dir = run_dir / "test_opNone" / f"ours_{step}" / "dsm"
            if args.dry_run or latest_dsm_path(dsm_dir) is None:
                render_cmd = [
                    str(args.python),
                    "render.py",
                    "-m",
                    str(run_dir),
                    "--iteration",
                    str(step),
                    "--skip_train",
                    "--quiet",
                    "--experiment_config",
                    str(args.config),
                ]
                run_cmd(render_cmd, cwd=GS_DIR, env=env, run_log=run_log, worker_log=worker_log, dry_run=args.dry_run)

            pred_dsm = latest_dsm_path(dsm_dir)
            if not args.dry_run and pred_dsm is None:
                raise FileNotFoundError(f"Render did not produce DSM files in {dsm_dir}")

            eval_out = run_dir / "dsm_eval" / f"iteration_{step}"
            if not args.dry_run:
                eval_out.mkdir(parents=True, exist_ok=True)
            eval_cmd = [
                str(args.python),
                str(EOGS_ROOT / "scripts" / "eval" / "eval_dsm.py"),
                "--pred-dsm-path",
                str(pred_dsm if pred_dsm else dsm_dir / "<latest>"),
                "--gt-dir",
                str(args.data_root / "truth" / scene),
                "--out-dir",
                str(eval_out),
                "--aoi-id",
                scene,
            ]
            run_cmd(eval_cmd, cwd=EOGS_ROOT, env=env, run_log=run_log, worker_log=worker_log, dry_run=args.dry_run)
        else:
            log_line(worker_log, f"{run_name}: eval iteration {step} already complete")

        if not args.dry_run:
            append_metrics(run_root, run_name, run_dir, scene, args.backend, step, metrics_prefix=metrics_prefix)


def run_preflight(args: argparse.Namespace, run_root: Path) -> None:
    if args.skip_preflight:
        return
    env = env_for(args, args.gpus[0])
    log_path = run_root / "logs" / "preflight_gsplat_build.log"
    worker_log = run_root / "logs" / f"worker_gpu{args.gpus[0]}.log"
    run_cmd(
        [
            str(args.python),
            "-c",
            "import diff_gaussian_rasterization; import simple_knn._C; print('EOGS CUDA kernels OK')",
        ],
        cwd=GS_DIR,
        env=env,
        run_log=log_path,
        worker_log=worker_log,
        dry_run=args.dry_run,
    )
    run_cmd(
        [
            str(args.python),
            "-c",
            (
                "from gaussian_renderer.gsplat_backend import _import_gsplat; "
                "funcs=_import_gsplat(None); print('gsplat backend OK', [f.__name__ for f in funcs])"
            ),
        ],
        cwd=GS_DIR,
        env=env,
        run_log=log_path,
        worker_log=worker_log,
        dry_run=args.dry_run,
    )


def run_scene_queue(
    args: argparse.Namespace,
    run_root: Path,
    scenes: Sequence[str],
    steps: Sequence[int],
    iterations: int,
    *,
    run_prefix: str = "",
    metrics_prefix: str = "",
) -> None:
    if args.dry_run:
        for index, scene in enumerate(scenes):
            gpu = args.gpus[index % len(args.gpus)]
            run_scene(args, run_root, scene, gpu, steps, iterations, run_prefix=run_prefix, metrics_prefix=metrics_prefix)
        return

    work: queue.Queue[str] = queue.Queue()
    for scene in scenes:
        work.put(scene)
    errors: list[tuple[str, str]] = []
    error_lock = threading.Lock()

    def worker(gpu: str) -> None:
        while True:
            try:
                scene = work.get_nowait()
            except queue.Empty:
                return
            try:
                log_line(run_root / "logs" / f"worker_gpu{gpu}.log", f"starting {scene}")
                run_scene(
                    args,
                    run_root,
                    scene,
                    gpu,
                    steps,
                    iterations,
                    run_prefix=run_prefix,
                    metrics_prefix=metrics_prefix,
                )
                log_line(run_root / "logs" / f"worker_gpu{gpu}.log", f"finished {scene}")
            except Exception:
                with error_lock:
                    errors.append((scene, traceback.format_exc()))
            finally:
                work.task_done()

    threads = [threading.Thread(target=worker, args=(gpu,), daemon=False) for gpu in args.gpus]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    if errors:
        details = "\n\n".join(f"{scene}\n{trace}" for scene, trace in errors)
        raise RuntimeError(f"{len(errors)} scene(s) failed:\n{details}")


def run_postprocess(
    args: argparse.Namespace,
    run_root: Path,
    scenes: Sequence[str],
    steps: Sequence[int],
) -> None:
    env = env_for(args, args.gpus[0])
    postprocess_log = run_root / "logs" / "postprocess.log"
    worker_log = run_root / "logs" / f"worker_gpu{args.gpus[0]}.log"
    common = ["--run-root", str(run_root), "--scenes", *scenes, "--steps", *[str(step) for step in steps]]
    report_cmd = [str(args.python), str(EOGS_ROOT / "local_scripts" / "make_30k_report.py"), "--run-root", str(run_root)]
    if args.iterations != 30000:
        label = iteration_label(args.iterations)
        report_cmd.extend(
            [
                "--title",
                f"EOGS gsplat {label} DSM Trajectory Report",
                "--output-name",
                f"EOGS_gsplat_{label}_DSM_Report.md",
            ]
        )
    commands = (
        [str(args.python), str(EOGS_ROOT / "local_scripts" / "collect_30k_metrics.py"), *common],
        [str(args.python), str(EOGS_ROOT / "local_scripts" / "make_dsm_animation.py"), *common],
        report_cmd,
    )
    for cmd in commands:
        run_cmd(cmd, cwd=EOGS_ROOT, env=env, run_log=postprocess_log, worker_log=worker_log, dry_run=args.dry_run)


def write_manifest(args: argparse.Namespace, run_root: Path) -> None:
    payload: dict[str, Any] = {
        "run_root": run_root,
        "data_root": args.data_root.resolve(),
        "config": args.config.resolve(),
        "gsplat_path": args.gsplat_path.resolve(),
        "scenes": args.scenes,
        "steps": args.steps,
        "iterations": args.iterations,
        "backend": args.backend,
        "gpus": args.gpus,
        "python": args.python,
        "commands": {
            "full": (
                "pixi run -e eogs python thirdparty/EOGS/local_scripts/run_30k_dsm_trajectory.py "
                f"--run-root {run_root}"
            ),
            "collect": f"pixi run -e eogs python thirdparty/EOGS/local_scripts/collect_30k_metrics.py --run-root {run_root}",
            "animations": f"pixi run -e eogs python thirdparty/EOGS/local_scripts/make_dsm_animation.py --run-root {run_root}",
            "report": f"pixi run -e eogs python thirdparty/EOGS/local_scripts/make_30k_report.py --run-root {run_root}",
        },
        "git": {
            "root": git_rev(REPO_ROOT),
            "eogs": git_rev(EOGS_ROOT),
            "gsplat": git_rev(args.gsplat_path),
            "root_status": git_status(REPO_ROOT),
            "eogs_status": git_status(EOGS_ROOT),
            "gsplat_status": git_status(args.gsplat_path),
        },
    }
    if args.dry_run:
        print("MANIFEST")
        print(payload)
    else:
        write_json(run_root / "manifest.json", payload)


def main() -> None:
    args = parse_args()
    args.data_root = args.data_root.resolve()
    args.output_base = args.output_base.resolve()
    args.config = args.config.resolve()
    args.gsplat_path = args.gsplat_path.resolve()
    args.steps = sorted(set(int(step) for step in args.steps))
    args.scenes = list(args.scenes)
    args.gpus = [str(gpu) for gpu in args.gpus]
    if not args.gpus:
        raise ValueError("At least one GPU id is required")
    if args.iterations < max(args.steps):
        raise ValueError("--iterations must be >= max(--steps)")

    tag = args.tag or timestamp_tag()
    run_root = (args.run_root.resolve() if args.run_root else args.output_base / tag)

    if not args.dry_run:
        ensure_data_root(args.data_root, args.scenes)
        for dirname in ("logs", "metrics", "animations", "report", "runs", "sources"):
            (run_root / dirname).mkdir(parents=True, exist_ok=True)

    write_manifest(args, run_root)
    run_preflight(args, run_root)

    if args.smoke_first or args.smoke_only:
        run_scene_queue(
            args,
            run_root,
            [args.scenes[0]],
            [50, 100],
            100,
            run_prefix="smoke",
            metrics_prefix="smoke_",
        )
    if args.smoke_only:
        if args.postprocess:
            run_postprocess(args, run_root, [args.scenes[0]], [50, 100])
        return

    run_scene_queue(args, run_root, args.scenes, args.steps, args.iterations)
    if args.postprocess:
        run_postprocess(args, run_root, args.scenes, args.steps)
    if not args.dry_run:
        print(f"wrote run root: {run_root}")
        print(f"full trajectory: {run_root / 'metrics' / 'trajectory.csv'}")
        print(f"splat counts: {run_root / 'metrics' / 'splat_counts.csv'}")


if __name__ == "__main__":
    main()
