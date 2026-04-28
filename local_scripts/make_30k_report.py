#!/usr/bin/env python3
"""Generate plots and a markdown report for an EOGS 30k DSM trajectory run."""

from __future__ import annotations

import argparse
import csv
import os
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from eogs_30k_common import iteration_label


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-root", type=Path, required=True)
    parser.add_argument("--backend", default="gsplat")
    parser.add_argument("--title", default=None)
    parser.add_argument("--output-name", default=None)
    return parser.parse_args()


def read_rows(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    with path.open("r", newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    for row in rows:
        for key in ("iteration", "mae", "num_splats"):
            if key not in row or row[key] in {"", None}:
                continue
            row[key] = float(row[key]) if key == "mae" else int(float(row[key]))
    return rows


def group_by(rows: Iterable[Mapping[str, Any]], key: str) -> dict[str, list[dict[str, Any]]]:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[str(row[key])].append(dict(row))
    for values in grouped.values():
        values.sort(key=lambda row: int(row["iteration"]))
    return grouped


def save_mae_plots(report_dir: Path, trajectory: list[dict[str, Any]]) -> list[Path]:
    plots_dir = report_dir / "plots"
    plots_dir.mkdir(parents=True, exist_ok=True)
    paths: list[Path] = []
    by_scene = group_by(trajectory, "scene")

    fig, ax = plt.subplots(figsize=(9, 5), constrained_layout=True)
    for scene, rows in sorted(by_scene.items()):
        ax.plot([row["iteration"] for row in rows], [row["mae"] for row in rows], marker="o", label=scene)
    ax.set_xscale("log")
    ax.set_xlabel("Iteration")
    ax.set_ylabel("DSM MAE")
    ax.set_title("EOGS gsplat DSM MAE trajectories")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8)
    path = plots_dir / "all_sites_mae_trajectories.png"
    fig.savefig(path, dpi=160)
    plt.close(fig)
    paths.append(path)

    for scene, rows in sorted(by_scene.items()):
        fig, ax = plt.subplots(figsize=(7, 4), constrained_layout=True)
        ax.plot([row["iteration"] for row in rows], [row["mae"] for row in rows], marker="o")
        ax.set_xscale("log")
        ax.set_xlabel("Iteration")
        ax.set_ylabel("DSM MAE")
        ax.set_title(f"{scene} DSM MAE")
        ax.grid(True, alpha=0.3)
        path = plots_dir / f"{scene}_mae_trajectory.png"
        fig.savefig(path, dpi=160)
        plt.close(fig)
        paths.append(path)
    return paths


def save_splat_plots(report_dir: Path, splats: list[dict[str, Any]]) -> list[Path]:
    plots_dir = report_dir / "plots"
    plots_dir.mkdir(parents=True, exist_ok=True)
    paths: list[Path] = []
    by_scene = group_by(splats, "scene")

    fig, ax = plt.subplots(figsize=(9, 5), constrained_layout=True)
    for scene, rows in sorted(by_scene.items()):
        ax.plot([row["iteration"] for row in rows], [row["num_splats"] for row in rows], marker="o", label=scene)
    ax.set_xscale("log")
    ax.set_xlabel("Iteration")
    ax.set_ylabel("Number of splats")
    ax.set_title("EOGS gsplat splat-count trajectories")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8)
    path = plots_dir / "all_sites_splat_counts.png"
    fig.savefig(path, dpi=160)
    plt.close(fig)
    paths.append(path)

    for scene, rows in sorted(by_scene.items()):
        fig, ax = plt.subplots(figsize=(7, 4), constrained_layout=True)
        ax.plot([row["iteration"] for row in rows], [row["num_splats"] for row in rows], marker="o")
        ax.set_xscale("log")
        ax.set_xlabel("Iteration")
        ax.set_ylabel("Number of splats")
        ax.set_title(f"{scene} splat count")
        ax.grid(True, alpha=0.3)
        path = plots_dir / f"{scene}_splat_count.png"
        fig.savefig(path, dpi=160)
        plt.close(fig)
        paths.append(path)
    return paths


def save_mae_vs_splats(report_dir: Path, trajectory: list[dict[str, Any]], splats: list[dict[str, Any]]) -> Path | None:
    splat_by_key = {
        (row["run"], row["scene"], row["backend"], row["iteration"]): row["num_splats"]
        for row in splats
        if row.get("num_splats") not in {"", None}
    }
    joined: list[dict[str, Any]] = []
    for row in trajectory:
        key = (row["run"], row["scene"], row["backend"], row["iteration"])
        if key in splat_by_key:
            joined.append({**row, "num_splats": splat_by_key[key]})
    if not joined:
        return None

    fig, ax = plt.subplots(figsize=(8, 5), constrained_layout=True)
    for scene, rows in sorted(group_by(joined, "scene").items()):
        ax.plot([row["num_splats"] for row in rows], [row["mae"] for row in rows], marker="o", label=scene)
    ax.set_xlabel("Number of splats")
    ax.set_ylabel("DSM MAE")
    ax.set_title("DSM MAE vs splat count")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8)
    path = report_dir / "plots" / "mae_vs_splats.png"
    fig.savefig(path, dpi=160)
    plt.close(fig)
    return path


def summarize_scene(rows: Sequence[dict[str, Any]]) -> tuple[dict[str, Any], dict[str, Any]]:
    complete = [row for row in rows if row.get("mae") not in {"", None}]
    final = max(complete, key=lambda row: int(row["iteration"]))
    best = min(complete, key=lambda row: float(row["mae"]))
    return final, best


def markdown_table(rows: Sequence[Sequence[Any]], headers: Sequence[str]) -> str:
    out = ["| " + " | ".join(headers) + " |"]
    out.append("| " + " | ".join("---" for _ in headers) + " |")
    for row in rows:
        out.append("| " + " | ".join(str(value) for value in row) + " |")
    return "\n".join(out)


def rel(path: Path, base: Path) -> str:
    return os.path.relpath(path, start=base)


def write_report(
    run_root: Path,
    report_dir: Path,
    trajectory: list[dict[str, Any]],
    splats: list[dict[str, Any]],
    plot_paths: Sequence[Path],
    title: str,
    output_name: str,
) -> Path:
    by_scene = group_by(trajectory, "scene")
    splat_by_key = {
        (row["run"], row["scene"], row["backend"], row["iteration"]): row.get("num_splats", "")
        for row in splats
    }
    table_rows = []
    for scene, rows in sorted(by_scene.items()):
        final, best = summarize_scene(rows)
        final_splats = splat_by_key.get((final["run"], scene, final["backend"], final["iteration"]), "")
        best_splats = splat_by_key.get((best["run"], scene, best["backend"], best["iteration"]), "")
        table_rows.append(
            (
                scene,
                int(final["iteration"]),
                f"{float(final['mae']):.4f}",
                final_splats,
                int(best["iteration"]),
                f"{float(best['mae']):.4f}",
                best_splats,
            )
        )

    animations = sorted((run_root / "animations").glob("*.gif"))
    lines = [
        f"# {title}",
        "",
        f"Run root: `{rel(run_root, report_dir)}`",
        "",
        "## Summary",
        "",
        markdown_table(
            table_rows,
            ("scene", "final_iter", "final_mae", "final_splats", "best_iter", "best_mae", "best_splats"),
        ),
        "",
        "## Plots",
        "",
    ]
    for path in plot_paths:
        lines.append(f"![{path.stem}]({rel(path, report_dir)})")
        lines.append("")
    if animations:
        lines.extend(["## Animations", ""])
        for path in animations:
            lines.append(f"- [{path.name}]({rel(path, report_dir)})")
    report_path = report_dir / output_name
    report_path.write_text("\n".join(lines).rstrip() + "\n", encoding="utf-8")
    return report_path


def main() -> None:
    args = parse_args()
    run_root = args.run_root.resolve()
    report_dir = run_root / "report"
    report_dir.mkdir(parents=True, exist_ok=True)
    trajectory = read_rows(run_root / "metrics" / "trajectory.csv")
    splats = read_rows(run_root / "metrics" / "splat_counts.csv")
    if not trajectory:
        raise FileNotFoundError(f"No trajectory rows in {run_root / 'metrics' / 'trajectory.csv'}")
    max_iteration = max(int(row["iteration"]) for row in trajectory)
    label = iteration_label(max_iteration)
    title = args.title or f"EOGS gsplat {label} DSM Trajectory Report"
    output_name = args.output_name or f"EOGS_gsplat_{label}_DSM_Report.md"

    plots = []
    plots.extend(save_mae_plots(report_dir, trajectory))
    if splats:
        plots.extend(save_splat_plots(report_dir, splats))
        mae_vs_splats = save_mae_vs_splats(report_dir, trajectory, splats)
        if mae_vs_splats is not None:
            plots.append(mae_vs_splats)
    report_path = write_report(run_root, report_dir, trajectory, splats, plots, title, output_name)
    print(f"wrote {report_path}")


if __name__ == "__main__":
    main()
