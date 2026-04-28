#
# Small diagnostics helpers for EOGS experiment runs.
#

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Mapping

import torch


def tensor_summary(tensor: Any) -> dict[str, Any]:
    if tensor is None:
        return {"count": 0}
    if not torch.is_tensor(tensor):
        tensor = torch.as_tensor(tensor)

    detached = tensor.detach()
    flat = detached.reshape(-1)
    summary: dict[str, Any] = {
        "shape": list(detached.shape),
        "dtype": str(detached.dtype),
        "device": str(detached.device),
        "count": int(flat.numel()),
    }
    if flat.numel() == 0:
        return summary

    numeric = flat
    if not torch.is_floating_point(numeric):
        numeric = numeric.to(torch.float32)
    finite = torch.isfinite(numeric)
    summary["finite_count"] = int(finite.sum().item())
    if finite.any():
        values = numeric[finite].float()
        quantiles = torch.quantile(
            values,
            torch.tensor([0.01, 0.1, 0.5, 0.9, 0.99], device=values.device, dtype=values.dtype),
        )
        summary.update(
            {
                "min": float(values.min().item()),
                "q01": float(quantiles[0].item()),
                "q10": float(quantiles[1].item()),
                "q50": float(quantiles[2].item()),
                "q90": float(quantiles[3].item()),
                "q99": float(quantiles[4].item()),
                "max": float(values.max().item()),
                "mean": float(values.mean().item()),
                "std": float(values.std(unbiased=False).item()) if values.numel() > 1 else 0.0,
            }
        )
    return summary


def append_jsonl(path: str | Path, payload: Mapping[str, Any]) -> None:
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(_jsonable(payload), sort_keys=True) + "\n")


def write_json(path: str | Path, payload: Mapping[str, Any]) -> None:
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(_jsonable(payload), indent=2, sort_keys=True) + "\n", encoding="utf-8")


def diagnostics_dir(model_path: str | Path, output_dir: str) -> Path:
    path = Path(model_path) / output_dir
    path.mkdir(parents=True, exist_ok=True)
    return path


def write_loss_schedule_diagnostics(
    diag_dir: str | Path,
    iteration: int,
    loss_schedule: Any,
    loss_values: Mapping[str, Any],
    total_loss: Any,
) -> None:
    total_value = _scalar_value(total_loss)
    photometric_value = _scalar_value(loss_values.get("photometric", 0.0))
    terms = []
    weighted_sum = 0.0

    for term in loss_schedule.terms:
        raw_value = _scalar_value(loss_values.get(term.name, 0.0))
        active = bool(term.active_at(iteration))
        weighted_value = float(term.weight) * raw_value if active else 0.0
        weighted_sum += weighted_value
        terms.append(
            {
                "name": term.name,
                "start_iteration": int(term.start_iteration),
                "weight": float(term.weight),
                "enabled": bool(term.enabled),
                "active": active,
                "raw": raw_value,
                "weighted": weighted_value,
            }
        )

    append_jsonl(
        Path(diag_dir) / "loss_schedule.jsonl",
        {
            "iteration": int(iteration),
            "source": getattr(loss_schedule, "source", None),
            "photometric": photometric_value,
            "weighted_aux_sum": weighted_sum,
            "total": total_value,
            "residual_total_minus_terms": total_value - photometric_value - weighted_sum,
            "terms": terms,
            "raw_losses": {str(name): _scalar_value(value) for name, value in loss_values.items()},
        },
    )


def write_render_diagnostics(
    diag_dir: str | Path,
    iteration: int,
    backend: str,
    render_pkg: Mapping[str, Any],
    accumulated_opacity_render: torch.Tensor,
    gaussians: Any,
    transparent_mask: torch.Tensor,
) -> None:
    visible_mask, radii = _visibility_and_radii(render_pkg, gaussians)
    opacity_logits = gaussians._opacity.detach().reshape(-1)
    opacities = gaussians.get_opacity.detach().reshape(-1)
    transparent_mask = transparent_mask.detach().reshape(-1).bool()

    invisible_mask = ~visible_mask
    positive_radii = radii[radii > 0]
    doomed_visible = transparent_mask & visible_mask
    doomed_invisible = transparent_mask & invisible_mask

    append_jsonl(
        Path(diag_dir) / "render.jsonl",
        {
            "iteration": int(iteration),
            "backend": str(backend),
            "points_preprune": int(opacity_logits.numel()),
            "visible_count": int(visible_mask.sum().item()),
            "invisible_count": int(invisible_mask.sum().item()),
            "transparent_preprune_count": int(transparent_mask.sum().item()),
            "doomed_visible_count": int(doomed_visible.sum().item()),
            "doomed_invisible_count": int(doomed_invisible.sum().item()),
            "radii_positive_le_0_5": _count_le(positive_radii, 0.5),
            "radii_positive_le_1_0": _count_le(positive_radii, 1.0),
            "radii_positive_le_2_0": _count_le(positive_radii, 2.0),
            "opacity_all": tensor_summary(opacities),
            "opacity_visible": tensor_summary(opacities[visible_mask]),
            "opacity_invisible": tensor_summary(opacities[invisible_mask]),
            "opacity_doomed_visible": tensor_summary(opacities[doomed_visible]),
            "opacity_doomed_invisible": tensor_summary(opacities[doomed_invisible]),
            "opacity_logit_all": tensor_summary(opacity_logits),
            "radii_positive": tensor_summary(positive_radii),
            "radii_doomed_visible": tensor_summary(radii[doomed_visible]),
            "accumulated_opacity_image": tensor_summary(accumulated_opacity_render),
        },
    )


def write_prune_boundary_diagnostics(
    diag_dir: str | Path,
    iteration: int,
    backend: str,
    gaussians: Any,
    render_pkg: Mapping[str, Any],
    transparent_mask_preprune: torch.Tensor,
    prune_logit_threshold: float,
    post_prune_count: int,
    topk: int = 2048,
    band: float = 0.05,
) -> None:
    visible_mask, radii = _visibility_and_radii(render_pkg, gaussians)
    opacity_logit = gaussians._opacity.detach().reshape(-1)
    opacity = gaussians.get_opacity.detach().reshape(-1)
    scaling_mean = gaussians.get_scaling.detach().mean(dim=1)
    xyz_z = gaussians.get_xyz.detach()[:, 2]

    doomed_mask = transparent_mask_preprune.detach().reshape(-1).bool()
    threshold_distance = (opacity_logit - float(prune_logit_threshold)).abs()
    near_threshold_mask = threshold_distance <= float(band)
    doomed_visible_mask = doomed_mask & visible_mask
    doomed_near_mask = doomed_mask & near_threshold_mask
    survivor_near_mask = (~doomed_mask) & near_threshold_mask

    nearest_k = min(int(topk), int(threshold_distance.numel()))
    nearest_values, nearest_indices = torch.topk(threshold_distance, k=nearest_k, largest=False)

    append_jsonl(
        Path(diag_dir) / "prune_boundary.jsonl",
        {
            "iteration": int(iteration),
            "backend": str(backend),
            "threshold": float(prune_logit_threshold),
            "band": float(band),
            "topk": int(nearest_k),
            "pre_count": int(opacity_logit.numel()),
            "post_count": int(post_prune_count),
            "doomed_count": int(doomed_mask.sum().item()),
            "visible_count": int(visible_mask.sum().item()),
            "doomed_visible_count": int(doomed_visible_mask.sum().item()),
            "near_threshold_count": int(near_threshold_mask.sum().item()),
            "doomed_near_threshold_count": int(doomed_near_mask.sum().item()),
            "survivor_near_threshold_count": int(survivor_near_mask.sum().item()),
            "threshold_distance_all": tensor_summary(threshold_distance),
            "threshold_distance_nearest_topk": tensor_summary(nearest_values),
            "opacity_logit_all": tensor_summary(opacity_logit),
            "opacity_logit_doomed": tensor_summary(opacity_logit[doomed_mask]),
            "opacity_logit_near_threshold": tensor_summary(opacity_logit[near_threshold_mask]),
            "opacity_logit_doomed_near_threshold": tensor_summary(opacity_logit[doomed_near_mask]),
            "opacity_logit_survivor_near_threshold": tensor_summary(opacity_logit[survivor_near_mask]),
            "opacity_near_threshold": tensor_summary(opacity[near_threshold_mask]),
            "scaling_mean_near_threshold": tensor_summary(scaling_mean[near_threshold_mask]),
            "xyz_z_near_threshold": tensor_summary(xyz_z[near_threshold_mask]),
            "radii_near_threshold_visible": tensor_summary(radii[near_threshold_mask & visible_mask]),
        },
    )

    torch.save(
        {
            "iteration": int(iteration),
            "backend": str(backend),
            "threshold": float(prune_logit_threshold),
            "band": float(band),
            "nearest_indices": nearest_indices.detach().cpu(),
            "nearest_threshold_distance": nearest_values.detach().cpu(),
            "nearest_opacity_logit": opacity_logit[nearest_indices].detach().cpu(),
            "nearest_opacity": opacity[nearest_indices].detach().cpu(),
            "nearest_scaling_mean": scaling_mean[nearest_indices].detach().cpu(),
            "nearest_xyz_z": xyz_z[nearest_indices].detach().cpu(),
            "nearest_visible_mask": visible_mask[nearest_indices].detach().cpu(),
            "nearest_doomed_mask": doomed_mask[nearest_indices].detach().cpu(),
            "near_threshold_mask": near_threshold_mask.detach().cpu(),
            "doomed_mask": doomed_mask.detach().cpu(),
            "visible_mask": visible_mask.detach().cpu(),
            "opacity_logit": opacity_logit.detach().cpu(),
            "opacity": opacity.detach().cpu(),
            "scaling_mean": scaling_mean.detach().cpu(),
            "xyz_z": xyz_z.detach().cpu(),
            "radii": radii.detach().cpu(),
        },
        Path(diag_dir) / f"prune_boundary_iter{int(iteration):06d}.pt",
    )


def write_support_trace_diagnostics(
    diag_dir: str | Path,
    iteration: int,
    backend: str,
    render_pkg: Mapping[str, Any],
    gaussians: Any,
) -> None:
    visible_mask, radii = _visibility_and_radii(render_pkg, gaussians)
    payload = {
        "iteration": int(iteration),
        "backend": str(backend),
        "opacity_logit": gaussians._opacity.detach().reshape(-1).cpu(),
        "opacity": gaussians.get_opacity.detach().reshape(-1).cpu(),
        "visibility_filter": visible_mask.detach().cpu(),
        "radii": radii.detach().cpu(),
    }

    entry: dict[str, Any] = {
        "iteration": int(iteration),
        "backend": str(backend),
        "points": int(gaussians._opacity.numel()),
        "visible_count": int(visible_mask.sum().item()),
        "radii_positive_count": int((radii > 0).sum().item()),
        "radii": tensor_summary(radii[radii > 0]),
    }

    _attach_optional_gsplat_support(entry, payload, render_pkg, gaussians._opacity.numel())

    append_jsonl(Path(diag_dir) / "support_trace.jsonl", entry)
    torch.save(payload, Path(diag_dir) / f"support_trace_iter{int(iteration):06d}.pt")


def _visibility_and_radii(render_pkg: Mapping[str, Any], gaussians: Any) -> tuple[torch.Tensor, torch.Tensor]:
    n_gaussians = int(gaussians._opacity.numel())
    device = gaussians._opacity.device

    visible = render_pkg["visibility_filter"].detach().reshape(-1).bool()
    radii_raw = render_pkg.get("radii")
    if radii_raw is None:
        radii = torch.zeros((n_gaussians,), dtype=torch.float32, device=device)
    else:
        radii = radii_raw.detach().reshape(-1)

    if radii.numel() != n_gaussians and radii.numel() % n_gaussians == 0:
        radii = radii.reshape(-1, n_gaussians).amax(dim=0)
        visible = radii > 0
    elif visible.numel() != n_gaussians and visible.numel() % n_gaussians == 0:
        visible = visible.reshape(-1, n_gaussians).any(dim=0)
        if radii.numel() != n_gaussians:
            radii = torch.zeros((n_gaussians,), dtype=torch.float32, device=device)

    if visible.numel() != n_gaussians:
        raise ValueError(f"visibility_filter has {visible.numel()} entries for {n_gaussians} Gaussians")
    if radii.numel() != n_gaussians:
        raise ValueError(f"radii has {radii.numel()} entries for {n_gaussians} Gaussians")
    return visible, radii


def _attach_optional_gsplat_support(
    entry: dict[str, Any],
    payload: dict[str, Any],
    render_pkg: Mapping[str, Any],
    n_gaussians: int,
) -> None:
    projection_valid = render_pkg.get("gsplat_projection_valid")
    projection_radii_xy = render_pkg.get("gsplat_projection_radii_xy")
    custom_radii_xy = render_pkg.get("gsplat_custom_radii_xy")
    tile_hit_count = render_pkg.get("gsplat_tile_hit_count")
    tile_included = render_pkg.get("gsplat_tile_included")

    if projection_valid is not None:
        projection_valid = projection_valid.detach().reshape(-1).bool()
        payload["gsplat_projection_valid"] = projection_valid.cpu()
        entry["gsplat_projection_valid_count"] = int(projection_valid.sum().item())
    if projection_radii_xy is not None:
        projection_radii_xy = projection_radii_xy.detach().reshape(n_gaussians, -1)
        payload["gsplat_projection_radii_xy"] = projection_radii_xy.cpu()
        entry["gsplat_projection_radii_x_positive_count"] = int((projection_radii_xy[:, 0] > 0).sum().item())
        entry["gsplat_projection_radii_y_positive_count"] = int((projection_radii_xy[:, 1] > 0).sum().item())
    if custom_radii_xy is not None:
        custom_radii_xy = custom_radii_xy.detach().reshape(n_gaussians, -1)
        payload["gsplat_custom_radii_xy"] = custom_radii_xy.cpu()
        entry["gsplat_custom_radii_positive_count"] = int((custom_radii_xy[:, 0] > 0).sum().item())
    if tile_hit_count is not None:
        tile_hit_count = tile_hit_count.detach().reshape(-1)
        payload["gsplat_tile_hit_count"] = tile_hit_count.cpu()
        entry["gsplat_tile_included_count"] = int((tile_hit_count > 0).sum().item())
        entry["gsplat_tile_hit_count"] = tensor_summary(tile_hit_count[tile_hit_count > 0])
    if tile_included is not None:
        payload["gsplat_tile_included"] = tile_included.detach().reshape(-1).bool().cpu()


def _count_le(tensor: torch.Tensor, value: float) -> int:
    if tensor.numel() == 0:
        return 0
    return int((tensor <= value).sum().item())


def _scalar_value(value: Any) -> float:
    if value is None:
        return 0.0
    if torch.is_tensor(value):
        if value.numel() == 0:
            return 0.0
        return float(value.detach().mean().item())
    return float(value)


def _jsonable(value: Any) -> Any:
    if torch.is_tensor(value):
        if value.numel() == 1:
            return value.detach().cpu().item()
        return value.detach().cpu().tolist()
    if isinstance(value, Mapping):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [_jsonable(item) for item in value]
    return value
