#
# Optional gsplat renderer adapter for EOGS backend comparisons.
#

from __future__ import annotations

import math
import sys
from pathlib import Path
from typing import Optional

import torch

from scene.gaussian_model import GaussianModel
from utils.sh_utils import SH2RGB


def render_gsplat_affine(
    viewpoint_camera,
    pc: GaussianModel,
    bg_color: torch.Tensor,
    gsplat_path: Optional[str] = None,
    collect_projection_diagnostics: bool = False,
    override_color=None,
):
    """
    Render EOGS affine cameras with gsplat for kernel-level comparison.

    The default EOGS training path continues to use diff-gaussian-rasterization.
    This adapter is intentionally opt-in and focuses on matching the vendored
    affine main pass closely enough to study projection/rasterization semantics.
    """
    fully_fused_projection, isect_tiles, isect_offset_encode, rasterize_to_pixels = _import_gsplat(gsplat_path)

    means = pc.get_xyz
    hom_means = torch.cat(
        [means, torch.ones((means.shape[0], 1), dtype=means.dtype, device=means.device)],
        dim=-1,
    )
    altitude = (hom_means @ viewpoint_camera.world_view_transform)[..., 2:3]
    if override_color is None:
        rgb = SH2RGB(pc._features_dc).squeeze(1)
        constant = torch.ones_like(altitude)
        colors = torch.cat([rgb, altitude, constant], dim=-1)
    else:
        colors = override_color

    backgrounds = bg_color.reshape(1, -1).to(dtype=means.dtype, device=means.device)
    viewmats = viewpoint_camera.world_view_transform.T.unsqueeze(0)
    intrinsics = _ortho_intrinsics(viewpoint_camera, means.dtype, means.device)

    radii, means2d, depths, conics, compensations = fully_fused_projection(
        means=means,
        covars=None,
        quats=pc.get_rotation,
        scales=pc.get_scaling,
        viewmats=viewmats,
        Ks=intrinsics,
        width=int(viewpoint_camera.image_width),
        height=int(viewpoint_camera.image_height),
        near_plane=-1e9,
        far_plane=1e9,
        radius_clip=0.0,
        eps2d=0.3,
        packed=False,
        camera_model="ortho",
        opacities=None,
    )

    custom_radii = _diff_style_support_from_conics(conics[0], radii[0]).unsqueeze(0)
    custom_depths = (200.0 - altitude.squeeze(-1)).unsqueeze(0)
    tile_size = 16
    tile_width = math.ceil(int(viewpoint_camera.image_width) / float(tile_size))
    tile_height = math.ceil(int(viewpoint_camera.image_height) / float(tile_size))

    _, isect_ids, flatten_ids = isect_tiles(
        means2d,
        custom_radii,
        custom_depths,
        tile_size,
        tile_width,
        tile_height,
        packed=False,
    )
    n_gaussians = means.shape[0]
    tile_hit_count = torch.zeros((n_gaussians,), dtype=torch.int32, device=means.device)
    if flatten_ids.numel() > 0:
        tile_hit_count = torch.bincount(
            (flatten_ids.reshape(-1) % n_gaussians).to(torch.int64),
            minlength=n_gaussians,
        ).to(torch.int32)

    isect_offsets = isect_offset_encode(isect_ids, 1, tile_width, tile_height).reshape(1, tile_height, tile_width)
    rendered_pkg, rendered_alpha = rasterize_to_pixels(
        means2d,
        conics,
        colors.unsqueeze(0),
        pc.get_opacity.squeeze(-1).unsqueeze(0),
        int(viewpoint_camera.image_width),
        int(viewpoint_camera.image_height),
        tile_size,
        isect_offsets,
        flatten_ids,
        backgrounds=backgrounds,
        packed=False,
    )

    render = rendered_pkg[0].permute(2, 0, 1).contiguous()
    visibility_filter = custom_radii[0, :, 0] > 0
    screenspace_points = torch.zeros_like(means, dtype=means.dtype, device=means.device, requires_grad=True)
    try:
        screenspace_points.retain_grad()
    except Exception:
        pass

    result = {
        "render": render,
        "viewspace_points": screenspace_points,
        "visibility_filter": visibility_filter,
        "radii": custom_radii[0, :, 0],
    }
    if collect_projection_diagnostics:
        result.update(
            {
                "rendered_alpha": rendered_alpha[0],
                "gsplat_projection_radii_xy": radii[0],
                "gsplat_projection_valid": (radii[0, :, 0] > 0) & (radii[0, :, 1] > 0),
                "gsplat_custom_radii_xy": custom_radii[0],
                "gsplat_tile_hit_count": tile_hit_count,
                "gsplat_tile_included": tile_hit_count > 0,
                "gsplat_compensations": compensations[0],
                "gsplat_depths": depths[0],
            }
        )
    return result


def _import_gsplat(gsplat_path: Optional[str]):
    candidates = []
    if gsplat_path:
        candidates.append(Path(gsplat_path).expanduser())

    thirdparty_dir = Path(__file__).resolve().parents[4]
    candidates.append(thirdparty_dir / "gsplat")

    for candidate in candidates:
        if candidate.exists():
            candidate_str = str(candidate)
            if candidate_str not in sys.path:
                sys.path.insert(0, candidate_str)
            break

    try:
        from gsplat.cuda._wrapper import (
            fully_fused_projection,
            isect_offset_encode,
            isect_tiles,
            rasterize_to_pixels,
        )
    except ModuleNotFoundError as exc:
        raise RuntimeError(
            "The EOGS gsplat backend was requested, but gsplat could not be imported. "
            "Install the gsplat Python dependencies or set EOGS_GSPLAT_PATH to a usable checkout."
        ) from exc

    return fully_fused_projection, isect_tiles, isect_offset_encode, rasterize_to_pixels


def _ortho_intrinsics(viewpoint_camera, dtype, device):
    return torch.tensor(
        [
            [viewpoint_camera.image_width / 2, 0, viewpoint_camera.image_width / 2],
            [0, viewpoint_camera.image_height / 2, viewpoint_camera.image_height / 2],
            [0, 0, 1],
        ],
        dtype=dtype,
        device=device,
    ).unsqueeze(0)


def _diff_style_support_from_conics(conics: torch.Tensor, base_radii: torch.Tensor) -> torch.Tensor:
    valid_mask = (base_radii[..., 0] > 0) & (base_radii[..., 1] > 0)

    a = conics[..., 0]
    b = conics[..., 1]
    c = conics[..., 2]
    det_inv = a * c - b * b
    safe_det_inv = torch.where(valid_mask, det_inv, torch.ones_like(det_inv))

    cov_xx = c / safe_det_inv
    cov_xy = -b / safe_det_inv
    cov_yy = a / safe_det_inv
    det = cov_xx * cov_yy - cov_xy * cov_xy
    mid = 0.5 * (cov_xx + cov_yy)
    lambda1 = mid + torch.sqrt(torch.clamp(mid * mid - det, min=0.1))
    radius = torch.ceil(3.0 * torch.sqrt(torch.clamp(lambda1, min=0.0))).to(torch.int32)
    radius = torch.where(valid_mask, radius, torch.zeros_like(radius))
    return torch.stack([radius, radius], dim=-1)
