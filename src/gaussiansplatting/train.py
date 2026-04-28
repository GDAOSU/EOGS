#
# Copyright (C) 2023, Inria
# GRAPHDECO research group, https://team.inria.fr/graphdeco
# All rights reserved.
#
# This software is free for non-commercial, research and evaluation use 
# under the terms of the LICENSE.md file.
#
# For inquiries contact  george.drettakis@inria.fr
#

import os
import torch
from random import randint
from utils.loss_utils import l1_loss, ssim
from gaussian_renderer import render
import sys
from scene import Scene, GaussianModel
from utils.general_utils import safe_state
import uuid
from tqdm import tqdm
from utils.image_utils import psnr
from utils.sh_utils import SH2RGB, RGB2SH
from argparse import ArgumentParser, Namespace
from arguments import ModelParams, PipelineParams, OptimizationParams
from experiment import ExperimentConfig, ShadowSemantics, set_active_camera_semantics
from experiment.diagnostics import (
    diagnostics_dir,
    write_loss_schedule_diagnostics,
    write_prune_boundary_diagnostics,
    write_render_diagnostics,
    write_support_trace_diagnostics,
)
import iio
try:
    from torch.utils.tensorboard import SummaryWriter
    TENSORBOARD_FOUND = True
except ImportError:
    TENSORBOARD_FOUND = False
from scene.cameras import AffineCamera

def render_resample_virtual_camera(
    virtual_camera,
    cam2virt,
    rendered_uva,
    gaussians,
    pipe,
    background,
    actual_camera=None,
    return_extra=False,
    sampled_depth_basis="altitude",
    max_altitude=None,
):
    '''
    INPUTS:
        - virtual_camera: the camera from which we render the scene
        - cam2virt: the transformation matrix from the actual camera to the virtual camera (UVA->UVA)
        - rendered_uva: the UVA meshgrid (H,W,3) of the rendered image from the actual camera
        - gaussians, pipe, background: the usual suspects
    OUTPUTS:
        - virtual_rgb_sample: the RGB image of the virtual camera resampled to the actual camera
        - virtual_altitude_sample: the altitude image of the virtual camera resampled to the actual camera
        - virtual_uv: the UVA coordinates where the virtual image was sampled
    '''
    # Step 1. Render the scene from the virtual camera pov
    # the virtual_render_pkg is now a (H,W,3+1) tensor with channels RGB+altitude
    virtual_render_state = render(virtual_camera, gaussians, pipe, background)
    virtual_render_pkg, _, _, _ = _resolve_render_outputs(virtual_render_state)
    if sampled_depth_basis == "invert_z":
        if max_altitude is None:
            raise ValueError("max_altitude is required for sampled_depth_basis='invert_z'")
        virtual_render_pkg = virtual_render_pkg.clone()
        virtual_render_pkg[3] = max_altitude - virtual_render_pkg[3]
    elif sampled_depth_basis != "altitude":
        raise ValueError(f"Unsupported sampled_depth_basis '{sampled_depth_basis}'")

    # Step 2. Use the coordinate transformation to reproject the actual image to the virtual image
    if cam2virt is not None:
        virtual_uv = torch.einsum('...ij,...j->...i', cam2virt, rendered_uva)[...,:2]
    else:
        if actual_camera is None:
            raise ValueError("actual_camera is required when cam2virt is None")
        dst_chart = getattr(actual_camera, "chart_affine", actual_camera.world_view_transform)
        src_chart = getattr(virtual_camera, "chart_affine", virtual_camera.world_view_transform)
        rendered_uva1 = torch.cat([rendered_uva, torch.ones_like(rendered_uva[..., :1])], dim=-1)
        projected = rendered_uva1 @ torch.linalg.inv(dst_chart) @ src_chart
        virtual_uv = projected[..., :2]

    # Step 3. Sample the virtual image at the reprojected coordinates
    virtual_render_pkg_sample = torch.nn.functional.grid_sample(
        virtual_render_pkg.unsqueeze(0),
        virtual_uv.unsqueeze(0),
        align_corners=True,
    ).squeeze(0) # (H,W,3+1)

    virtual_rgb_sample = virtual_render_pkg_sample[:3]
    virtual_altitude_sample = virtual_render_pkg_sample[3]

    virtual_altitude_sample[(virtual_uv.abs() > 1).any(-1)] = -100
    if return_extra:
        return virtual_rgb_sample, virtual_altitude_sample, virtual_uv, virtual_render_pkg
    return virtual_rgb_sample, virtual_altitude_sample, virtual_uv


def _resolve_render_outputs(render_output):
    if isinstance(render_output, dict):
        render_tensor = render_output["render"]
        raw_render = render_output.get("rgb")
        altitude_render = render_output.get("depth")
        accumulated_opacity_render = render_output.get("accumulated_opacity")
    else:
        render_tensor = render_output
        raw_render = None
        altitude_render = None
        accumulated_opacity_render = None

    if raw_render is None:
        raw_render = render_tensor[:3]
    if altitude_render is None:
        altitude_render = render_tensor[3]
    if accumulated_opacity_render is None and render_tensor.shape[0] > 4:
        accumulated_opacity_render = render_tensor[4]

    return render_tensor, raw_render, altitude_render, accumulated_opacity_render


@torch.no_grad()
def render_all_views(cameras, gaussians, pipe, bg=None, override_color=None):
    if bg is None:
        bg = torch.rand((5), device="cuda")

    out = []

    for viewpoint_cam in cameras:
        bg[3] = viewpoint_cam.altitude_bounds[0].item()
        bg[4] = 0.0
        render_pkg = render(viewpoint_cam, gaussians, pipe, bg, override_color=override_color)
        _, raw_render, altitude_render, _ = _resolve_render_outputs(render_pkg)
        rendered_uva = viewpoint_cam.build_rendered_uva_for_reprojection(altitude_render)

        sun_camera, camera_to_sun = viewpoint_cam.get_sun_camera()
        _, sun_altitude_sample, _ = render_resample_virtual_camera(
            virtual_camera=sun_camera,
            cam2virt=camera_to_sun,
            rendered_uva=rendered_uva,
            gaussians=gaussians,
            pipe=pipe,
            background=bg,
            actual_camera=viewpoint_cam,
        )
        sun_altitude_diff = altitude_render - sun_altitude_sample

        output = viewpoint_cam.render_pipeline(
            raw_render = raw_render,
            sun_altitude_diff = sun_altitude_diff,
        )

        out.append({
            'image_name': viewpoint_cam.image_name,
            'shadow': output["shadowmap"],
            'raw_render': raw_render,
            'cc': output["cc"],
            'render': output["final"],
            'projxyz': viewpoint_cam.ECEF_to_UVA(gaussians.get_xyz)[:,:2],
            'altitude_render': altitude_render,
        })

    return out

def training(
    dataset,
    opt,
    pipe,
    testing_iterations,
    saving_iterations,
    checkpoint_iterations,
    checkpoint,
    debug_from,
    experiment_config=None,
):
    experiment_config = experiment_config or ExperimentConfig.from_env()
    experiment_config.apply_loss_schedule_overrides(opt)
    pipe.experiment_config = experiment_config
    pipe.render_backend = experiment_config.render.backend.value
    pipe.gsplat_path = experiment_config.render.gsplat_path
    pipe.collect_projection_diagnostics = experiment_config.render.collect_projection_diagnostics
    set_active_camera_semantics(experiment_config.camera)

    first_iter = 0
    tb_writer = prepare_output_and_logger(dataset)
    experiment_config = experiment_config.with_loss_schedule_from(opt)
    experiment_config.write_json(os.path.join(dataset.model_path, "experiment_config.json"))
    print(
        "EOGS experiment: "
        f"render={experiment_config.render.backend.value}, "
        f"camera={experiment_config.camera.mode.value}, "
        f"shadow={experiment_config.camera.shadow.value}, "
        f"prune_logit_threshold={experiment_config.pruning.logit_threshold}, "
        f"diagnostics={'on' if experiment_config.diagnostics.enabled else 'off'}"
    )
    gaussians = GaussianModel(dataset.sh_degree)
    scene = Scene(dataset, gaussians)
    gaussians.training_setup(opt)
    if checkpoint:
        (model_params, first_iter) = torch.load(checkpoint)
        gaussians.restore(model_params, opt)

    bg_color = [1, 1, 1, 1] if dataset.white_background else [0, 0, 0, 0]
    background = torch.tensor(bg_color, dtype=torch.float32, device="cuda")

    iter_start = torch.cuda.Event(enable_timing = True)
    iter_end = torch.cuda.Event(enable_timing = True)

    viewpoint_stack = None
    ema_loss_for_log = 0.0
    ema_Lphotometric_for_log = 0.0
    progress_bar = tqdm(range(first_iter, opt.iterations), desc="Training progress", ncols=80)
    first_iter += 1

    color_correction_optimizer = torch.optim.Adam(
        [{'params': s.parameters()} for s in scene.getTrainCameras()],
        lr=1e-2
    )

    init_number_of_gaussians = len(gaussians._xyz)

    for iteration in range(first_iter, opt.iterations + 1):        

        iter_start.record()

        # Every 1000 its we increase the levels of SH up to a maximum degree
        if iteration % 1000 == 0:
            gaussians.oneupSHdegree()

        # Pick a random Camera
        if not viewpoint_stack:
            viewpoint_stack = scene.getTrainCameras().copy()
        viewpoint_cam : AffineCamera = viewpoint_stack.pop(randint(0, len(viewpoint_stack)-1))

        # Render
        if (iteration - 1) == debug_from:
            pipe.debug = True

        bg = torch.rand((5), device="cuda") if opt.random_background else background
        bg[3] = viewpoint_cam.altitude_bounds[0].item()
        bg[4] = 0.0

        render_pkg = render(viewpoint_cam, gaussians, pipe, bg)
        _, raw_render, altitude_render, accumulated_opacity_render = _resolve_render_outputs(render_pkg)

        rendered_uva = viewpoint_cam.build_rendered_uva_for_reprojection(altitude_render)

        # Initialize all extra losses to zero
        L_opacity = 0
        L_sun_altitude_resample = 0
        L_sun_rgb_resample = 0
        L_new_altitude_resample = 0
        L_new_rgb_resample = 0
        L_TV_altitude = 0
        L_erank = 0
        L_nll = 0
        L_translucentshadows = 0
        sun_altitude_diff = None
        L_accumulated_opacity = 0

        if iteration > opt.iterstart_L_accumulated_opacity:
            L_accumulated_opacity = (1.0 - accumulated_opacity_render).mean()

        # Sun camera rendering and losses
        if iteration > opt.iterstart_shadowmapping:
            shadow_semantics = experiment_config.camera.shadow
            if shadow_semantics == ShadowSemantics.VENDORED:
                sun_camera, camera_to_sun = viewpoint_cam.get_sun_camera()
                sun_rgb_sample, sun_altitude_sample, sun_uv = render_resample_virtual_camera(
                    virtual_camera=sun_camera,
                    cam2virt=camera_to_sun,
                    rendered_uva=rendered_uva,
                    gaussians=gaussians,
                    pipe=pipe,
                    background=bg,
                    actual_camera=viewpoint_cam,
                )
            elif shadow_semantics == ShadowSemantics.ROUNDTRIP_GUARD:
                sun_camera, camera_to_sun = viewpoint_cam.get_sun_camera()
                max_altitude = viewpoint_cam.altitude_bounds[1]
                guarded_altitude_render = max_altitude - (max_altitude - altitude_render)
                guarded_rendered_uva = viewpoint_cam.build_rendered_uva_for_reprojection(guarded_altitude_render)
                sun_rgb_sample, sun_altitude_sample, sun_uv = render_resample_virtual_camera(
                    virtual_camera=sun_camera,
                    cam2virt=camera_to_sun,
                    rendered_uva=guarded_rendered_uva,
                    gaussians=gaussians,
                    pipe=pipe,
                    background=bg,
                    actual_camera=viewpoint_cam,
                )
            elif shadow_semantics == ShadowSemantics.INVERTZ_BASIS_ONLY:
                sun_camera, camera_to_sun = viewpoint_cam.get_sun_camera()
                max_altitude = viewpoint_cam.altitude_bounds[1]
                shadow_rendered_uva = viewpoint_cam.build_shadow_rendered_uva_for_reprojection(altitude_render)
                sun_rgb_sample, sun_depth_sample, sun_uv = render_resample_virtual_camera(
                    virtual_camera=sun_camera,
                    cam2virt=camera_to_sun,
                    rendered_uva=shadow_rendered_uva,
                    gaussians=gaussians,
                    pipe=pipe,
                    background=bg,
                    actual_camera=viewpoint_cam,
                    sampled_depth_basis="invert_z",
                    max_altitude=max_altitude,
                )
                sun_altitude_sample = max_altitude - sun_depth_sample
            elif shadow_semantics == ShadowSemantics.SATSPLAT_INVERT_Z:
                shadow_main_camera = viewpoint_cam.get_shadow_main_camera()
                shadow_rendered_uva = viewpoint_cam.build_shadow_rendered_uva_for_reprojection(altitude_render)
                shadow_sun_camera = viewpoint_cam.get_shadow_sun_camera()
                sun_rgb_sample, sun_depth_sample, sun_uv = render_resample_virtual_camera(
                    virtual_camera=shadow_sun_camera,
                    cam2virt=None,
                    rendered_uva=shadow_rendered_uva,
                    gaussians=gaussians,
                    pipe=pipe,
                    background=bg,
                    actual_camera=shadow_main_camera,
                )
                sun_altitude_sample = viewpoint_cam.altitude_bounds[1] - sun_depth_sample
            else:
                raise ValueError(f"Unsupported shadow semantics '{shadow_semantics}'")
            sun_altitude_diff = altitude_render - sun_altitude_sample
            if iteration > opt.iterstart_L_sun_resample:
                sun_rgb_diff_map = raw_render - sun_rgb_sample
                sun_visibility_map = (sun_altitude_diff > -1e-2) * (sun_uv.abs() < 1).all(-1)
                sun_visibility_map = sun_visibility_map.detach()
                if sun_visibility_map.any():
                    L_sun_altitude_resample = (sun_altitude_diff.abs() * sun_visibility_map).sum() / (sun_visibility_map.sum())
                    L_sun_rgb_resample = (sun_rgb_diff_map.abs() * sun_visibility_map).sum() / (sun_visibility_map.sum())

        # Random camera rendering and losses
        if iteration > opt.iterstart_L_new_resample:
            new_camera, camera_to_new = viewpoint_cam.sample_random_camera(opt.virtual_camera_extent)
            new_rgb_sample, new_altitude_sample, new_uv = render_resample_virtual_camera(
                virtual_camera=new_camera,
                cam2virt=camera_to_new,
                rendered_uva=rendered_uva,
                gaussians=gaussians,
                pipe=pipe,
                background=bg,
                actual_camera=viewpoint_cam,
            )
            new_altitude_diff = altitude_render - new_altitude_sample
            new_rgb_diff_map = raw_render - new_rgb_sample
            new_occlusion_map = (new_altitude_diff.abs() < 0.30) * (new_uv.abs() < 1).all(-1)
            new_occlusion_map = new_occlusion_map.detach()
            if new_occlusion_map.any():
                L_new_altitude_resample = (new_altitude_diff.abs() * new_occlusion_map).sum() / (new_occlusion_map.sum())
                L_new_rgb_resample = (new_rgb_diff_map.abs() * new_occlusion_map).sum() / (new_occlusion_map.sum())

        # TV computation
        if iteration > opt.iterstart_L_TV_altitude:
            diff1 = altitude_render[..., 1:, :] - altitude_render[..., :-1, :]
            diff2 = altitude_render[..., :, 1:] - altitude_render[..., :, :-1]
            L_TV_altitude = 0.5*(diff1.abs().mean() + diff2.abs().mean())

        # Opacity loss
        if iteration > opt.iterstart_L_opacity:
            opacity = gaussians.get_opacity.squeeze()
            L_opacity = opacity.sum() / init_number_of_gaussians

        if iteration > opt.iterstart_L_erank:
            s2 = gaussians.get_scaling.square()+1e-5
            S = s2.sum(dim=1, keepdim=True)
            q = s2 / S
            erankm1 = torch.expm1(-(q * torch.log(q + 1e-6)).sum(dim=1))
            L_erank = (torch.log(erankm1+1e-5).mul(-1).clip(min=0.0)+s2.amin(1).sqrt()).mean()

        output = viewpoint_cam.render_pipeline(
            raw_render = raw_render,
            sun_altitude_diff = sun_altitude_diff,
        )
        # image = output["final"]
        image = output["shaded"]

        if output['shadowmap'] is not None:
            shadowmap = output['shadowmap']
            a = shadowmap
            b = shadowmap.clip(0.05, 0.95)
            L_translucentshadows = -(a * torch.log2(b) + (1-a) * torch.log2(1-b)).mean()
            # L_translucentshadows = (shadowmap*(1-shadowmap)).mean()

        # Loss
        gt_image = viewpoint_cam.original_image.cuda()
        Ll1 = l1_loss(image, gt_image)
        # Ll1rel = (image - gt_image).abs() / (gt_image.abs() + 1/255)
        # Ll1rel = Ll1rel.mean()
        Lphotometric = (1.0 - opt.lambda_dssim) * Ll1 + opt.lambda_dssim * (1.0 - ssim(image, gt_image))
        L_altitude_reference = (altitude_render - viewpoint_cam.reference_altitude).abs().mean()
        if iteration > args.iterstart_L_nll:
            betaprime = (viewpoint_cam.transient_mask.clip(0,1)+0.05).square()
            L_nll = torch.nn.functional.gaussian_nll_loss(
                input= image,
                target= gt_image,
                var = betaprime.unsqueeze(0).repeat(3,1,1),
            )
        loss = (
            Lphotometric
            # + L_altitude_reference
            + opt.w_L_opacity * L_opacity
            + opt.w_L_sun_altitude_resample * L_sun_altitude_resample
            + opt.w_L_sun_rgb_resample * L_sun_rgb_resample
            + opt.w_L_new_altitude_resample * L_new_altitude_resample
            + opt.w_L_new_rgb_resample * L_new_rgb_resample
            + opt.w_L_TV_altitude * L_TV_altitude
            + opt.w_L_erank * L_erank
            + opt.w_L_nll * L_nll
            + opt.w_L_translucentshadows * L_translucentshadows
            + opt.w_L_accumulated_opacity * L_accumulated_opacity
        )
        loss_values_for_diag = {
            "photometric": Lphotometric,
            "l1": Ll1,
            "altitude_reference": L_altitude_reference,
            "opacity": L_opacity,
            "sun_altitude_resample": L_sun_altitude_resample,
            "sun_rgb_resample": L_sun_rgb_resample,
            "new_altitude_resample": L_new_altitude_resample,
            "new_rgb_resample": L_new_rgb_resample,
            "TV_altitude": L_TV_altitude,
            "erank": L_erank,
            "nll": L_nll,
            "translucent_shadows": L_translucentshadows,
            "accumulated_opacity": L_accumulated_opacity,
        }
        # # Add a high constrast loss
        # inverse_constrast = 0.045
        # inverse_brightness = 0.045
        # gt_image_high_contrast = -inverse_constrast + gt_image.clip(0,1) * (2*inverse_constrast+inverse_brightness)
        # image_high_contrast = -inverse_constrast + image.clip(0,1) * (2*inverse_constrast+inverse_brightness)
        # loss = loss + l1_loss(image_high_contrast, gt_image_high_contrast)
        loss = loss.mean()
        loss.backward()

        iter_end.record()

        with torch.no_grad():
            # Progress bar
            ema_loss_for_log = 0.4 * loss.item() + 0.6 * ema_loss_for_log
            ema_Lphotometric_for_log = 0.4 * Lphotometric.item() + 0.6 * ema_Lphotometric_for_log
            if iteration % 10 == 0:
                progress_bar.set_postfix({
                    "Loss": f"{ema_loss_for_log:.{7}f}",
                    "Lphotometric": f"{ema_Lphotometric_for_log:.{7}f}",
                })
                progress_bar.update(10)
            if iteration == opt.iterations:
                progress_bar.close()

            # Logging
            if tb_writer:
                tb_writer.add_scalar('number of gaussians', len(gaussians._xyz), iteration)
                tb_writer.add_scalar('Lphotometric', Lphotometric, iteration)
                tb_writer.add_scalar('LNLL', L_nll, iteration)
                tb_writer.add_scalar('Ll1', Ll1, iteration)
                tb_writer.add_scalar('TotalLoss', loss, iteration)
                tb_writer.add_scalar('Lopacity', L_opacity, iteration) 
                tb_writer.add_scalar('meanopacity', opacity.mean().item(), iteration) 
                tb_writer.add_scalar('L_sun_altitude_resample', L_sun_altitude_resample, iteration) 
                tb_writer.add_scalar('L_sun_rgb_resample', L_sun_rgb_resample, iteration) 
                tb_writer.add_scalar('L_new_altitude_resample', L_new_altitude_resample, iteration) 
                tb_writer.add_scalar('L_new_rgb_resample', L_new_rgb_resample, iteration) 
                tb_writer.add_scalar('L_TV_altitude', L_TV_altitude, iteration) 
                tb_writer.add_scalar('L_altitude_reference', L_altitude_reference, iteration)
                tb_writer.add_scalar('L_erank', L_erank, iteration)

            if experiment_config.diagnostics.should_record(iteration):
                diag_dir = diagnostics_dir(scene.model_path, experiment_config.diagnostics.output_dir)
                if experiment_config.diagnostics.loss_schedule:
                    write_loss_schedule_diagnostics(
                        diag_dir=diag_dir,
                        iteration=iteration,
                        loss_schedule=experiment_config.loss_schedule,
                        loss_values=loss_values_for_diag,
                        total_loss=loss,
                    )

            # Color normalization before saving for the last time
            if iteration == opt.iterations:
                view = None
                for c in scene.getTrainCameras():
                    if c.is_reference_camera:
                        view = c
                        break 
                assert view is not None

                A1 = view.color_correction.weight.squeeze()
                b1 = view.color_correction.bias.squeeze()
                A1inv = torch.linalg.inv(A1.double()).float()

                rgb_colors = SH2RGB(gaussians._features_dc)
                normalized_rgb_colors = torch.einsum('ij,...j->...i', A1, rgb_colors) + b1
                gaussians._features_dc = RGB2SH(normalized_rgb_colors)

                for c in scene.getTrainCameras():
                    Ai = c.color_correction.weight.squeeze()
                    bi = c.color_correction.bias.squeeze()
                    AiA1inv = Ai @ A1inv
                    AiAiinvb1 = Ai @ A1inv @ b1
                    c.color_correction.weight.data = AiA1inv.reshape(3,3,1,1)
                    c.color_correction.bias.data = -AiAiinvb1 + bi

                print('done global cc alignment')

            # Saving
            if (iteration in saving_iterations):
                print("\n[ITER {}] Saving Gaussians".format(iteration))
                scene.save(iteration)
                # Now save also the color correction
                color_correction_path = os.path.join(scene.model_path, "color_correction/iteration_{}".format(iteration))
                os.makedirs(color_correction_path, exist_ok=True)
                torch.save(
                    [{
                        'image_name': c.image_name,
                        'state_dict': c.state_dict(),
                    }
                    for c in scene.getTrainCameras()],
                    os.path.join(color_correction_path, "color_correction.pth")
                )
                # Save the optimizer state
                optimizer_path = os.path.join(scene.model_path, "optimizer/iteration_{}".format(iteration))
                os.makedirs(optimizer_path, exist_ok=True)
                torch.save(
                    {
                        'gaussians': gaussians.optimizer.state_dict(),
                        'color_correction': color_correction_optimizer.state_dict(),
                    },
                    os.path.join(optimizer_path, "optimizer.pth")
                )

            # Optimizer step
            if iteration < opt.iterations:
                # Recale the gradients of xyz with respect to the altitude
                # grad = gaussians.get_xyz.grad
                # grad_uva = grad @ viewpoint_cam.affine[:3,:3]
                # grad_uva[...,2] = grad_uva[...,2] * 30.0
                # grad = grad_uva @ torch.linalg.inv(viewpoint_cam.affine[:3,:3])
                gaussians.optimizer.step()
                color_correction_optimizer.step()
                gaussians.update_learning_rate(iteration)
                # if iteration % 5 == 0 and iteration < 1000:
                #     grad_norm = gaussians._opacity.grad.clone().detach().norm(dim=1)
                #     z = gaussians._xyz[...,2].clone().detach()
                #     os.makedirs(os.path.join(scene.model_path, "grad_norm"), exist_ok=True)
                #     torch.save(
                #         (z.detach().cpu(), grad_norm.detach().cpu()),
                #         os.path.join(scene.model_path, "grad_norm", f"grad_norm_{iteration:05}.pth")
                #     )
                gaussians.optimizer.zero_grad(set_to_none = True)
                color_correction_optimizer.zero_grad(set_to_none = True)
            
            # Pruining
            transparent_mask = gaussians._opacity.squeeze() < experiment_config.pruning.logit_threshold
            transparent_count_preprune = int(transparent_mask.sum().item())
            prune_enabled_now = experiment_config.pruning.active_at(iteration)
            post_prune_count = (
                int(gaussians._xyz.shape[0]) - transparent_count_preprune
                if transparent_mask.any() and prune_enabled_now
                else int(gaussians._xyz.shape[0])
            )
            if experiment_config.diagnostics.should_record(iteration):
                diag_dir = diagnostics_dir(scene.model_path, experiment_config.diagnostics.output_dir)
                if experiment_config.diagnostics.render:
                    write_render_diagnostics(
                        diag_dir=diag_dir,
                        iteration=iteration,
                        backend=experiment_config.render.backend.value,
                        render_pkg=render_pkg,
                        accumulated_opacity_render=accumulated_opacity_render,
                        gaussians=gaussians,
                        transparent_mask=transparent_mask,
                    )
                if experiment_config.diagnostics.support_trace:
                    write_support_trace_diagnostics(
                        diag_dir=diag_dir,
                        iteration=iteration,
                        backend=experiment_config.render.backend.value,
                        render_pkg=render_pkg,
                        gaussians=gaussians,
                    )
                if experiment_config.diagnostics.prune_boundary:
                    write_prune_boundary_diagnostics(
                        diag_dir=diag_dir,
                        iteration=iteration,
                        backend=experiment_config.render.backend.value,
                        gaussians=gaussians,
                        render_pkg=render_pkg,
                        transparent_mask_preprune=transparent_mask,
                        prune_logit_threshold=experiment_config.pruning.logit_threshold,
                        post_prune_count=post_prune_count,
                        topk=experiment_config.diagnostics.tensor_topk,
                        band=experiment_config.diagnostics.threshold_band,
                    )
            if transparent_mask.any() and prune_enabled_now:
                gaussians.prune_points(transparent_mask)

            if iteration == opt.color_reset_iterations:
                to_reset = torch.full((gaussians._xyz.size(0),), False, device="cuda", dtype=bool)
                myoutput = render_all_views(scene.getTrainCameras(), gaussians, pipe)
                for myoutputview in myoutput:
                    shadowmap = myoutputview["shadow"]
                    pts = myoutputview["projxyz"]
                    to_reset_iter = 1-torch.max_pool2d(1-shadowmap[None,None], 5, stride=1, padding=2).squeeze()
                    to_reset_iter = torch.nn.functional.grid_sample(
                        to_reset_iter[None,None],
                        pts[None,None],
                        mode='bilinear',
                        align_corners=True,
                        padding_mode='zeros',
                    ).squeeze() < 0.5
                    to_reset = to_reset | to_reset_iter

                with torch.no_grad():
                    # gaussians._opacity[to_reset] = gaussians.opacity_activation(gaussians._opacity[to_reset])
                    # gaussians._opacity[to_reset] = gaussians._opacity[to_reset]*0.05 + 0.01
                    # gaussians._opacity[to_reset] = gaussians.inverse_opacity_activation(gaussians._opacity[to_reset])
                    
                    gaussians._opacity[to_reset] = gaussians.inverse_opacity_activation(0.005 * torch.ones_like(gaussians._opacity[to_reset]))
                    gaussians._features_dc[to_reset] = RGB2SH(torch.full_like(gaussians._features_dc[to_reset], 1.1))
                    gaussians._scaling[to_reset] = gaussians.scaling_inverse_activation((1.0/400) * torch.ones_like(gaussians._scaling[to_reset])) # TODO: the scaling should be reset using kNN
                    # gaussians._rotation[to_reset] = torch.tensor([1.0,0.0,0.0,0.0], device="cuda").repeat(to_reset.sum(),1)
                    # gaussians._xyz[to_reset] = torch.randn_like(gaussians._xyz[to_reset]) * 2.0 + gaussians._xyz[to_reset]

                    for param in [
                        gaussians._opacity,
                        gaussians._features_dc,
                        gaussians._scaling,
                        # gaussians._rotation,
                        # gaussians._xyz,
                    ]:
                        mask = to_reset.squeeze().clone()
                        while len(mask.shape) < len(param.shape):
                            mask = mask.unsqueeze(-1)
                        gaussians.optimizer.state[param]['exp_avg'].masked_fill_(mask, 0.0)
                        gaussians.optimizer.state[param]['exp_avg_sq'].masked_fill_(mask, 0.0)

            if iteration in testing_iterations:
                test_background = torch.tensor([1.0, 0.0, 1.0, -100.0], dtype=torch.float32, device="cuda")
                # test_background[3] = viewpoint_cam.altitude_bounds[0].item()
                nardir_cam = [c for c in scene.getTestCameras() if 'Nadir' in c.image_name]
                out = render_all_views(nardir_cam, gaussians, pipe, bg=test_background)
                altitude_render = out[0]["altitude_render"] # (H,W)
                altitude_render = torch.where(
                    altitude_render < viewpoint_cam.altitude_bounds[0].item(),
                    torch.nan,
                    altitude_render,
                )
                altitude_render = torch.where(
                    altitude_render > viewpoint_cam.altitude_bounds[1].item(),
                    torch.nan,
                    altitude_render,
                )
                os.makedirs(os.path.join(scene.model_path, "altitude_records"), exist_ok=True)
                iio.write(
                    os.path.join(scene.model_path, "altitude_records", f"altitude_render_{iteration:05}.iio"),
                    altitude_render.detach().cpu().numpy(),
                )

            if (iteration in checkpoint_iterations):
                print("\n[ITER {}] Saving Checkpoint".format(iteration))
                torch.save((gaussians.capture(), iteration), scene.model_path + "/chkpnt" + str(iteration) + ".pth")

def prepare_output_and_logger(args):    
    if not args.model_path:
        if os.getenv('OAR_JOB_ID'):
            unique_str=os.getenv('OAR_JOB_ID')
        else:
            unique_str = str(uuid.uuid4())
        args.model_path = os.path.join("./output/", unique_str[0:10])
        
    # Set up output folder
    print("Output folder: {}".format(args.model_path))
    os.makedirs(args.model_path, exist_ok = True)
    with open(os.path.join(args.model_path, "cfg_args"), 'w') as cfg_log_f:
        cfg_log_f.write(str(Namespace(**vars(args))))

    # Create Tensorboard writer
    tb_writer = None
    if TENSORBOARD_FOUND:
        tb_writer = SummaryWriter(args.model_path)
    else:
        print("Tensorboard not available: not logging progress")
    return tb_writer

def training_report(tb_writer, iteration, Ll1, loss, l1_loss, elapsed, testing_iterations, scene : Scene, renderFunc, renderArgs):
    if tb_writer:
        tb_writer.add_scalar('train_loss_patches/l1_loss', Ll1.item(), iteration)
        tb_writer.add_scalar('train_loss_patches/total_loss', loss.item(), iteration)
        tb_writer.add_scalar('iter_time', elapsed, iteration)

    # Report test and samples of training set
    if iteration in testing_iterations:
        torch.cuda.empty_cache()
        validation_configs = ({'name': 'test', 'cameras' : scene.getTestCameras()}, 
                              {'name': 'train', 'cameras' : [scene.getTrainCameras()[idx % len(scene.getTrainCameras())] for idx in range(5, 30, 5)]})

        for config in validation_configs:
            if config['cameras'] and len(config['cameras']) > 0:
                l1_test = 0.0
                psnr_test = 0.0
                for idx, viewpoint in enumerate(config['cameras']):
                    image = torch.clamp(renderFunc(viewpoint, scene.gaussians, *renderArgs)["render"], 0.0, 1.0)
                    gt_image = torch.clamp(viewpoint.original_image.to("cuda"), 0.0, 1.0)
                    if tb_writer and (idx < 5):
                        tb_writer.add_images(config['name'] + "_view_{}/render".format(viewpoint.image_name), image[None], global_step=iteration)
                        if iteration == testing_iterations[0]:
                            tb_writer.add_images(config['name'] + "_view_{}/ground_truth".format(viewpoint.image_name), gt_image[None], global_step=iteration)
                    l1_test += l1_loss(image, gt_image).mean().double()
                    psnr_test += psnr(image, gt_image).mean().double()
                psnr_test /= len(config['cameras'])
                l1_test /= len(config['cameras'])          
                print("\n[ITER {}] Evaluating {}: L1 {} PSNR {}".format(iteration, config['name'], l1_test, psnr_test))
                if tb_writer:
                    tb_writer.add_scalar(config['name'] + '/loss_viewpoint - l1_loss', l1_test, iteration)
                    tb_writer.add_scalar(config['name'] + '/loss_viewpoint - psnr', psnr_test, iteration)

        if tb_writer:
            tb_writer.add_histogram("scene/opacity_histogram", scene.gaussians.get_opacity, iteration)
            tb_writer.add_scalar('total_points', scene.gaussians.get_xyz.shape[0], iteration)
        torch.cuda.empty_cache()

if __name__ == "__main__":
    # Set up command line argument parser
    parser = ArgumentParser(description="Training script parameters")
    lp = ModelParams(parser)
    op = OptimizationParams(parser)
    pp = PipelineParams(parser)
    parser.add_argument('--ip', type=str, default="127.0.0.1")
    parser.add_argument('--port', type=int, default=6009)
    parser.add_argument('--debug_from', type=int, default=-1)
    parser.add_argument('--detect_anomaly', action='store_true', default=False)
    test_iterations_default = list(range(0,100))+list(range(100, 1000, 10))+list(range(1000, 10000, 50))
    test_iterations_default = sorted(list(set(test_iterations_default)))
    test_iterations_default = []
    parser.add_argument("--test_iterations", nargs="+", type=int, default=test_iterations_default)
    parser.add_argument("--save_iterations", nargs="+", type=int, default=[7_000, 30_000])
    parser.add_argument("--quiet", action="store_true")
    parser.add_argument("--checkpoint_iterations", nargs="+", type=int, default=[])
    parser.add_argument("--start_checkpoint", type=str, default = None)
    parser.add_argument("--experiment_config", type=str, default=None)
    args = parser.parse_args(sys.argv[1:])
    args.save_iterations.append(args.iterations)
    
    print("Optimizing " + args.model_path)

    # Initialize system state (RNG)
    safe_state(args.quiet)

    # Start GUI server, configure and run training
    torch.autograd.set_detect_anomaly(args.detect_anomaly)
    experiment_config = ExperimentConfig.from_sources(args.experiment_config)
    training(
        lp.extract(args),
        op.extract(args),
        pp.extract(args),
        args.test_iterations,
        args.save_iterations,
        args.checkpoint_iterations,
        args.start_checkpoint,
        args.debug_from,
        experiment_config=experiment_config,
    )

    # All done
    print("\nTraining complete.")
