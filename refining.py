"""GenPC's Refining stage (paper Sec. 3.2.2 and Supp. A), which the release does not include.

P_all = P_partial + P_miss becomes isotropic 3D Gaussians. G_partial is frozen. G_miss keeps opacity 1 and its initial
scale, and learns its positions (learning rate 0.001 decaying to 0.0003) and colours (0.005, SH degree 0). The loss is
Zero123 SDS on random views, conditioned on G_partial's render at the scan view V_scan, plus the preservation loss
w1 MSE(I) + w2 MSE(D) between the renders of G_all and G_partial at V_scan on the partial's pixels. 256 x 256 renders,
batches of 12 views and 100 iterations. Choices the paper leaves open follow DreamGaussian's image-to-3D stage.
"""
import time

import numpy as np
import torch
from gsplat import rasterization
from scipy.spatial import cKDTree

from tools.zero123_guidance import Zero123Guidance

SH_C0 = 0.28209479177387814
Y_DOWN_TO_Y_UP = np.diag([1.0, -1.0, -1.0])
OPACITY_LOGIT_NEAR_ONE = 6.9
PARTIAL_ALPHA_THRESHOLD = 0.5


def isotropic_log_scales(points):
    """3DGS's initial scale: the root of the mean squared distance to the 3 nearest neighbours."""
    distances, _ = cKDTree(points).query(points, k=4)
    mean_squared_distances = np.maximum((distances[:, 1:] ** 2).mean(axis=1), 1e-7)
    return np.repeat(np.log(np.sqrt(mean_squared_distances))[:, None], 3, axis=1)


def orbit_position(elevation_degrees, azimuth_degrees, radius):
    """Elevation above the horizon (+y up), azimuth about +y measured from +z, as DreamGaussian's orbit cameras."""
    elevation = np.radians(elevation_degrees)
    azimuth = np.radians(azimuth_degrees)
    return radius * np.array([np.cos(elevation) * np.sin(azimuth), np.sin(elevation), np.cos(elevation) * np.cos(azimuth)])


def view_matrix(eye):
    """World-to-camera matrix (OpenCV axes: x right, y down, z forward) of a camera at eye looking at the origin."""
    forward = -eye / np.linalg.norm(eye)
    azimuth = np.arctan2(eye[0], eye[2])
    right = np.array([np.cos(azimuth), 0.0, -np.sin(azimuth)])
    down = np.cross(forward, right)
    rotation = np.stack([right, down, forward])
    view = np.eye(4)
    view[:3, :3] = rotation
    view[:3, 3] = -rotation @ eye
    return view


def intrinsic_matrix(fov_y_degrees, resolution):
    focal = 0.5 * resolution / np.tan(np.radians(fov_y_degrees) / 2)
    return np.array([[focal, 0, resolution / 2], [0, focal, resolution / 2], [0, 0, 1]])


def random_view_offsets(scan_elevation, elevation_range, batch_size):
    """DreamGaussian's sampling: polar offsets (positive is lower) that cover elevation_range both relative to the scan
    view and in absolute terms, staying within 80 degrees of the horizon; azimuth offsets anywhere."""
    polar = -scan_elevation
    min_offset = max(min(elevation_range[0], elevation_range[0] - polar), -80 - polar)
    max_offset = min(max(elevation_range[1], elevation_range[1] - polar), 80 - polar)
    polar_offsets = np.random.randint(int(round(min_offset)), int(round(max_offset)), batch_size)
    azimuth_offsets = np.random.randint(-180, 180, batch_size)
    return polar_offsets, azimuth_offsets


def masked_mse(prediction, reference, mask):
    return ((prediction - reference) ** 2)[mask.expand_as(prediction)].mean()


def exponential_learning_rate(initial, final, progress):
    return float(np.exp(np.log(initial) * (1 - progress) + np.log(final) * progress))


class Refiner:
    def __init__(self, cfg):
        self.cfg = cfg
        self.device = torch.device(cfg.device)
        self.guidance = Zero123Guidance(self.device, cfg.zero123_model, cfg.dreamgaussian_root, cfg.zero123_guidance_scale)
        self.intrinsics = self.tensor(intrinsic_matrix(cfg.fovy, cfg.refine_resolution))

    def tensor(self, array):
        return torch.as_tensor(np.asarray(array), dtype=torch.float32, device=self.device)

    def render(self, means, log_scales, opacity_logits, sh_colors, views, backgrounds):
        """Images (C, 3, H, W) on the backgrounds, expected depths (C, 1, H, W) and alphas (C, 1, H, W)."""
        quaternions = torch.zeros(len(means), 4, device=self.device)
        quaternions[:, 0] = 1
        colors = (SH_C0 * sh_colors + 0.5).clamp(min=0)
        resolution = self.cfg.refine_resolution
        renders, alphas, _ = rasterization(
            means, quaternions, log_scales.exp(), torch.sigmoid(opacity_logits), colors,
            views, self.intrinsics.expand(len(views), 3, 3), resolution, resolution, render_mode="RGB+ED")
        images = renders[..., :3] + (1 - alphas) * backgrounds[:, None, None, :]
        return images.permute(0, 3, 1, 2), renders[..., 3:].permute(0, 3, 1, 2), alphas.permute(0, 3, 1, 2)

    def refine(self, partial_points, partial_colors, missing_points, missing_colors, scan_direction):
        """Refined positions and colours of the missing points; all points are in the levelled frame in [-0.5, 0.5].
        The inputs plus the learned updates are returned, so a stage that changes nothing returns the inputs exactly.
        The levelled frame is y-down (GenPC's convention); the cameras work in a y-up copy, rotated 180 degrees about x."""
        cfg = self.cfg
        start = time.time()
        partial_points = partial_points @ Y_DOWN_TO_Y_UP
        missing_points_y_down = missing_points
        missing_points = missing_points @ Y_DOWN_TO_Y_UP
        scan_direction = scan_direction @ Y_DOWN_TO_Y_UP
        log_scales = isotropic_log_scales(np.concatenate([partial_points, missing_points]))
        partial_count = len(partial_points)

        partial_means = self.tensor(partial_points)
        partial_sh = (self.tensor(partial_colors) - 0.5) / SH_C0
        partial_log_scales = self.tensor(log_scales[:partial_count])
        partial_opacity_logits = torch.full((partial_count,), torch.inf, device=self.device)
        initial_missing_means = self.tensor(missing_points)
        initial_missing_sh = (self.tensor(missing_colors) - 0.5) / SH_C0
        missing_means = initial_missing_means.clone().requires_grad_()
        missing_sh = initial_missing_sh.clone().requires_grad_()
        missing_log_scales = self.tensor(log_scales[partial_count:])
        missing_opacity_logits = torch.full((len(missing_points),), torch.inf, device=self.device)

        parameter_groups = [
            {"params": [missing_means], "lr": cfg.refine_position_lr[0]},
            {"params": [missing_sh], "lr": cfg.refine_color_lr},
        ]
        if cfg.refine_train_opacity_and_scale:
            missing_log_scales.requires_grad_()
            missing_opacity_logits = torch.full_like(missing_opacity_logits, OPACITY_LOGIT_NEAR_ONE).requires_grad_()
            parameter_groups.append({"params": [missing_log_scales, missing_opacity_logits], "lr": cfg.refine_opacity_scale_lr})
        optimizer = torch.optim.Adam(parameter_groups, eps=1e-15)

        scan_elevation = np.degrees(np.arcsin(scan_direction[1]))
        scan_azimuth = np.degrees(np.arctan2(scan_direction[0], scan_direction[2]))
        scan_view = self.tensor(view_matrix(cfg.distance * scan_direction))[None]
        white = torch.ones(1, 3, device=self.device)

        with torch.no_grad():
            reference_image, reference_depth, reference_alpha = self.render(
                partial_means, partial_log_scales, partial_opacity_logits, partial_sh, scan_view, white)
        self.guidance.set_reference(reference_image)
        partial_mask = reference_alpha > PARTIAL_ALPHA_THRESHOLD

        for step in range(1, cfg.refine_iterations + 1):
            progress = step / cfg.refine_iterations
            optimizer.param_groups[0]["lr"] = exponential_learning_rate(*cfg.refine_position_lr, progress)
            means = torch.cat([partial_means, missing_means])
            log_scales_all = torch.cat([partial_log_scales, missing_log_scales])
            opacity_logits = torch.cat([partial_opacity_logits, missing_opacity_logits])
            sh_colors = torch.cat([partial_sh, missing_sh])

            image, depth, _ = self.render(means, log_scales_all, opacity_logits, sh_colors, scan_view, white)
            preservation_loss = (cfg.refine_image_weight * masked_mse(image, reference_image, partial_mask)
                                 + cfg.refine_depth_weight * masked_mse(depth, reference_depth, partial_mask))

            polar_offsets, azimuth_offsets = random_view_offsets(scan_elevation, cfg.refine_elevation_range, cfg.refine_batch_size)
            views = self.tensor(np.stack([
                view_matrix(orbit_position(scan_elevation - polar_offset, scan_azimuth + azimuth_offset, cfg.distance))
                for polar_offset, azimuth_offset in zip(polar_offsets, azimuth_offsets)
            ]))
            backgrounds = (torch.rand(cfg.refine_batch_size, 1, device=self.device) > 0.5).float().expand(-1, 3)
            images, _, _ = self.render(means, log_scales_all, opacity_logits, sh_colors, views, backgrounds)
            sds_loss = self.guidance.sds_loss(images, polar_offsets, azimuth_offsets, progress)

            loss = sds_loss + preservation_loss
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            if step % 25 == 0 or step == 1:
                print(f"  refine step {step}: SDS {sds_loss.item():.1f}, preservation {preservation_loss.item():.3f}")

        print(f"  refined {len(missing_points)} missing points in {time.time() - start:.1f} s")
        position_updates = (missing_means.detach() - initial_missing_means).cpu().numpy().astype(np.float64)
        color_updates = (SH_C0 * (missing_sh.detach() - initial_missing_sh)).cpu().numpy()
        refined_colors = np.clip(missing_colors + color_updates, 0, 1)
        return missing_points_y_down + position_updates @ Y_DOWN_TO_Y_UP, refined_colors, reference_image.detach().cpu()
