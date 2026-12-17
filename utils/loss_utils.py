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

import math
import torch
import torch.nn.functional as F
from torch.autograd import Variable
from math import exp
from utils.gabor_frequency import project_wavevectors, orientation_energy_loss, field_consistency, lowpass_gate

def l1_loss(network_output, gt):
    return torch.abs((network_output - gt)).mean()

def weighted_l1_loss(network_output, gt, weight_map=None):
    if weight_map is None:
        return l1_loss(network_output, gt)
    weight = weight_map.to(device=network_output.device, dtype=network_output.dtype)
    return (torch.abs(network_output - gt) * weight).mean() / weight.mean().clamp_min(1e-6)

def l2_loss(network_output, gt):
    return ((network_output - gt) ** 2).mean()

def gaussian(window_size, sigma):
    gauss = torch.Tensor([exp(-(x - window_size // 2) ** 2 / float(2 * sigma ** 2)) for x in range(window_size)])
    return gauss / gauss.sum()


def smooth_loss(disp, img):
    grad_disp_x = torch.abs(disp[:,1:-1, :-2] + disp[:,1:-1,2:] - 2 * disp[:,1:-1,1:-1])
    grad_disp_y = torch.abs(disp[:,:-2, 1:-1] + disp[:,2:,1:-1] - 2 * disp[:,1:-1,1:-1])
    grad_img_x = torch.mean(torch.abs(img[:, 1:-1, :-2] - img[:, 1:-1, 2:]), 0, keepdim=True) * 0.5
    grad_img_y = torch.mean(torch.abs(img[:, :-2, 1:-1] - img[:, 2:, 1:-1]), 0, keepdim=True) * 0.5
    grad_disp_x *= torch.exp(-grad_img_x)
    grad_disp_y *= torch.exp(-grad_img_y)
    return grad_disp_x.mean() + grad_disp_y.mean()

def create_window(window_size, channel):
    _1D_window = gaussian(window_size, 1.5).unsqueeze(1)
    _2D_window = _1D_window.mm(_1D_window.t()).float().unsqueeze(0).unsqueeze(0)
    window = Variable(_2D_window.expand(channel, 1, window_size, window_size).contiguous())
    return window

def ssim(img1, img2, window_size=11, size_average=True):
    channel = img1.size(-3)
    window = create_window(window_size, channel)

    if img1.is_cuda:
        window = window.cuda(img1.get_device())
    window = window.type_as(img1)

    return _ssim(img1, img2, window, window_size, channel, size_average)

def _ssim_map(img1, img2, window, window_size, channel):
    mu1 = F.conv2d(img1, window, padding=window_size // 2, groups=channel)
    mu2 = F.conv2d(img2, window, padding=window_size // 2, groups=channel)

    mu1_sq = mu1.pow(2)
    mu2_sq = mu2.pow(2)
    mu1_mu2 = mu1 * mu2

    sigma1_sq = F.conv2d(img1 * img1, window, padding=window_size // 2, groups=channel) - mu1_sq
    sigma2_sq = F.conv2d(img2 * img2, window, padding=window_size // 2, groups=channel) - mu2_sq
    sigma12 = F.conv2d(img1 * img2, window, padding=window_size // 2, groups=channel) - mu1_mu2

    C1 = 0.01 ** 2
    C2 = 0.03 ** 2

    return ((2 * mu1_mu2 + C1) * (2 * sigma12 + C2)) / ((mu1_sq + mu2_sq + C1) * (sigma1_sq + sigma2_sq + C2))

def _ssim(img1, img2, window, window_size, channel, size_average=True):
    ssim_map = _ssim_map(img1, img2, window, window_size, channel)

    if size_average:
        return ssim_map.mean()
    else:
        return ssim_map.mean(1).mean(1).mean(1)

def weighted_ssim(img1, img2, weight_map=None, window_size=11):
    squeeze_batch = False
    if img1.dim() == 3:
        img1 = img1.unsqueeze(0)
        img2 = img2.unsqueeze(0)
        squeeze_batch = True
    channel = img1.size(1)
    window = create_window(window_size, channel).to(device=img1.device, dtype=img1.dtype)
    ssim_map = _ssim_map(img1, img2, window, window_size, channel)
    if weight_map is None:
        result = ssim_map.mean()
    else:
        weight = weight_map.to(device=img1.device, dtype=img1.dtype)
        if weight.dim() == 2:
            weight = weight[None, None]
        elif weight.dim() == 3:
            weight = weight[None]
        weight = weight.expand_as(ssim_map)
        result = (ssim_map * weight).sum() / weight.sum().clamp_min(1e-6)
    return result.squeeze(0) if squeeze_batch and result.dim() > 0 else result

def sobel_gradients(image, grayscale=False):
    squeeze_batch = False
    if image.dim() == 3:
        image = image.unsqueeze(0)
        squeeze_batch = True
    if grayscale and image.size(1) > 1:
        image = image.mean(dim=1, keepdim=True)
    channel = image.size(1)
    kernel_x = torch.tensor([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=image.dtype, device=image.device) / 4.0
    kernel_y = torch.tensor([[-1, -2, -1], [0, 0, 0], [1, 2, 1]], dtype=image.dtype, device=image.device) / 4.0
    kernel_x = kernel_x.view(1, 1, 3, 3).repeat(channel, 1, 1, 1)
    kernel_y = kernel_y.view(1, 1, 3, 3).repeat(channel, 1, 1, 1)
    grad_x = F.conv2d(image, kernel_x, padding=1, groups=channel)
    grad_y = F.conv2d(image, kernel_y, padding=1, groups=channel)
    edges = torch.sqrt(grad_x * grad_x + grad_y * grad_y + 1e-6)
    if squeeze_batch:
        grad_x = grad_x.squeeze(0)
        grad_y = grad_y.squeeze(0)
        edges = edges.squeeze(0)
    return grad_x, grad_y, edges

def sobel_edges(image):
    _, _, edges = sobel_gradients(image)
    return edges

def _single_channel_bchw(tensor, device, dtype):
    tensor = tensor.to(device=device, dtype=dtype)
    if tensor.dim() == 2:
        tensor = tensor[None, None]
    elif tensor.dim() == 3:
        if tensor.shape[0] != 1:
            tensor = tensor.mean(dim=0, keepdim=True)
        tensor = tensor[None]
    elif tensor.dim() == 4:
        if tensor.shape[1] != 1:
            tensor = tensor.mean(dim=1, keepdim=True)
    else:
        raise ValueError("Expected a 2D, 3D, or 4D image-like tensor")
    return tensor

def _sample_single_channel(tensor, grid, device, dtype):
    tensor = _single_channel_bchw(tensor, device, dtype)
    return F.grid_sample(tensor, grid, mode="bilinear", padding_mode="zeros", align_corners=True).reshape(-1)


def sample_subject_prior_for_gabors(
    gabors,
    viewpoint_camera,
    visibility_filter,
    subject_prior,
    min_pixels=64,
    map_floor=0.0,
    map_ceiling=1.0,
):
    map_floor = float(map_floor)
    map_ceiling = float(map_ceiling)
    if not math.isfinite(map_floor) or not math.isfinite(map_ceiling) or not 0.0 <= map_floor < map_ceiling <= 1.0:
        raise ValueError("Subject-prior map bounds must satisfy 0 <= map_floor < map_ceiling <= 1")

    points = gabors.get_xyz.detach()
    device = points.device
    dtype = points.dtype
    sampled_prior = torch.zeros((points.shape[0],), device=device, dtype=dtype)
    visible = torch.zeros((points.shape[0],), device=device, dtype=torch.bool)
    stats = {
        "w06_subject_prior_pixels": torch.zeros((), device=device, dtype=dtype),
        "w06_subject_prior_frac": torch.zeros((), device=device, dtype=dtype),
        "w06_subject_visible_points": torch.zeros((), device=device, dtype=dtype),
        "w06_subject_sampled_points": torch.zeros((), device=device, dtype=dtype),
        "w06_subject_sampled_point_frac": torch.zeros((), device=device, dtype=dtype),
        "w06_subject_sampled_mean": torch.zeros((), device=device, dtype=dtype),
    }

    if subject_prior is None or points.numel() == 0:
        return sampled_prior, visible.detach(), stats

    prior = _single_channel_bchw(subject_prior.detach(), device, dtype).clamp(0.0, 1.0)
    prior_pixels = (prior > 0.0).sum().to(dtype=dtype)
    stats["w06_subject_prior_pixels"] = prior_pixels
    stats["w06_subject_prior_frac"] = prior.sum() / torch.as_tensor(float(prior.numel()), device=device, dtype=dtype).clamp_min(1.0)
    if prior_pixels < int(min_pixels):
        return sampled_prior, visible.detach(), stats

    points_h = torch.cat([points, torch.ones_like(points[:, :1])], dim=1)
    full_proj = viewpoint_camera.full_proj_transform.to(device=device, dtype=dtype)
    projected = points_h @ full_proj
    w = projected[:, 3:4]
    valid_w = w.squeeze(-1).abs() > 1e-6
    safe_w = torch.where(valid_w[:, None], w, torch.ones_like(w))
    ndc = projected[:, :3] / safe_w
    inside = valid_w & (ndc[:, 0] >= -1.0) & (ndc[:, 0] <= 1.0) & (ndc[:, 1] >= -1.0) & (ndc[:, 1] <= 1.0)
    if visibility_filter is not None:
        visible = visibility_filter.detach().to(device=device).bool() & inside
    else:
        visible = inside
    visible_points = visible.sum().to(dtype=dtype)
    stats["w06_subject_visible_points"] = visible_points
    if int(visible_points.item()) <= 0:
        return sampled_prior, visible.detach(), stats

    grid = ndc[:, :2].view(1, -1, 1, 2)
    visible_float = visible.to(dtype=dtype)
    sampled_raw = F.grid_sample(prior, grid, mode="bilinear", padding_mode="zeros", align_corners=True).reshape(-1)
    sampled_prior = ((sampled_raw - map_floor) / (map_ceiling - map_floor)).clamp(0.0, 1.0)
    sampled_prior = (sampled_prior * visible_float).detach()
    sampled_points = (sampled_prior > 0.0).sum().to(dtype=dtype)
    stats["w06_subject_sampled_points"] = sampled_points
    stats["w06_subject_sampled_point_frac"] = sampled_points / torch.as_tensor(float(points.shape[0]), device=device, dtype=dtype).clamp_min(1.0)
    stats["w06_subject_sampled_mean"] = torch.where(
        visible.any(),
        sampled_prior[visible].mean().detach(),
        torch.zeros((), device=device, dtype=dtype),
    )
    return sampled_prior, visible.detach(), stats


def sample_sky_prior_for_gabors(
    gabors,
    viewpoint_camera,
    visibility_filter,
    sky_prior,
    min_pixels=16,
    protect_map=None,
    protect_strength=0.0,
    reset_protect_map=None,
    reset_protect_threshold=0.05,
    return_reset_prior=False,
    structure_support_map=None,
    structure_support_threshold=0.20,
    return_structure_support=False,
):
    points = gabors.get_xyz.detach()
    device = points.device
    dtype = points.dtype
    sampled_prior = torch.zeros((points.shape[0],), device=device, dtype=dtype)
    sampled_reset_prior = torch.zeros((points.shape[0],), device=device, dtype=dtype)
    sampled_structure_support = torch.zeros((points.shape[0],), device=device, dtype=dtype)
    visible = torch.zeros((points.shape[0],), device=device, dtype=torch.bool)
    stats = {
        "sky_densify_risk_prior_pixels": torch.zeros((), device=device, dtype=dtype),
        "sky_densify_risk_prior_frac": torch.zeros((), device=device, dtype=dtype),
        "sky_densify_risk_visible_points": torch.zeros((), device=device, dtype=dtype),
        "sky_densify_risk_sampled_points": torch.zeros((), device=device, dtype=dtype),
        "sky_densify_risk_sampled_point_frac": torch.zeros((), device=device, dtype=dtype),
        "sky_densify_risk_sampled_mean": torch.zeros((), device=device, dtype=dtype),
        "sky_densify_risk_protect_sampled_points": torch.zeros((), device=device, dtype=dtype),
        "sky_densify_risk_protect_sampled_mean": torch.zeros((), device=device, dtype=dtype),
        "sky_densify_risk_effective_sampled_mean": torch.zeros((), device=device, dtype=dtype),
        "sky_densify_risk_reset_protect_sampled_points": torch.zeros((), device=device, dtype=dtype),
        "sky_densify_risk_reset_protect_sampled_mean": torch.zeros((), device=device, dtype=dtype),
        "sky_densify_risk_reset_far_sampled_points": torch.zeros((), device=device, dtype=dtype),
        "sky_densify_risk_reset_far_sampled_mean": torch.zeros((), device=device, dtype=dtype),
        "sky_densify_risk_reset_near_protected_points": torch.zeros((), device=device, dtype=dtype),
        "sky_densify_risk_structure_support_sampled_points": torch.zeros((), device=device, dtype=dtype),
        "sky_densify_risk_structure_support_sampled_mean": torch.zeros((), device=device, dtype=dtype),
        "sky_densify_risk_structure_support_on_risk_mean": torch.zeros((), device=device, dtype=dtype),
        "sky_densify_risk_structure_supported_risk_points": torch.zeros((), device=device, dtype=dtype),
    }

    def _risk_return():
        result = [sampled_prior, visible.detach(), stats]
        if return_reset_prior:
            result.append(sampled_reset_prior)
        if return_structure_support:
            result.append(sampled_structure_support)
        return tuple(result)

    if sky_prior is None or points.numel() == 0:
        return _risk_return()

    prior = _single_channel_bchw(sky_prior.detach(), device, dtype).clamp(0.0, 1.0)
    prior_pixels = (prior > 0.0).sum().to(dtype=dtype)
    stats["sky_densify_risk_prior_pixels"] = prior_pixels
    stats["sky_densify_risk_prior_frac"] = prior.sum() / torch.as_tensor(float(prior.numel()), device=device, dtype=dtype).clamp_min(1.0)
    if prior_pixels < int(min_pixels):
        return _risk_return()

    points_h = torch.cat([points, torch.ones_like(points[:, :1])], dim=1)
    full_proj = viewpoint_camera.full_proj_transform.to(device=device, dtype=dtype)
    projected = points_h @ full_proj
    w = projected[:, 3:4]
    valid_w = w.squeeze(-1).abs() > 1e-6
    safe_w = torch.where(valid_w[:, None], w, torch.ones_like(w))
    ndc = projected[:, :3] / safe_w
    inside = valid_w & (ndc[:, 0] >= -1.0) & (ndc[:, 0] <= 1.0) & (ndc[:, 1] >= -1.0) & (ndc[:, 1] <= 1.0)
    if visibility_filter is not None:
        visible = visibility_filter.detach().to(device=device).bool() & inside
    else:
        visible = inside
    visible_points = visible.sum().to(dtype=dtype)
    stats["sky_densify_risk_visible_points"] = visible_points
    if int(visible_points.item()) <= 0:
        return _risk_return()

    grid = ndc[:, :2].view(1, -1, 1, 2)
    visible_float = visible.to(dtype=dtype)
    sampled_prior_raw = F.grid_sample(prior, grid, mode="bilinear", padding_mode="zeros", align_corners=True).reshape(-1)
    sampled_prior = (sampled_prior_raw * visible_float).clamp(0.0, 1.0).detach()
    if return_reset_prior:
        reset_protected = torch.zeros_like(sampled_prior, dtype=torch.bool)
        if reset_protect_map is not None:
            reset_protect = _single_channel_bchw(reset_protect_map.detach(), device, dtype).clamp(0.0, 1.0)
            sampled_reset_protect = F.grid_sample(reset_protect, grid, mode="bilinear", padding_mode="zeros", align_corners=True).reshape(-1)
            sampled_reset_protect = (sampled_reset_protect * visible_float).clamp(0.0, 1.0).detach()
            reset_protected = sampled_reset_protect >= float(reset_protect_threshold)
            reset_protect_active = sampled_reset_protect > 0.0
            stats["sky_densify_risk_reset_protect_sampled_points"] = reset_protect_active.sum().to(dtype=dtype)
            stats["sky_densify_risk_reset_protect_sampled_mean"] = torch.where(
                visible.any(),
                sampled_reset_protect[visible].mean().detach(),
                torch.zeros((), device=device, dtype=dtype),
            )
        reset_far = visible & ~reset_protected
        sampled_reset_prior = (sampled_prior_raw * reset_far.to(dtype=dtype)).clamp(0.0, 1.0).detach()
        reset_far_active = sampled_reset_prior > 0.0
        stats["sky_densify_risk_reset_far_sampled_points"] = reset_far_active.sum().to(dtype=dtype)
        stats["sky_densify_risk_reset_far_sampled_mean"] = torch.where(
            visible.any(),
            sampled_reset_prior[visible].mean().detach(),
            torch.zeros((), device=device, dtype=dtype),
        )
        stats["sky_densify_risk_reset_near_protected_points"] = (visible & reset_protected).sum().to(dtype=dtype)
    if protect_map is not None and float(protect_strength) > 0.0:
        protect = _single_channel_bchw(protect_map.detach(), device, dtype).clamp(0.0, 1.0)
        sampled_protect = F.grid_sample(protect, grid, mode="bilinear", padding_mode="zeros", align_corners=True).reshape(-1)
        sampled_protect = (sampled_protect * visible_float).clamp(0.0, 1.0).detach()
        attenuation = (1.0 - min(max(float(protect_strength), 0.0), 1.0) * sampled_protect).clamp(0.0, 1.0)
        sampled_prior = (sampled_prior * attenuation).clamp(0.0, 1.0).detach()
        protect_active = sampled_protect > 0.0
        stats["sky_densify_risk_protect_sampled_points"] = protect_active.sum().to(dtype=dtype)
        stats["sky_densify_risk_protect_sampled_mean"] = torch.where(
            visible.any(),
            sampled_protect[visible].mean().detach(),
            torch.zeros((), device=device, dtype=dtype),
        )
    sampled_points = (sampled_prior > 0.0).sum().to(dtype=dtype)
    num_points = torch.as_tensor(float(points.shape[0]), device=device, dtype=dtype).clamp_min(1.0)
    stats["sky_densify_risk_sampled_points"] = sampled_points
    stats["sky_densify_risk_sampled_point_frac"] = sampled_points / num_points
    stats["sky_densify_risk_sampled_mean"] = torch.where(
        visible.any(),
        sampled_prior[visible].mean().detach(),
        torch.zeros((), device=device, dtype=dtype),
    )
    stats["sky_densify_risk_effective_sampled_mean"] = stats["sky_densify_risk_sampled_mean"]
    if return_structure_support:
        if structure_support_map is not None:
            support = structure_support_map.detach().to(device=device, dtype=dtype)
            if support.dim() == 2:
                support = support.unsqueeze(0).unsqueeze(0)
            elif support.dim() == 3:
                support = support.unsqueeze(0)
            elif support.dim() != 4:
                raise ValueError("Expected structure_support_map to be 2D, 3D, or 4D")
            if support.shape[0] != 1:
                support = support[:1]
            support = support.clamp(0.0, 1.0)
            if support.shape[-2:] != prior.shape[-2:]:
                support = F.interpolate(support, size=prior.shape[-2:], mode="bilinear", align_corners=False).clamp(0.0, 1.0)
            sampled_support = F.grid_sample(support, grid, mode="bilinear", padding_mode="zeros", align_corners=True).squeeze(0).squeeze(-1).transpose(0, 1)
            sampled_support = (sampled_support * visible_float[:, None]).clamp(0.0, 1.0).detach()
            if sampled_support.shape[1] == 1:
                sampled_structure_support = sampled_support.reshape(-1)
            else:
                sampled_structure_support = sampled_support
        support_for_stats = sampled_structure_support
        if support_for_stats.dim() > 1:
            support_scalar = support_for_stats.max(dim=1).values
        else:
            support_scalar = support_for_stats
        support_active = support_scalar >= float(structure_support_threshold)
        risk_active = sampled_prior > 0.0
        stats["sky_densify_risk_structure_support_sampled_points"] = support_active.sum().to(dtype=dtype)
        stats["sky_densify_risk_structure_support_sampled_mean"] = torch.where(
            visible.any(),
            support_scalar[visible].mean().detach(),
            torch.zeros((), device=device, dtype=dtype),
        )
        stats["sky_densify_risk_structure_support_on_risk_mean"] = torch.where(
            risk_active.any(),
            support_scalar[risk_active].mean().detach(),
            torch.zeros((), device=device, dtype=dtype),
        )
        stats["sky_densify_risk_structure_supported_risk_points"] = (risk_active & support_active).sum().to(dtype=dtype)
        if support_for_stats.dim() > 1 and support_for_stats.shape[1] >= 3:
            d15_names = ("roof_sky_boundary", "plaque_structure", "tiles_eaves")
            for channel, name in enumerate(d15_names):
                channel_support = support_for_stats[:, channel]
                channel_active = channel_support >= float(structure_support_threshold)
                stats[f"sky_densify_risk_d15_{name}_sampled_mean"] = torch.where(
                    visible.any(),
                    channel_support[visible].mean().detach(),
                    torch.zeros((), device=device, dtype=dtype),
                )
                stats[f"sky_densify_risk_d15_{name}_supported_points"] = channel_active.sum().to(dtype=dtype)
    return _risk_return()


def sample_boundary_responsibility_for_gabors(
    gabors,
    viewpoint_camera,
    visibility_filter,
    render_image,
    gt_image,
    category_masks=None,
    category_names=None,
    weight_map=None,
    edge_percentile=80.0,
    gt_edge_percentile=80.0,
    tolerance_pixels=2,
    max_shift_pixels=16,
    shift_temperature=0.02,
    shift_deadzone_pixels=2.0,
    min_abs_shift_pixels=4.0,
    risk_strength=1.0,
    support_strength=1.0,
    min_mask_pixels=16,
    subject_weighted=False,
    return_observation_filter=False,
):
    points = gabors.get_xyz.detach()
    device = points.device
    dtype = points.dtype
    sampled_risk = torch.zeros((points.shape[0],), device=device, dtype=dtype)
    sampled_support = torch.zeros((points.shape[0],), device=device, dtype=dtype)
    visible = torch.zeros((points.shape[0],), device=device, dtype=torch.bool)
    observation_filter = torch.zeros((points.shape[0],), device=device, dtype=torch.bool)
    zero = torch.zeros((), device=device, dtype=dtype)
    stats = {
        "d18_boundary_active": zero,
        "d18_boundary_crop_pixels": zero,
        "d18_boundary_row_soft_shift_px": zero,
        "d18_boundary_row_soft_abs_shift_px": zero,
        "d18_boundary_risk_pixels": zero,
        "d18_boundary_support_pixels": zero,
        "d18_boundary_visible_points": zero,
        "d18_boundary_observed_points": zero,
        "d18_boundary_sampled_risk_points": zero,
        "d18_boundary_sampled_risk_mean": zero,
        "d18_boundary_sampled_risk_max": zero,
        "d18_boundary_sampled_support_points": zero,
        "d18_boundary_sampled_support_mean": zero,
    }

    def _responsibility_return():
        result = (sampled_risk.detach(), sampled_support.detach(), visible.detach(), stats)
        if return_observation_filter:
            return result + (observation_filter.detach(),)
        return result

    if points.numel() == 0:
        return _responsibility_return()

    render_gray = _single_channel_bchw(render_image.detach(), device, dtype)
    gt_gray = _single_channel_bchw(gt_image.detach(), device, dtype)
    _, _, render_edges = sobel_gradients(render_gray, grayscale=True)
    _, _, gt_edges = sobel_gradients(gt_gray, grayscale=True)
    render_edges = render_edges.detach()
    gt_edges = gt_edges.detach()

    if category_masks is None:
        category_masks = {"global": torch.ones_like(render_gray)}
    if category_names is None:
        category_names = list(category_masks.keys())

    weight = None
    if subject_weighted and weight_map is not None:
        weight = _single_channel_bchw(weight_map.detach(), device, dtype).clamp(0.0, 1.0)

    def _normalize_edges(edges, mask_bool):
        values = edges[mask_bool]
        edge_min = values.min()
        edge_max = values.max()
        scale = (edge_max - edge_min).clamp_min(1e-6)
        return ((edges - edge_min) / scale).clamp(0.0, 1.0)

    def _normalize_profile(profile):
        return profile / profile.sum().clamp_min(1e-6)

    def _shifted_profile_l1(render_profile, gt_profile, shift):
        length = render_profile.numel()
        if shift > 0:
            render_segment = render_profile[shift:]
            gt_segment = gt_profile[: length - shift]
        elif shift < 0:
            offset = -shift
            render_segment = render_profile[: length - offset]
            gt_segment = gt_profile[offset:]
        else:
            render_segment = render_profile
            gt_segment = gt_profile
        if render_segment.numel() == 0:
            return torch.ones((), device=device, dtype=dtype)
        return (render_segment - gt_segment).abs().sum()

    risk_map = torch.zeros_like(render_gray)
    support_map = torch.zeros_like(render_gray)
    observation_map = torch.zeros_like(render_gray)
    crop_pixels_total = zero
    row_shift_weighted = zero
    row_abs_shift_weighted = zero
    row_weight_total = zero

    for category in category_names:
        mask = category_masks.get(category)
        if mask is None:
            continue
        mask = _single_channel_bchw(mask.detach(), device, dtype).clamp(0.0, 1.0)
        if weight is not None:
            mask = (mask * weight).clamp(0.0, 1.0)
        mask_bool = mask > 0.0
        crop_pixels = mask_bool.sum().to(dtype=dtype)
        if crop_pixels.item() < int(min_mask_pixels):
            continue

        render_soft = _normalize_edges(render_edges, mask_bool)
        gt_soft = _normalize_edges(gt_edges, mask_bool)
        render_values = render_soft[mask_bool]
        gt_values = gt_soft[mask_bool]
        render_threshold = torch.quantile(render_values.float(), max(min(float(edge_percentile), 100.0), 0.0) / 100.0).to(dtype=dtype)
        gt_threshold = torch.quantile(gt_values.float(), max(min(float(gt_edge_percentile), 100.0), 0.0) / 100.0).to(dtype=dtype)
        render_hard = ((render_soft > render_threshold) & mask_bool).to(dtype=dtype)
        gt_hard = ((gt_soft > gt_threshold) & mask_bool).to(dtype=dtype)
        gt_support = _morphological_pool(gt_hard, tolerance_pixels, "dilate").clamp(0.0, 1.0)

        render_row_profile = _normalize_profile((render_soft * mask).sum(dim=3).reshape(-1))
        gt_row_profile = _normalize_profile((gt_soft * mask).sum(dim=3).reshape(-1))
        max_shift = max(int(max_shift_pixels), 0)
        if max_shift > 0:
            shift_values = torch.arange(-max_shift, max_shift + 1, device=device, dtype=dtype)
            shift_l1_values = torch.stack([
                _shifted_profile_l1(render_row_profile, gt_row_profile, int(shift.item()))
                for shift in shift_values
            ])
            temperature = max(float(shift_temperature), 1e-6)
            shift_weights = torch.softmax(-shift_l1_values / temperature, dim=0)
            row_soft_shift = (shift_weights * shift_values).sum()
            row_soft_abs_shift = (shift_weights * shift_values.abs()).sum()
        else:
            row_soft_shift = zero
            row_soft_abs_shift = zero

        shift_excess = (row_soft_abs_shift - float(shift_deadzone_pixels)).clamp_min(0.0)
        shift_scale = shift_excess / max(float(max_shift), 1.0)
        risk_active = (row_soft_abs_shift >= float(min_abs_shift_pixels)).to(dtype=dtype)
        category_support_map = gt_support * mask * float(support_strength)
        category_risk_map = render_soft * mask * (1.0 - gt_support) * shift_scale * risk_active * float(risk_strength)
        risk_map = torch.maximum(risk_map, category_risk_map.clamp(0.0, 1.0))
        support_map = torch.maximum(support_map, category_support_map.clamp(0.0, 1.0))
        observation_map = torch.maximum(observation_map, mask)

        crop_pixels_total = crop_pixels_total + crop_pixels
        row_shift_weighted = row_shift_weighted + row_soft_shift * crop_pixels
        row_abs_shift_weighted = row_abs_shift_weighted + row_soft_abs_shift * crop_pixels
        row_weight_total = row_weight_total + crop_pixels
        safe_category = str(category).replace("/", "_")
        stats[f"d18_{safe_category}_row_soft_shift_px"] = row_soft_shift.detach()
        stats[f"d18_{safe_category}_row_soft_abs_shift_px"] = row_soft_abs_shift.detach()
        stats[f"d18_{safe_category}_crop_pixels"] = crop_pixels.detach()

    if crop_pixels_total.item() < int(min_mask_pixels):
        return _responsibility_return()

    risk_map = (risk_map * (1.0 - support_map.clamp(0.0, 1.0))).clamp(0.0, 1.0).detach()
    support_map = support_map.clamp(0.0, 1.0).detach()
    risk_pixels = (risk_map > 0.0).sum().to(dtype=dtype)
    support_pixels = (support_map > 0.0).sum().to(dtype=dtype)
    stats["d18_boundary_active"] = torch.ones((), device=device, dtype=dtype)
    stats["d18_boundary_crop_pixels"] = crop_pixels_total.detach()
    stats["d18_boundary_row_soft_shift_px"] = (row_shift_weighted / row_weight_total.clamp_min(1e-6)).detach()
    stats["d18_boundary_row_soft_abs_shift_px"] = (row_abs_shift_weighted / row_weight_total.clamp_min(1e-6)).detach()
    stats["d18_boundary_risk_pixels"] = risk_pixels.detach()
    stats["d18_boundary_support_pixels"] = support_pixels.detach()

    points_h = torch.cat([points, torch.ones_like(points[:, :1])], dim=1)
    full_proj = viewpoint_camera.full_proj_transform.to(device=device, dtype=dtype)
    projected = points_h @ full_proj
    w = projected[:, 3:4]
    valid_w = w.squeeze(-1).abs() > 1e-6
    safe_w = torch.where(valid_w[:, None], w, torch.ones_like(w))
    ndc = projected[:, :3] / safe_w
    inside = valid_w & (ndc[:, 0] >= -1.0) & (ndc[:, 0] <= 1.0) & (ndc[:, 1] >= -1.0) & (ndc[:, 1] <= 1.0)
    if visibility_filter is not None:
        visible = visibility_filter.detach().to(device=device).bool() & inside
    else:
        visible = inside
    visible_points = visible.sum().to(dtype=dtype)
    stats["d18_boundary_visible_points"] = visible_points.detach()
    if int(visible_points.item()) <= 0:
        return _responsibility_return()

    grid = ndc[:, :2].view(1, -1, 1, 2)
    visible_float = visible.to(dtype=dtype)
    sampled_observation = F.grid_sample(observation_map, grid, mode="bilinear", padding_mode="zeros", align_corners=True).reshape(-1)
    observation_filter = visible & (sampled_observation > 0.0)
    sampled_risk = F.grid_sample(risk_map, grid, mode="bilinear", padding_mode="zeros", align_corners=True).reshape(-1)
    sampled_support = F.grid_sample(support_map, grid, mode="bilinear", padding_mode="zeros", align_corners=True).reshape(-1)
    sampled_risk = (sampled_risk * visible_float).clamp(0.0, 1.0).detach()
    sampled_support = (sampled_support * visible_float).clamp(0.0, 1.0).detach()
    stats["d18_boundary_observed_points"] = observation_filter.sum().to(dtype=dtype).detach()

    risk_active = sampled_risk > 0.0
    support_active = sampled_support > 0.0
    stats["d18_boundary_sampled_risk_points"] = risk_active.sum().to(dtype=dtype).detach()
    stats["d18_boundary_sampled_risk_mean"] = torch.where(
        visible.any(),
        sampled_risk[visible].mean().detach(),
        zero,
    )
    stats["d18_boundary_sampled_risk_max"] = torch.where(
        visible.any(),
        sampled_risk[visible].max().detach(),
        zero,
    )
    stats["d18_boundary_sampled_support_points"] = support_active.sum().to(dtype=dtype).detach()
    stats["d18_boundary_sampled_support_mean"] = torch.where(
        visible.any(),
        sampled_support[visible].mean().detach(),
        zero,
    )
    for category in category_names:
        safe_category = str(category).replace("/", "_")
        if f"d18_{safe_category}_crop_pixels" in stats:
            stats[f"d18_{safe_category}_sampled_risk_points"] = stats["d18_boundary_sampled_risk_points"]
            stats[f"d18_{safe_category}_sampled_support_points"] = stats["d18_boundary_sampled_support_points"]
    return _responsibility_return()


def _boundary_row_profile_soft_shift(render_profile, gt_profile, max_shift_pixels=16, shift_temperature=0.02):
    device = render_profile.device
    dtype = render_profile.dtype
    render_profile = render_profile / render_profile.sum().clamp_min(1e-6)
    gt_profile = gt_profile / gt_profile.sum().clamp_min(1e-6)

    def _shifted_profile_l1(shift):
        length = render_profile.numel()
        if shift > 0:
            render_segment = render_profile[shift:]
            gt_segment = gt_profile[: length - shift]
        elif shift < 0:
            offset = -shift
            render_segment = render_profile[: length - offset]
            gt_segment = gt_profile[offset:]
        else:
            render_segment = render_profile
            gt_segment = gt_profile
        if render_segment.numel() == 0:
            return torch.ones((), device=device, dtype=dtype)
        return (render_segment - gt_segment).abs().sum()

    max_shift = max(int(max_shift_pixels), 0)
    if max_shift <= 0:
        return torch.zeros((), device=device, dtype=dtype), torch.zeros((), device=device, dtype=dtype)
    shift_values = torch.arange(-max_shift, max_shift + 1, device=device, dtype=dtype)
    shift_l1_values = torch.stack([_shifted_profile_l1(int(shift.item())) for shift in shift_values])
    temperature = max(float(shift_temperature), 1e-6)
    shift_weights = torch.softmax(-shift_l1_values / temperature, dim=0)
    row_soft_shift = (shift_weights * shift_values).sum()
    row_soft_abs_shift = (shift_weights * shift_values.abs()).sum()
    return row_soft_shift, row_soft_abs_shift


def validate_boundary_row_shift_sign_convention(max_shift_pixels=16, shift_temperature=0.02, atol=0.25):
    length = 96
    rows = torch.arange(length, dtype=torch.float32)

    def _profile(center):
        profile = torch.exp(-0.5 * ((rows - float(center)) / 1.5) ** 2)
        return profile / profile.sum().clamp_min(1e-6)

    checks = {}
    cases = [
        ("render_lower", 48, 40, 1.0, -1.0),
        ("render_higher", 40, 48, -1.0, 1.0),
        ("aligned", 44, 44, 0.0, 0.0),
    ]
    for name, render_center, gt_center, expected_shift_sign, expected_pull_direction in cases:
        row_shift, row_abs_shift = _boundary_row_profile_soft_shift(
            _profile(render_center),
            _profile(gt_center),
            max_shift_pixels=max_shift_pixels,
            shift_temperature=shift_temperature,
        )
        shift_value = float(row_shift.item())
        if expected_shift_sign == 0.0:
            if abs(shift_value) > float(atol):
                raise RuntimeError(f"D19 boundary sign validation failed for {name}: shift={shift_value:.4f}, expected near zero")
            pull_direction = 0.0
        else:
            if shift_value * expected_shift_sign <= float(atol):
                raise RuntimeError(f"D19 boundary sign validation failed for {name}: shift={shift_value:.4f}, expected sign {expected_shift_sign:+.0f}")
            pull_direction = -math.copysign(1.0, shift_value)
            if pull_direction != expected_pull_direction:
                raise RuntimeError(f"D19 boundary pull direction failed for {name}: direction={pull_direction:+.0f}, expected {expected_pull_direction:+.0f}")
        checks[f"d19_sign_validation_{name}_shift_px"] = row_shift.detach()
        checks[f"d19_sign_validation_{name}_abs_shift_px"] = row_abs_shift.detach()
        checks[f"d19_sign_validation_{name}_pull_direction"] = torch.tensor(pull_direction, dtype=torch.float32)
    return checks


def compute_crop_gating_weights(
    gabors,
    viewpoint_camera,
    visibility_filter,
    render_image,
    gt_image,
    reference_metrics,
    crop_specs,
    edge_dens_tolerance=0.95,
    higherr_dens_tolerance=1.10,
    mode="soft",
    soft_width=0.10,
):
    """
    Compute per-crop gating weights for D20 boundary correction.

    Returns a dict: {crop_id: gate_weight (0.0 to 1.0)}

    mode:
      - "hard": 0.0 if exceeded, 1.0 otherwise
      - "soft": smooth transition around threshold
    """
    device = render_image.device
    dtype = render_image.dtype
    H, W = render_image.shape[-2:]

    # Compute global edge and error maps
    def gray(img):
        return 0.299 * img[0] + 0.587 * img[1] + 0.114 * img[2]

    gt_gray = gray(gt_image).detach()
    gx = torch.zeros_like(gt_gray)
    gy = torch.zeros_like(gt_gray)
    gx[:, 1:-1] = (gt_gray[:, 2:] - gt_gray[:, :-2]) * 0.5
    gy[1:-1, :] = (gt_gray[2:, :] - gt_gray[:-2, :]) * 0.5
    edge_mag = torch.sqrt(gx * gx + gy * gy)

    err = torch.mean(torch.abs(render_image - gt_image), dim=0).detach()

    # Project visible Gabor points
    xyz = gabors.get_xyz
    R = viewpoint_camera.world_view_transform[:3, :3].T.to(device=device, dtype=torch.float64)
    pos = viewpoint_camera.camera_center.to(device=device, dtype=torch.float64)
    xyz_double = xyz.to(dtype=torch.float64)
    cam_space = (xyz_double - pos.unsqueeze(0)) @ R
    z = cam_space[:, 2]
    fx = viewpoint_camera.FoVx
    fy = viewpoint_camera.FoVy
    tan_fovx = math.tan(fx * 0.5)
    tan_fovy = math.tan(fy * 0.5)
    focal_x = float(W) / (2.0 * tan_fovx)
    focal_y = float(H) / (2.0 * tan_fovy)
    x_px = focal_x * cam_space[:, 0] / z + float(W) * 0.5
    y_px = focal_y * cam_space[:, 1] / z + float(H) * 0.5

    visible = visibility_filter.to(dtype=torch.bool)

    weights = {}
    for crop_id, ref in reference_metrics.items():
        spec = crop_specs.get(crop_id)
        if spec is None:
            weights[crop_id] = 1.0
            continue

        x0, y0, x1, y1 = map(int, spec['box_xyxy'])
        area_10k = max((x1 - x0) * (y1 - y0) / 10000.0, 1e-6)

        # Crop-local edge/error percentiles
        crop_edge = edge_mag[y0:y1, x0:x1]
        crop_err = err[y0:y1, x0:x1]
        if crop_edge.numel() == 0:
            weights[crop_id] = 1.0
            continue
        edge_p90 = torch.quantile(crop_edge.flatten(), 0.90).item()
        err_p80 = torch.quantile(crop_err.flatten(), 0.80).item()
        edge_mask = crop_edge >= edge_p90
        higherr_mask = crop_err >= err_p80

        # Projected point counts
        inside = visible & (z > 1e-6) & (x_px >= x0) & (x_px < x1) & (y_px >= y0) & (y_px < y1)
        n_inside = int(inside.sum().item())

        if n_inside > 0:
            # Relative coordinates within crop
            xi_raw = (x_px[inside] - x0).long()
            yi_raw = (y_px[inside] - y0).long()
            # Clamp to actual crop dimensions
            crop_h, crop_w = crop_edge.shape
            xi = torch.clamp(xi_raw, 0, crop_w - 1)
            yi = torch.clamp(yi_raw, 0, crop_h - 1)
            edge_hit = edge_mask[yi, xi]
            higherr_hit = higherr_mask[yi, xi]
            current_edge_dens = float(edge_hit.sum().item()) / area_10k
            current_higherr_dens = float(higherr_hit.sum().item()) / area_10k
        else:
            current_edge_dens = 0.0
            current_higherr_dens = 0.0

        ref_edge = ref['edge_dens']
        ref_higherr = ref['higherr_dens']

        # Gate logic
        edge_exceeded = current_edge_dens > ref_edge / float(edge_dens_tolerance)
        higherr_exceeded = current_higherr_dens > ref_higherr * float(higherr_dens_tolerance)

        if mode == "hard":
            w = 0.0 if (edge_exceeded or higherr_exceeded) else 1.0
        else:  # soft
            edge_ratio = current_edge_dens / max(ref_edge / float(edge_dens_tolerance), 1e-6)
            higherr_ratio = current_higherr_dens / max(ref_higherr * float(higherr_dens_tolerance), 1e-6)
            edge_gate = torch.sigmoid(torch.tensor((1.0 - edge_ratio) / float(soft_width), device=device, dtype=dtype)).item()
            higherr_gate = torch.sigmoid(torch.tensor((1.0 - higherr_ratio) / float(soft_width), device=device, dtype=dtype)).item()
            w = min(edge_gate, higherr_gate)

        weights[crop_id] = max(0.0, min(1.0, w))

    return weights


def boundary_point_pull_loss(
    gabors,
    viewpoint_camera,
    sampled_responsibility,
    sampled_visible,
    row_soft_shift_px,
    image_height,
    min_points=16,
    max_points=512,
    responsibility_threshold=0.10,
    min_abs_shift_pixels=4.0,
    max_abs_shift_pixels=16.0,
    shift_scale=0.03,
    max_pull_pixels=0.35,
    stopgrad_responsibility=True,
    gating_weight=1.0,
):
    points = gabors.get_xyz
    device = points.device
    dtype = points.dtype
    zero = torch.zeros((), device=device, dtype=dtype)
    stats = {
        "d19_boundary_point_pull_active": zero,
        "d19_boundary_point_pull_loss": zero,
        "d19_boundary_point_pull_visible_points": zero,
        "d19_boundary_point_pull_responsibility_nonzero_points": zero,
        "d19_boundary_point_pull_responsibility_max": zero,
        "d19_boundary_point_pull_responsibility_visible_mean": zero,
        "d19_boundary_point_pull_candidate_points": zero,
        "d19_boundary_point_pull_weighted_points": zero,
        "d19_boundary_point_pull_row_shift_px": zero,
        "d19_boundary_point_pull_abs_shift_px": zero,
        "d19_boundary_point_pull_pull_px": zero,
        "d19_boundary_point_pull_responsibility_mean": zero,
        "d20_boundary_point_pull_gating_weight": torch.tensor(float(gating_weight), device=device, dtype=dtype),
    }

    # D20: apply gating weight early-out
    if float(gating_weight) <= 0.0:
        return zero, stats

    if points.numel() == 0:
        return zero, stats

    responsibility = sampled_responsibility.to(device=device, dtype=dtype).reshape(-1)
    visible = sampled_visible.to(device=device).bool().reshape(-1)
    point_count = points.shape[0]
    if responsibility.shape[0] != point_count or visible.shape[0] != point_count:
        count = min(point_count, responsibility.shape[0], visible.shape[0])
        responsibility = responsibility[:count]
        visible = visible[:count]
        points_for_loss = points[:count]
    else:
        points_for_loss = points

    visible_points = visible.sum().to(dtype=dtype)
    stats["d19_boundary_point_pull_visible_points"] = visible_points.detach()
    if visible.any():
        visible_responsibility = responsibility[visible]
        stats["d19_boundary_point_pull_responsibility_nonzero_points"] = (visible_responsibility > 0.0).sum().to(dtype=dtype).detach()
        stats["d19_boundary_point_pull_responsibility_max"] = visible_responsibility.max().detach()
        stats["d19_boundary_point_pull_responsibility_visible_mean"] = visible_responsibility.mean().detach()

    row_shift = torch.as_tensor(row_soft_shift_px, device=device, dtype=dtype).reshape(())
    row_abs_shift = row_shift.abs()
    stats["d19_boundary_point_pull_row_shift_px"] = row_shift.detach()
    stats["d19_boundary_point_pull_abs_shift_px"] = row_abs_shift.detach()
    if row_abs_shift.item() < float(min_abs_shift_pixels) or row_abs_shift.item() > float(max_abs_shift_pixels):
        return zero, stats

    candidate = visible & (responsibility > float(responsibility_threshold))
    candidate_points = candidate.sum().to(dtype=dtype)
    stats["d19_boundary_point_pull_candidate_points"] = candidate_points.detach()
    if int(candidate_points.item()) < int(min_points):
        return zero, stats

    candidate_indices = torch.nonzero(candidate, as_tuple=False).reshape(-1)
    if int(candidate_indices.numel()) > int(max_points):
        candidate_resp = responsibility[candidate_indices]
        _, top_order = torch.topk(candidate_resp, int(max_points), largest=True, sorted=False)
        selected = candidate_indices[top_order]
    else:
        selected = candidate_indices

    selected_resp = responsibility[selected].clamp_min(0.0)
    if stopgrad_responsibility:
        selected_resp = selected_resp.detach()
    resp_sum = selected_resp.sum().clamp_min(1e-6)

    points_h = torch.cat([points_for_loss, torch.ones_like(points_for_loss[:, :1])], dim=1)
    full_proj = viewpoint_camera.full_proj_transform.to(device=device, dtype=dtype)
    projected = points_h @ full_proj
    w = projected[:, 3:4]
    valid_w = w.squeeze(-1).abs() > 1e-6
    safe_w = torch.where(valid_w[:, None], w, torch.ones_like(w))
    ndc = projected[:, :3] / safe_w
    selected = selected[valid_w[selected]]
    if selected.numel() < int(min_points):
        return zero, stats
    selected_resp = responsibility[selected].clamp_min(0.0)
    if stopgrad_responsibility:
        selected_resp = selected_resp.detach()
    resp_sum = selected_resp.sum().clamp_min(1e-6)

    current_y_px = (ndc[selected, 1] + 1.0) * 0.5 * (float(image_height) - 1.0)
    shift_sign = torch.sign(row_shift.detach())
    pull_px = torch.clamp(row_abs_shift.detach() * float(shift_scale), max=float(max_pull_pixels))
    target_y_px = current_y_px.detach() - shift_sign * pull_px
    residual = current_y_px - target_y_px
    raw_loss = (selected_resp * residual.square()).sum() / resp_sum
    loss = raw_loss * float(gating_weight)

    stats["d19_boundary_point_pull_active"] = torch.ones((), device=device, dtype=dtype)
    stats["d19_boundary_point_pull_loss"] = loss.detach()
    stats["d19_boundary_point_pull_weighted_points"] = torch.as_tensor(selected.numel(), device=device, dtype=dtype)
    stats["d19_boundary_point_pull_pull_px"] = pull_px.detach()
    stats["d19_boundary_point_pull_responsibility_mean"] = selected_resp.mean().detach()
    return loss, stats


def build_d14_spatial_structure_support_map(
    gt_image,
    weight_map,
    category_masks,
    base_structure_support_map=None,
    sky_prior=None,
    edge_percentile=70.0,
    texture_percentile=60.0,
    texture_window=9,
    support_dilate_pixels=1,
    support_blur_pixels=0,
    roof_sky_boundary_strength=0.35,
    plaque_structure_strength=1.0,
    tiles_eaves_strength=0.75,
    tiles_sky_prior_max=0.35,
    min_mask_pixels=16,
):
    device = gt_image.device
    dtype = gt_image.dtype
    zero = torch.zeros((), device=device, dtype=dtype)
    stats = {
        "d14_spatial_relief_active": torch.ones((), device=device, dtype=dtype),
        "d14_crop_union_pixels": zero,
        "d14_roof_sky_boundary_pixels": zero,
        "d14_plaque_structure_pixels": zero,
        "d14_tiles_eaves_pixels": zero,
        "d14_support_soft_pixels": zero,
        "d14_support_mean": zero,
        "d14_roof_support_mean": zero,
        "d14_plaque_support_mean": zero,
        "d14_tiles_support_mean": zero,
        "d14_tiles_sky_suppressed_pixels": zero,
        "d14_structure_seed_pixels": zero,
    }

    gt_detached = gt_image.detach().to(device=device, dtype=dtype)
    base_support = torch.zeros((1, 1, gt_detached.shape[-2], gt_detached.shape[-1]), device=device, dtype=dtype)
    if base_structure_support_map is not None:
        base_support = _single_channel_bchw(base_structure_support_map.detach(), device, dtype).clamp(0.0, 1.0)
    support_map = base_support.clone()
    if not category_masks:
        return support_map.detach(), stats

    normalized_masks = {}
    crop_union = torch.zeros_like(base_support)
    for category, mask in category_masks.items():
        if mask is None:
            continue
        mask_bchw = _single_channel_bchw(mask, device, dtype).clamp(0.0, 1.0)
        if mask_bchw.shape[-2:] != base_support.shape[-2:]:
            mask_bchw = F.interpolate(mask_bchw, size=base_support.shape[-2:], mode="nearest")
        mask_bchw = (mask_bchw > 0.0).to(dtype=dtype)
        pixels = (mask_bchw > 0.0).sum().to(dtype=dtype)
        if int(pixels.item()) < int(min_mask_pixels):
            continue
        normalized_masks[str(category)] = mask_bchw
        crop_union = torch.maximum(crop_union, mask_bchw)
        if category == "roof_sky_boundary":
            stats["d14_roof_sky_boundary_pixels"] = pixels
        elif category == "plaque_structure":
            stats["d14_plaque_structure_pixels"] = pixels
        elif category == "tiles_eaves":
            stats["d14_tiles_eaves_pixels"] = pixels

    union_bool = crop_union > 0.0
    stats["d14_crop_union_pixels"] = union_bool.sum().to(dtype=dtype)
    if int(stats["d14_crop_union_pixels"].item()) <= 0:
        return support_map.detach(), stats

    _, _, gt_edges = sobel_gradients(gt_detached, grayscale=True)
    gt_edges = _single_channel_bchw(gt_edges, device, dtype).detach()
    edge_values = gt_edges.reshape(-1)
    edge_q = min(max(float(edge_percentile), 0.0), 100.0) / 100.0
    edge_threshold = torch.quantile(edge_values, edge_q)

    window = max(int(texture_window), 1)
    if window % 2 == 0:
        window += 1
    gt_gray = _single_channel_bchw(gt_detached, device, dtype).detach()
    gt_blur = F.avg_pool2d(gt_gray, kernel_size=window, stride=1, padding=window // 2)
    local_texture = F.avg_pool2d(torch.abs(gt_gray - gt_blur), kernel_size=window, stride=1, padding=window // 2).detach()
    texture_q = min(max(float(texture_percentile), 0.0), 100.0) / 100.0
    texture_threshold = torch.quantile(local_texture.reshape(-1), texture_q)
    structure_seed = ((gt_edges >= edge_threshold) | (local_texture >= texture_threshold)).to(dtype=dtype).detach()
    stats["d14_structure_seed_pixels"] = ((structure_seed > 0.0) & union_bool).sum().to(dtype=dtype)

    subject = torch.zeros_like(base_support)
    if weight_map is not None:
        confidence = _single_channel_bchw(weight_map.detach(), device, dtype).clamp(0.0, 1.0)
        if confidence.shape[-2:] != base_support.shape[-2:]:
            confidence = F.interpolate(confidence, size=base_support.shape[-2:], mode="bilinear", align_corners=False).clamp(0.0, 1.0)
        subject = (confidence >= 0.5).to(dtype=dtype)

    category_support = torch.zeros_like(base_support)

    roof_mask = normalized_masks.get("roof_sky_boundary")
    if roof_mask is not None:
        roof_strength = min(max(float(roof_sky_boundary_strength), 0.0), 1.0)
        roof_source = base_support if base_structure_support_map is not None else structure_seed
        roof_support = (roof_mask * roof_source * roof_strength).clamp(0.0, 1.0)
        category_support = torch.maximum(category_support, roof_support)
        stats["d14_roof_support_mean"] = torch.where(
            (roof_mask > 0.0).any(),
            roof_support[roof_mask > 0.0].mean().detach(),
            zero,
        )

    plaque_mask = normalized_masks.get("plaque_structure")
    if plaque_mask is not None:
        plaque_strength = min(max(float(plaque_structure_strength), 0.0), 1.0)
        plaque_source = torch.maximum(base_support, torch.maximum(structure_seed, subject))
        plaque_support = (plaque_mask * plaque_source * plaque_strength).clamp(0.0, 1.0)
        category_support = torch.maximum(category_support, plaque_support)
        stats["d14_plaque_support_mean"] = torch.where(
            (plaque_mask > 0.0).any(),
            plaque_support[plaque_mask > 0.0].mean().detach(),
            zero,
        )

    tiles_mask = normalized_masks.get("tiles_eaves")
    if tiles_mask is not None:
        tiles_strength = min(max(float(tiles_eaves_strength), 0.0), 1.0)
        tiles_source = torch.maximum(base_support, structure_seed)
        tiles_support = (tiles_mask * tiles_source * tiles_strength).clamp(0.0, 1.0)
        if sky_prior is not None:
            sky = _single_channel_bchw(sky_prior.detach(), device, dtype).clamp(0.0, 1.0)
            if sky.shape[-2:] != base_support.shape[-2:]:
                sky = F.interpolate(sky, size=base_support.shape[-2:], mode="bilinear", align_corners=False).clamp(0.0, 1.0)
            suppress_mask = (tiles_mask > 0.0) & (sky > float(tiles_sky_prior_max)) & (structure_seed <= 0.0)
            stats["d14_tiles_sky_suppressed_pixels"] = suppress_mask.sum().to(dtype=dtype)
            tiles_support = torch.where(suppress_mask, torch.zeros_like(tiles_support), tiles_support)
        category_support = torch.maximum(category_support, tiles_support)
        stats["d14_tiles_support_mean"] = torch.where(
            (tiles_mask > 0.0).any(),
            tiles_support[tiles_mask > 0.0].mean().detach(),
            zero,
        )

    category_support = _morphological_pool(category_support, max(int(support_dilate_pixels), 0), "dilate").clamp(0.0, 1.0)
    blur_radius = max(int(support_blur_pixels), 0)
    if blur_radius > 0:
        kernel = blur_radius * 2 + 1
        category_support = F.avg_pool2d(category_support, kernel_size=kernel, stride=1, padding=blur_radius).clamp(0.0, 1.0)
    support_map = torch.where(union_bool, category_support, base_support).clamp(0.0, 1.0).detach()
    stats["d14_support_soft_pixels"] = ((support_map > 0.0) & union_bool).sum().to(dtype=dtype)
    stats["d14_support_mean"] = torch.where(
        union_bool.any(),
        support_map[union_bool].mean().detach(),
        zero,
    )
    return support_map, stats


def build_d15_category_structure_support_maps(
    gt_image,
    weight_map,
    category_masks,
    category_names,
    base_structure_support_map=None,
    sky_prior=None,
    roof_strength=0.35,
    plaque_strength=1.0,
    tiles_strength=0.75,
    roof_edge_percentile=70.0,
    plaque_edge_percentile=65.0,
    plaque_texture_percentile=55.0,
    tiles_edge_percentile=80.0,
    tiles_texture_percentile=101.0,
    texture_window=9,
    support_dilate_pixels=0,
    support_blur_pixels=0,
    tiles_sky_prior_max=0.25,
    min_mask_pixels=16,
):
    device = gt_image.device
    dtype = gt_image.dtype
    categories = [str(category) for category in category_names]
    if not categories:
        raise ValueError("D15 category support requires at least one category")
    zero = torch.zeros((), device=device, dtype=dtype)
    stats = {
        "d15_category_relief_active": torch.ones((), device=device, dtype=dtype),
        "d15_crop_union_pixels": zero,
        "d15_roof_sky_boundary_pixels": zero,
        "d15_plaque_structure_pixels": zero,
        "d15_tiles_eaves_pixels": zero,
        "d15_roof_support_mean": zero,
        "d15_plaque_support_mean": zero,
        "d15_tiles_support_mean": zero,
        "d15_roof_support_pixels": zero,
        "d15_plaque_support_pixels": zero,
        "d15_tiles_support_pixels": zero,
        "d15_tiles_sky_suppressed_pixels": zero,
        "d15_category_support_mean": zero,
        "d15_category_support_soft_pixels": zero,
    }

    gt_detached = gt_image.detach().to(device=device, dtype=dtype)
    height, width = gt_detached.shape[-2], gt_detached.shape[-1]
    base_support = torch.zeros((1, 1, height, width), device=device, dtype=dtype)
    if base_structure_support_map is not None:
        base_support = _single_channel_bchw(base_structure_support_map.detach(), device, dtype).clamp(0.0, 1.0)
        if base_support.shape[-2:] != (height, width):
            base_support = F.interpolate(base_support, size=(height, width), mode="bilinear", align_corners=False).clamp(0.0, 1.0)

    support_maps = torch.zeros((1, len(categories), height, width), device=device, dtype=dtype)
    if not category_masks:
        return support_maps.detach(), stats

    normalized_masks = {}
    crop_union = torch.zeros_like(base_support)
    for category, mask in category_masks.items():
        if mask is None:
            continue
        category = str(category)
        mask_bchw = _single_channel_bchw(mask, device, dtype).clamp(0.0, 1.0)
        if mask_bchw.shape[-2:] != (height, width):
            mask_bchw = F.interpolate(mask_bchw, size=(height, width), mode="nearest")
        mask_bchw = (mask_bchw > 0.0).to(dtype=dtype)
        pixels = (mask_bchw > 0.0).sum().to(dtype=dtype)
        if int(pixels.item()) < int(min_mask_pixels):
            continue
        normalized_masks[category] = mask_bchw
        crop_union = torch.maximum(crop_union, mask_bchw)
        if category == "roof_sky_boundary":
            stats["d15_roof_sky_boundary_pixels"] = pixels
        elif category == "plaque_structure":
            stats["d15_plaque_structure_pixels"] = pixels
        elif category == "tiles_eaves":
            stats["d15_tiles_eaves_pixels"] = pixels

    union_bool = crop_union > 0.0
    stats["d15_crop_union_pixels"] = union_bool.sum().to(dtype=dtype)
    if int(stats["d15_crop_union_pixels"].item()) <= 0:
        return support_maps.detach(), stats

    _, _, gt_edges = sobel_gradients(gt_detached, grayscale=True)
    gt_edges = _single_channel_bchw(gt_edges, device, dtype).detach()
    edge_values = gt_edges.reshape(-1)

    def _edge_seed(percentile):
        q = min(max(float(percentile), 0.0), 100.0) / 100.0
        return (gt_edges >= torch.quantile(edge_values, q)).to(dtype=dtype).detach()

    window = max(int(texture_window), 1)
    if window % 2 == 0:
        window += 1
    gt_gray = _single_channel_bchw(gt_detached, device, dtype).detach()
    gt_blur = F.avg_pool2d(gt_gray, kernel_size=window, stride=1, padding=window // 2)
    local_texture = F.avg_pool2d(torch.abs(gt_gray - gt_blur), kernel_size=window, stride=1, padding=window // 2).detach()

    def _texture_seed(percentile):
        if float(percentile) > 100.0:
            return torch.zeros_like(base_support)
        q = min(max(float(percentile), 0.0), 100.0) / 100.0
        return (local_texture >= torch.quantile(local_texture.reshape(-1), q)).to(dtype=dtype).detach()

    roof_edge_seed = _edge_seed(roof_edge_percentile)
    plaque_edge_seed = _edge_seed(plaque_edge_percentile)
    plaque_texture_seed = _texture_seed(plaque_texture_percentile)
    tiles_edge_seed = _edge_seed(tiles_edge_percentile)
    tiles_texture_seed = _texture_seed(tiles_texture_percentile)

    subject = torch.zeros_like(base_support)
    if weight_map is not None:
        confidence = _single_channel_bchw(weight_map.detach(), device, dtype).clamp(0.0, 1.0)
        if confidence.shape[-2:] != (height, width):
            confidence = F.interpolate(confidence, size=(height, width), mode="bilinear", align_corners=False).clamp(0.0, 1.0)
        subject = (confidence >= 0.5).to(dtype=dtype)

    sky = None
    if sky_prior is not None:
        sky = _single_channel_bchw(sky_prior.detach(), device, dtype).clamp(0.0, 1.0)
        if sky.shape[-2:] != (height, width):
            sky = F.interpolate(sky, size=(height, width), mode="bilinear", align_corners=False).clamp(0.0, 1.0)

    for channel, category in enumerate(categories):
        mask = normalized_masks.get(category)
        if mask is None:
            continue
        if category == "roof_sky_boundary":
            source = torch.maximum(base_support, roof_edge_seed)
            support = (mask * source * min(max(float(roof_strength), 0.0), 1.0)).clamp(0.0, 1.0)
            stats["d15_roof_support_mean"] = torch.where((mask > 0.0).any(), support[mask > 0.0].mean().detach(), zero)
            stats["d15_roof_support_pixels"] = ((support > 0.0) & (mask > 0.0)).sum().to(dtype=dtype)
        elif category == "plaque_structure":
            source = torch.maximum(base_support, torch.maximum(plaque_edge_seed, torch.maximum(plaque_texture_seed, subject)))
            support = (mask * source * min(max(float(plaque_strength), 0.0), 1.0)).clamp(0.0, 1.0)
            stats["d15_plaque_support_mean"] = torch.where((mask > 0.0).any(), support[mask > 0.0].mean().detach(), zero)
            stats["d15_plaque_support_pixels"] = ((support > 0.0) & (mask > 0.0)).sum().to(dtype=dtype)
        elif category == "tiles_eaves":
            source = torch.maximum(base_support, torch.maximum(tiles_edge_seed, tiles_texture_seed))
            support = (mask * source * min(max(float(tiles_strength), 0.0), 1.0)).clamp(0.0, 1.0)
            if sky is not None:
                suppress_mask = (mask > 0.0) & (sky > float(tiles_sky_prior_max)) & (tiles_edge_seed <= 0.0)
                stats["d15_tiles_sky_suppressed_pixels"] = suppress_mask.sum().to(dtype=dtype)
                support = torch.where(suppress_mask, torch.zeros_like(support), support)
            stats["d15_tiles_support_mean"] = torch.where((mask > 0.0).any(), support[mask > 0.0].mean().detach(), zero)
            stats["d15_tiles_support_pixels"] = ((support > 0.0) & (mask > 0.0)).sum().to(dtype=dtype)
        else:
            support = torch.zeros_like(base_support)
        support_maps[:, channel:channel + 1] = support

    support_maps = _morphological_pool(support_maps, max(int(support_dilate_pixels), 0), "dilate").clamp(0.0, 1.0)
    blur_radius = max(int(support_blur_pixels), 0)
    if blur_radius > 0:
        kernel = blur_radius * 2 + 1
        support_maps = F.avg_pool2d(support_maps, kernel_size=kernel, stride=1, padding=blur_radius).clamp(0.0, 1.0)
    crop_union_channels = union_bool.expand_as(support_maps)
    stats["d15_category_support_soft_pixels"] = ((support_maps > 0.0) & crop_union_channels).sum().to(dtype=dtype)
    stats["d15_category_support_mean"] = torch.where(
        crop_union_channels.any(),
        support_maps[crop_union_channels].mean().detach(),
        zero,
    )
    return support_maps.detach(), stats


def _morphological_pool(mask, radius, mode):
    radius = int(radius)
    if radius <= 0:
        return mask
    kernel_size = radius * 2 + 1
    if mode == "dilate":
        return F.max_pool2d(mask, kernel_size=kernel_size, stride=1, padding=radius)
    if mode == "erode":
        return -F.max_pool2d(-mask, kernel_size=kernel_size, stride=1, padding=radius)
    raise ValueError(f"Unknown morphology mode: {mode}")


def build_gabor_confidence_map(
    weight_map,
    subject_threshold=0.5,
    erode_pixels=5,
    exclusion_pixels=7,
    mode="hard",
    soft_width=0.15,
    soft_floor=0.05,
    soft_dilate_pixels=3,
    structure_image=None,
    structure_gate=False,
    structure_weight=1.0,
    structure_threshold=0.20,
    structure_width=0.30,
    structure_floor=0.25,
    structure_dilate_pixels=1,
    asym_boundary=False,
    inside_band_weight=1.0,
    outside_band_weight=1.0,
    shell_inner_pixels=7,
    shell_outer_pixels=24,
    shell_strength=0.25,
    shell_floor=0.70,
    shell_blur_pixels=3,
):
    if weight_map is None:
        return None
    confidence = _single_channel_bchw(weight_map.detach(), weight_map.device, weight_map.dtype)
    threshold = min(max(float(subject_threshold), 0.0), 1.0)
    subject = (confidence >= threshold).to(dtype=confidence.dtype)
    if subject.sum() <= 0:
        return None

    eroded = _morphological_pool(subject, erode_pixels, "erode")
    if exclusion_pixels > 0:
        interior = _morphological_pool(subject, exclusion_pixels, "erode")
        eroded = (eroded * interior).clamp(0.0, 1.0)

    confidence_mode = str(mode).lower()
    if confidence_mode in ("hard", "binary"):
        if eroded.sum() <= 0:
            return None
        subject_map = eroded
    elif confidence_mode in ("soft", "continuous"):
        raw = confidence.clamp(0.0, 1.0)
        support = _morphological_pool(subject, soft_dilate_pixels, "dilate")
        boundary = (support - eroded).clamp(0.0, 1.0)
        width = max(float(soft_width), 0.0)
        low = max(threshold - width, 0.0)
        if threshold <= low:
            ramp = (raw >= threshold).to(dtype=confidence.dtype)
            eligible = ramp
        else:
            progress = ((raw - low) / (threshold - low)).clamp(0.0, 1.0)
            ramp = progress * progress * (3.0 - 2.0 * progress)
            eligible = (raw >= low).to(dtype=confidence.dtype) if low > 0 else (raw > 0).to(dtype=confidence.dtype)
        floor = min(max(float(soft_floor), 0.0), 1.0)
        soft_value = eligible * (floor + (1.0 - floor) * ramp)
        if asym_boundary:
            inside_weight = min(max(float(inside_band_weight), 0.0), 1.0)
            outside_weight = min(max(float(outside_band_weight), 0.0), 1.0)
            core = eroded
            inside_band = (subject - core).clamp(0.0, 1.0)
            outside_band = (support - subject).clamp(0.0, 1.0)
            subject_map = torch.maximum(
                torch.maximum(core, inside_band * inside_weight * soft_value),
                outside_band * outside_weight * soft_value,
            ).clamp(0.0, 1.0)
        else:
            soft_band = boundary * soft_value
            subject_map = torch.maximum(eroded, soft_band).clamp(0.0, 1.0)
        if subject_map.sum() <= 0:
            return None
    elif confidence_mode in ("shell_soft", "soft_shell", "boundary_shell"):
        raw = confidence.clamp(0.0, 1.0)
        base_support = _morphological_pool(subject, soft_dilate_pixels, "dilate")
        base_boundary = (base_support - eroded).clamp(0.0, 1.0)
        width = max(float(soft_width), 0.0)
        low = max(threshold - width, 0.0)
        if threshold <= low:
            ramp = (raw >= threshold).to(dtype=confidence.dtype)
            eligible = ramp
        else:
            progress = ((raw - low) / (threshold - low)).clamp(0.0, 1.0)
            ramp = progress * progress * (3.0 - 2.0 * progress)
            eligible = (raw >= low).to(dtype=confidence.dtype) if low > 0 else (raw > 0).to(dtype=confidence.dtype)
        floor = min(max(float(soft_floor), 0.0), 1.0)
        soft_value = eligible * (floor + (1.0 - floor) * ramp)
        base_map = torch.maximum(eroded, base_boundary * soft_value).clamp(0.0, 1.0)

        shell_core = _morphological_pool(subject, shell_inner_pixels, "erode").clamp(0.0, 1.0)
        shell_support = _morphological_pool(subject, shell_outer_pixels, "dilate").clamp(0.0, 1.0)
        profile = (shell_support - shell_core).clamp(0.0, 1.0)
        blur_pixels = int(shell_blur_pixels)
        if blur_pixels > 0:
            kernel_size = blur_pixels * 2 + 1
            profile = F.avg_pool2d(profile, kernel_size=kernel_size, stride=1, padding=blur_pixels).clamp(0.0, 1.0)
        profile = (profile * base_map * (1.0 - shell_core)).clamp(0.0, 1.0)
        strength = min(max(float(shell_strength), 0.0), 1.0)
        shell_min = min(max(float(shell_floor), 0.0), 1.0)
        shell_factor = (1.0 - strength * profile).clamp(shell_min, 1.0)
        subject_map = torch.maximum(base_map * shell_factor, shell_core).clamp(0.0, 1.0)
        if subject_map.sum() <= 0:
            return None
    else:
        raise ValueError(f"Unknown gabor_confidence_mode: {mode}")

    if not structure_gate or structure_image is None:
        return subject_map.detach()

    _, _, edge_mag = sobel_gradients(
        structure_image.detach().to(device=subject_map.device, dtype=subject_map.dtype),
        grayscale=True,
    )
    edge_mag = _single_channel_bchw(edge_mag, subject_map.device, subject_map.dtype)
    edge_norm = edge_mag / edge_mag.max().clamp_min(1e-6)
    struct_threshold = min(max(float(structure_threshold), 0.0), 1.0)
    struct_width = max(float(structure_width), 0.0)
    if struct_width <= 0:
        edge_structure_weight = (edge_norm >= struct_threshold).to(dtype=subject_map.dtype)
    else:
        progress = ((edge_norm - struct_threshold) / struct_width).clamp(0.0, 1.0)
        edge_structure_weight = progress * progress * (3.0 - 2.0 * progress)
    edge_structure_weight = _morphological_pool(edge_structure_weight, structure_dilate_pixels, "dilate")
    if edge_structure_weight.shape[-2:] != subject_map.shape[-2:]:
        edge_structure_weight = F.interpolate(edge_structure_weight, size=subject_map.shape[-2:], mode="bilinear", align_corners=False)
    struct_floor = min(max(float(structure_floor), 0.0), 1.0)
    structure_map = struct_floor + (1.0 - struct_floor) * edge_structure_weight.clamp(0.0, 1.0)
    mix = min(max(float(structure_weight), 0.0), 1.0)
    structure_reweight = 1.0 - mix + mix * structure_map
    return (subject_map * structure_reweight).clamp(0.0, 1.0).detach()


def build_sky_band_prior(
    gt_image,
    weight_map,
    weight_threshold=0.5,
    lowconf_threshold=0.5,
    outer_pixels=48,
    edge_percentile=70.0,
    edge_dilate_pixels=2,
    low_edge_percentile=60.0,
    texture_window=9,
    texture_percentile=60.0,
    variant="legacy",
    inner_pixels=0,
    subject_protect_pixels=0,
    structure_protect_percentile=100.0,
    structure_protect_dilate_pixels=0,
    texture_protect_percentile=100.0,
    texture_protect_dilate_pixels=0,
    prior_open_pixels=0,
    prior_max_frac=0.0,
    return_d3_protect_map=False,
    d3_protect_dilate_pixels=3,
    d3_protect_blur_pixels=1,
    d3_protect_strength=0.5,
    return_structure_support_map=False,
    structure_support_dilate_pixels=0,
    structure_support_blur_pixels=0,
    structure_support_source="protect_seed",
    structure_support_edge_min_percentile=-1.0,
    structure_support_texture_min_percentile=-1.0,
):
    device = gt_image.device
    dtype = gt_image.dtype
    zero = torch.zeros((), device=device, dtype=dtype)
    stats = {
        "sky_band_prior_pixels": zero,
        "sky_band_prior_frac": zero,
        "sky_band_edge_protected_pixels": zero,
        "sky_band_texture_rejected_pixels": zero,
        "sky_band_inner_protected_pixels": zero,
        "sky_band_subject_protected_pixels": zero,
        "sky_band_structure_protected_pixels": zero,
        "sky_band_texture_protected_pixels": zero,
        "sky_band_prior_open_removed_pixels": zero,
        "sky_band_prior_over_max": zero,
        "sky_band_prior_over_max_ratio": zero,
        "sky_band_d3_protect_seed_pixels": zero,
        "sky_band_d3_protect_soft_pixels": zero,
        "sky_band_d3_protect_on_prior_sum": zero,
        "sky_band_d3_protect_on_prior_frac": zero,
        "sky_band_d3_protect_mean": zero,
        "sky_band_structure_support_seed_pixels": zero,
        "sky_band_structure_support_soft_pixels": zero,
        "sky_band_structure_support_mean": zero,
        "sky_band_structure_support_on_prior_frac": zero,
        "sky_band_structure_support_source_edge_band": zero,
        "sky_band_structure_support_source_protect_seed": zero,
        "sky_band_structure_support_edge_seed_pixels": zero,
        "sky_band_structure_support_edge_threshold": zero,
        "sky_band_structure_support_texture_threshold": zero,
        "sky_band_structure_support_texture_gated_pixels": zero,
        "sky_band_structure_support_soft_frac": zero,
    }
    d3_protect_map = None
    structure_support_map = None

    def _prior_return(prior_value):
        result = [prior_value, stats]
        if return_d3_protect_map:
            result.append(d3_protect_map)
        if return_structure_support_map:
            result.append(structure_support_map)
        return tuple(result)

    if weight_map is None:
        return _prior_return(None)
    if variant not in ("legacy", "d3_safe"):
        raise ValueError(f"Unknown sky_band_variant: {variant}")

    confidence = _single_channel_bchw(weight_map.detach(), device, dtype).clamp(0.0, 1.0)
    gt_detached = gt_image.detach().to(device=device, dtype=dtype)
    subject = (confidence >= min(max(float(weight_threshold), 0.0), 1.0)).to(dtype=dtype)
    lowconf = (confidence < min(max(float(lowconf_threshold), 0.0), 1.0)).to(dtype=dtype)
    lowconf_bool = lowconf > 0.0
    if int(lowconf_bool.sum().item()) <= 0:
        return _prior_return(lowconf.detach())

    _, _, gt_edges = sobel_gradients(gt_detached, grayscale=True)
    gt_edges = _single_channel_bchw(gt_edges, device, dtype).detach()
    edge_values = gt_edges[lowconf_bool]
    edge_q = min(max(float(edge_percentile), 0.0), 100.0) / 100.0
    low_edge_q = min(max(float(low_edge_percentile), 0.0), 100.0) / 100.0
    edge_threshold = torch.quantile(edge_values, edge_q)
    low_edge_threshold = torch.quantile(edge_values, low_edge_q)
    edge_protect = (gt_edges > edge_threshold).to(dtype=dtype)
    edge_protect = _morphological_pool(edge_protect, max(int(edge_dilate_pixels), 0), "dilate").clamp(0.0, 1.0).detach()
    low_edge = (gt_edges <= low_edge_threshold).to(dtype=dtype).detach()

    window = max(int(texture_window), 1)
    if window % 2 == 0:
        window += 1
    gt_gray = _single_channel_bchw(gt_detached, device, dtype).detach()
    gt_blur = F.avg_pool2d(gt_gray, kernel_size=window, stride=1, padding=window // 2)
    local_texture = F.avg_pool2d(torch.abs(gt_gray - gt_blur), kernel_size=window, stride=1, padding=window // 2).detach()
    texture_values = local_texture[lowconf_bool]
    texture_q = min(max(float(texture_percentile), 0.0), 100.0) / 100.0
    texture_threshold = torch.quantile(texture_values, texture_q)
    low_texture = (local_texture <= texture_threshold).to(dtype=dtype).detach()

    near_subject = _morphological_pool(subject, max(int(outer_pixels), 0), "dilate").clamp(0.0, 1.0)
    outside_subject = (1.0 - subject).clamp(0.0, 1.0)
    if variant == "legacy":
        prior = (lowconf * near_subject * outside_subject * low_edge * low_texture * (1.0 - edge_protect)).clamp(0.0, 1.0).detach()
    else:
        inner = _morphological_pool(subject, max(int(inner_pixels), 0), "dilate").clamp(0.0, 1.0)
        subject_protect = _morphological_pool(subject, max(int(subject_protect_pixels), 0), "dilate").clamp(0.0, 1.0)
        candidate_band = (near_subject * (1.0 - inner) * (1.0 - subject_protect)).clamp(0.0, 1.0)
        structure_q = min(max(float(structure_protect_percentile), 0.0), 100.0) / 100.0
        structure_threshold = torch.quantile(edge_values, structure_q)
        structure_protect = (gt_edges > structure_threshold).to(dtype=dtype)
        structure_protect = _morphological_pool(structure_protect, max(int(structure_protect_dilate_pixels), 0), "dilate").clamp(0.0, 1.0).detach()
        texture_protect_q = min(max(float(texture_protect_percentile), 0.0), 100.0) / 100.0
        texture_protect_threshold = torch.quantile(texture_values, texture_protect_q)
        texture_protect = (local_texture > texture_protect_threshold).to(dtype=dtype)
        texture_protect = _morphological_pool(texture_protect, max(int(texture_protect_dilate_pixels), 0), "dilate").clamp(0.0, 1.0).detach()
        prior = (lowconf * candidate_band * low_edge * low_texture * (1.0 - edge_protect) * (1.0 - structure_protect) * (1.0 - texture_protect)).clamp(0.0, 1.0).detach()
        prior_before_open = prior
        open_radius = max(int(prior_open_pixels), 0)
        if open_radius > 0:
            prior = _morphological_pool(prior, open_radius, "erode")
            prior = _morphological_pool(prior, open_radius, "dilate").clamp(0.0, 1.0).detach()
        protect_seed = torch.maximum(edge_protect, torch.maximum(structure_protect, texture_protect))
        protect_seed = (protect_seed * lowconf * candidate_band).clamp(0.0, 1.0).detach()
        if return_d3_protect_map:
            soft = _morphological_pool(
                protect_seed,
                max(int(d3_protect_dilate_pixels), 0),
                "dilate",
            ).clamp(0.0, 1.0)
            blur_radius = max(int(d3_protect_blur_pixels), 0)
            if blur_radius > 0:
                kernel = blur_radius * 2 + 1
                soft = F.avg_pool2d(soft, kernel_size=kernel, stride=1, padding=blur_radius).clamp(0.0, 1.0)
            strength = min(max(float(d3_protect_strength), 0.0), 1.0)
            d3_protect_map = (soft * lowconf * candidate_band * strength).clamp(0.0, 1.0).detach()
            prior_sum = prior.sum().detach()
            protect_on_prior_sum = (d3_protect_map * prior).sum().detach()
            stats["sky_band_d3_protect_seed_pixels"] = (protect_seed > 0.0).sum().to(dtype=dtype)
            stats["sky_band_d3_protect_soft_pixels"] = (d3_protect_map > 0.0).sum().to(dtype=dtype)
            stats["sky_band_d3_protect_on_prior_sum"] = protect_on_prior_sum
            stats["sky_band_d3_protect_on_prior_frac"] = protect_on_prior_sum / prior_sum.clamp_min(1e-6)
            stats["sky_band_d3_protect_mean"] = d3_protect_map.mean().detach()
        if return_structure_support_map:
            support_source = str(structure_support_source)
            if support_source not in ("protect_seed", "edge_band"):
                raise ValueError(f"Unknown sky_densify_risk_structure_support_source: {support_source}")
            support_seed = protect_seed
            stats["sky_band_structure_support_source_protect_seed"] = torch.ones((), device=device, dtype=dtype)
            if support_source == "edge_band":
                stats["sky_band_structure_support_source_protect_seed"] = zero
                stats["sky_band_structure_support_source_edge_band"] = torch.ones((), device=device, dtype=dtype)
                support_seed = torch.zeros_like(protect_seed)
                if variant == "d3_safe":
                    support_edge_percentile = float(structure_support_edge_min_percentile)
                    if support_edge_percentile >= 0.0:
                        support_edge_q = min(max(support_edge_percentile, 0.0), 100.0) / 100.0
                        support_edge_threshold = torch.quantile(edge_values, support_edge_q)
                    else:
                        support_edge_threshold = low_edge_threshold
                    edge_seed = (gt_edges >= support_edge_threshold).to(dtype=dtype)
                    support_seed = (edge_seed * lowconf * candidate_band).clamp(0.0, 1.0).detach()
                    stats["sky_band_structure_support_edge_threshold"] = support_edge_threshold.detach()
                    stats["sky_band_structure_support_edge_seed_pixels"] = (support_seed > 0.0).sum().to(dtype=dtype)
                    support_texture_percentile = float(structure_support_texture_min_percentile)
                    if support_texture_percentile >= 0.0:
                        support_texture_q = min(max(support_texture_percentile, 0.0), 100.0) / 100.0
                        support_texture_threshold = torch.quantile(texture_values, support_texture_q)
                        texture_keep = (local_texture >= support_texture_threshold).to(dtype=dtype)
                        support_seed = (support_seed * texture_keep).clamp(0.0, 1.0).detach()
                        stats["sky_band_structure_support_texture_threshold"] = support_texture_threshold.detach()
                        stats["sky_band_structure_support_texture_gated_pixels"] = (support_seed > 0.0).sum().to(dtype=dtype)
            structure_support_map = _morphological_pool(
                support_seed,
                max(int(structure_support_dilate_pixels), 0),
                "dilate",
            ).clamp(0.0, 1.0)
            support_blur_radius = max(int(structure_support_blur_pixels), 0)
            if support_blur_radius > 0:
                kernel = support_blur_radius * 2 + 1
                structure_support_map = F.avg_pool2d(structure_support_map, kernel_size=kernel, stride=1, padding=support_blur_radius).clamp(0.0, 1.0)
            structure_support_map = structure_support_map.detach()
            prior_sum = prior.sum().detach()
            support_on_prior_sum = (structure_support_map * prior).sum().detach()
            stats["sky_band_structure_support_seed_pixels"] = (support_seed > 0.0).sum().to(dtype=dtype)
            stats["sky_band_structure_support_soft_pixels"] = (structure_support_map > 0.0).sum().to(dtype=dtype)
            stats["sky_band_structure_support_mean"] = structure_support_map.mean().detach()
            stats["sky_band_structure_support_on_prior_frac"] = support_on_prior_sum / prior_sum.clamp_min(1e-6)
            stats["sky_band_structure_support_soft_frac"] = (structure_support_map > 0.0).to(dtype=dtype).mean().detach()
        stats["sky_band_inner_protected_pixels"] = ((inner > 0.0) & lowconf_bool).sum().to(dtype=dtype)
        stats["sky_band_subject_protected_pixels"] = ((subject_protect > 0.0) & lowconf_bool).sum().to(dtype=dtype)
        stats["sky_band_structure_protected_pixels"] = ((structure_protect > 0.0) & lowconf_bool).sum().to(dtype=dtype)
        stats["sky_band_texture_protected_pixels"] = ((texture_protect > 0.0) & lowconf_bool).sum().to(dtype=dtype)
        stats["sky_band_prior_open_removed_pixels"] = ((prior_before_open > 0.0) & (prior <= 0.0)).sum().to(dtype=dtype)

    total_pixels = torch.as_tensor(float(prior.numel()), device=device, dtype=dtype).clamp_min(1.0)
    stats["sky_band_prior_pixels"] = (prior > 0.0).sum().to(dtype=dtype)
    stats["sky_band_prior_frac"] = prior.sum() / total_pixels
    stats["sky_band_edge_protected_pixels"] = ((edge_protect > 0.0) & lowconf_bool).sum().to(dtype=dtype)
    stats["sky_band_texture_rejected_pixels"] = ((low_texture <= 0.0) & lowconf_bool).sum().to(dtype=dtype)
    max_frac = float(prior_max_frac)
    if max_frac > 0.0:
        max_frac_tensor = torch.as_tensor(max_frac, device=device, dtype=dtype)
        stats["sky_band_prior_over_max_ratio"] = stats["sky_band_prior_frac"] / max_frac_tensor.clamp_min(1e-6)
        if stats["sky_band_prior_frac"] > max_frac:
            stats["sky_band_prior_over_max"] = torch.ones((), device=device, dtype=dtype)
    return _prior_return(prior)


def sky_band_energy_regularization(
    gabors,
    viewpoint_camera,
    visibility_filter,
    sky_prior,
    min_bands=1,
    min_pixels=16,
    min_points=16,
    max_point_frac=0.02,
    alpha_start=0.75,
    alpha_end=1.75,
    cap_mode="skip",
    cap_scale_floor=0.0,
    protect_map=None,
    protect_threshold=0.05,
    protect_dilate_pixels=0,
    frequency_cutoff=0.125,
):
    weights = gabors.get_weights_for_frequency_angle
    device = weights.device
    dtype = weights.dtype
    zero = weights.sum() * 0.0
    stats = {
        "sky_band_prior_pixels": torch.zeros((), device=device, dtype=dtype),
        "sky_band_prior_frac": torch.zeros((), device=device, dtype=dtype),
        "sky_band_sampled_points": torch.zeros((), device=device, dtype=dtype),
        "sky_band_sampled_point_frac": torch.zeros((), device=device, dtype=dtype),
        "sky_band_energy_mean": torch.zeros((), device=device, dtype=dtype),
        "sky_band_loss": torch.zeros((), device=device, dtype=dtype),
        "sky_band_capped": torch.zeros((), device=device, dtype=dtype),
        "sky_band_cap_scale": torch.ones((), device=device, dtype=dtype),
        "sky_band_overcap_ratio": torch.zeros((), device=device, dtype=dtype),
        "sky_band_active_point_frac": torch.zeros((), device=device, dtype=dtype),
        "sky_band_w05_protect_active": torch.zeros((), device=device, dtype=dtype),
        "sky_band_w05_protect_sampled_points": torch.zeros((), device=device, dtype=dtype),
        "sky_band_w05_protect_sampled_point_frac": torch.zeros((), device=device, dtype=dtype),
        "sky_band_w05_protect_removed_prior_mean": torch.zeros((), device=device, dtype=dtype),
        "sky_band_w05_protect_remaining_prior_mean": torch.zeros((), device=device, dtype=dtype),
        "sky_band_w05_protect_sampled_mean": torch.zeros((), device=device, dtype=dtype),
        "sky_band_w05_protect_on_prior_mean": torch.zeros((), device=device, dtype=dtype),
        "sky_band_w05_prior_sum_before": torch.zeros((), device=device, dtype=dtype),
        "sky_band_w05_prior_sum_after": torch.zeros((), device=device, dtype=dtype),
        "sky_band_w05_removed_prior_sum": torch.zeros((), device=device, dtype=dtype),
        "sky_band_w05_protected_prior_sum": torch.zeros((), device=device, dtype=dtype),
        "sky_band_w05_protected_prior_frac": torch.zeros((), device=device, dtype=dtype),
        "sky_band_protect_active": torch.zeros((), device=device, dtype=dtype),
        "sky_band_protect_sampled_points": torch.zeros((), device=device, dtype=dtype),
        "sky_band_protect_sampled_point_frac": torch.zeros((), device=device, dtype=dtype),
        "sky_band_protect_removed_prior_mean": torch.zeros((), device=device, dtype=dtype),
        "sky_band_protect_remaining_prior_mean": torch.zeros((), device=device, dtype=dtype),
        "sky_band_protect_sampled_mean": torch.zeros((), device=device, dtype=dtype),
        "sky_band_protect_on_prior_mean": torch.zeros((), device=device, dtype=dtype),
        "sky_band_protect_prior_sum_before": torch.zeros((), device=device, dtype=dtype),
        "sky_band_protect_prior_sum_after": torch.zeros((), device=device, dtype=dtype),
        "sky_band_protect_removed_prior_sum": torch.zeros((), device=device, dtype=dtype),
        "sky_band_protect_protected_prior_sum": torch.zeros((), device=device, dtype=dtype),
        "sky_band_protect_protected_prior_frac": torch.zeros((), device=device, dtype=dtype),
    }
    if cap_mode not in ("skip", "soft_scale"):
        raise ValueError(f"Unknown sky_band_cap_mode: {cap_mode}")
    if sky_prior is None or weights.numel() == 0:
        return zero, stats

    prior = _single_channel_bchw(sky_prior.detach(), device, dtype).clamp(0.0, 1.0)
    prior_pixels = (prior > 0.0).sum().to(dtype=dtype)
    stats["sky_band_prior_pixels"] = prior_pixels
    stats["sky_band_prior_frac"] = prior.sum() / torch.as_tensor(float(prior.numel()), device=device, dtype=dtype).clamp_min(1.0)
    if prior_pixels < int(min_pixels):
        return zero, stats

    points = gabors.get_xyz.detach()
    points_h = torch.cat([points, torch.ones_like(points[:, :1])], dim=1)
    full_proj = viewpoint_camera.full_proj_transform.to(device=device, dtype=dtype)
    projected = points_h @ full_proj
    w = projected[:, 3:4]
    valid_w = w.squeeze(-1).abs() > 1e-6
    safe_w = torch.where(valid_w[:, None], w, torch.ones_like(w))
    ndc = projected[:, :3] / safe_w
    inside = valid_w & (ndc[:, 0] >= -1.0) & (ndc[:, 0] <= 1.0) & (ndc[:, 1] >= -1.0) & (ndc[:, 1] <= 1.0)
    if visibility_filter is not None:
        visible = visibility_filter.detach().to(device=device).bool() & inside
    else:
        visible = inside
    if int(visible.sum().item()) <= 0:
        return zero, stats

    grid = ndc[:, :2].view(1, -1, 1, 2)
    visible_float = visible.to(dtype=dtype)
    sampled_prior = F.grid_sample(prior, grid, mode="bilinear", padding_mode="zeros", align_corners=True).reshape(-1)
    sampled_prior = (sampled_prior * visible_float).clamp(0.0, 1.0).detach()
    num_points = torch.as_tensor(float(weights.shape[0]), device=device, dtype=dtype).clamp_min(1.0)
    if protect_map is not None:
        protect = _single_channel_bchw(protect_map.detach(), device, dtype).clamp(0.0, 1.0)
        protect_radius = max(int(protect_dilate_pixels), 0)
        if protect_radius > 0:
            protect = _morphological_pool(protect, protect_radius, "dilate").clamp(0.0, 1.0)
        sampled_protect = F.grid_sample(protect, grid, mode="bilinear", padding_mode="zeros", align_corners=True).reshape(-1)
        sampled_protect = (sampled_protect * visible_float).clamp(0.0, 1.0).detach()
        threshold = min(max(float(protect_threshold), 0.0), 1.0)
        sampled_protect = ((sampled_protect - threshold) / max(1.0 - threshold, 1e-6)).clamp(0.0, 1.0).detach()
        sampled_prior_before_protect = sampled_prior
        sampled_prior = (sampled_prior * (1.0 - sampled_protect)).clamp(0.0, 1.0).detach()
        sampled_prior = torch.where(sampled_prior > 1e-6, sampled_prior, torch.zeros_like(sampled_prior))
        removed_prior = (sampled_prior_before_protect - sampled_prior).clamp_min(0.0)
        prior_sum_before = sampled_prior_before_protect.sum().detach()
        prior_sum_after = sampled_prior.sum().detach()
        removed_prior_sum = removed_prior.sum().detach()
        protected_prior_sum = (sampled_prior_before_protect * sampled_protect).sum().detach()
        protect_points = (sampled_protect > 0.0).sum().to(dtype=dtype)
        prior_active = sampled_prior_before_protect > 0.0
        stats["sky_band_w05_protect_active"] = torch.ones((), device=device, dtype=dtype)
        stats["sky_band_w05_protect_sampled_points"] = protect_points
        stats["sky_band_w05_protect_sampled_point_frac"] = protect_points / num_points
        stats["sky_band_w05_protect_removed_prior_mean"] = removed_prior.mean().detach()
        stats["sky_band_w05_protect_remaining_prior_mean"] = sampled_prior.mean().detach()
        stats["sky_band_w05_protect_sampled_mean"] = sampled_protect.mean().detach()
        stats["sky_band_w05_protect_on_prior_mean"] = torch.where(
            prior_active.any(),
            sampled_protect[prior_active].mean().detach(),
            torch.zeros((), device=device, dtype=dtype),
        )
        protected_prior_frac = protected_prior_sum / prior_sum_before.clamp_min(1e-6)
        stats["sky_band_w05_prior_sum_before"] = prior_sum_before
        stats["sky_band_w05_prior_sum_after"] = prior_sum_after
        stats["sky_band_w05_removed_prior_sum"] = removed_prior_sum
        stats["sky_band_w05_protected_prior_sum"] = protected_prior_sum
        stats["sky_band_w05_protected_prior_frac"] = protected_prior_frac
        stats["sky_band_protect_active"] = torch.ones((), device=device, dtype=dtype)
        stats["sky_band_protect_sampled_points"] = protect_points
        stats["sky_band_protect_sampled_point_frac"] = protect_points / num_points
        stats["sky_band_protect_removed_prior_mean"] = removed_prior.mean().detach()
        stats["sky_band_protect_remaining_prior_mean"] = sampled_prior.mean().detach()
        stats["sky_band_protect_sampled_mean"] = sampled_protect.mean().detach()
        stats["sky_band_protect_on_prior_mean"] = stats["sky_band_w05_protect_on_prior_mean"]
        stats["sky_band_protect_prior_sum_before"] = prior_sum_before
        stats["sky_band_protect_prior_sum_after"] = prior_sum_after
        stats["sky_band_protect_removed_prior_sum"] = removed_prior_sum
        stats["sky_band_protect_protected_prior_sum"] = protected_prior_sum
        stats["sky_band_protect_protected_prior_frac"] = protected_prior_frac
    sampled_points = (sampled_prior > 0.0).sum().to(dtype=dtype)
    sampled_frac = sampled_points / num_points
    stats["sky_band_sampled_points"] = sampled_points
    stats["sky_band_sampled_point_frac"] = sampled_frac
    stats["sky_band_active_point_frac"] = sampled_frac
    if sampled_points < int(min_points):
        return zero, stats
    cap_scale = torch.ones((), device=device, dtype=dtype)
    if float(max_point_frac) > 0.0:
        max_point_frac_tensor = torch.as_tensor(float(max_point_frac), device=device, dtype=dtype)
        stats["sky_band_overcap_ratio"] = sampled_frac / max_point_frac_tensor.clamp_min(1e-6)
        if sampled_frac > float(max_point_frac):
            stats["sky_band_capped"] = torch.ones((), device=device, dtype=dtype)
            if cap_mode == "skip":
                return zero, stats
            cap_scale = (max_point_frac_tensor / sampled_frac.clamp_min(1e-6)).clamp(max=1.0)
            cap_scale = cap_scale.clamp_min(min(max(float(cap_scale_floor), 0.0), 1.0))
    stats["sky_band_cap_scale"] = cap_scale.detach()

    if min_bands != 1:
        raise ValueError("sky_band_min_bands is obsolete; use a frequency cutoff in cycles/pixel")
    from utils.sh_utils import eval_sh
    energies = []
    scales, rotations = gabors.get_scaling, gabors.get_rotation
    for start in range(0, weights.shape[0], 65536):
        sl = slice(start, start+65536)
        screen, stable = project_wavevectors(points[sl], scales.detach()[sl], rotations.detach()[sl],
                                             gabors.get_frequency_lengths[sl], viewpoint_camera)
        high = 1-lowpass_gate(screen, frequency_cutoff)
        profile = max(float(alpha_start), 1e-6) + (max(float(alpha_end), 1e-6)-max(float(alpha_start), 1e-6))*high
        direction = F.normalize(points[sl]-viewpoint_camera.camera_center, dim=-1)
        a = (eval_sh(gabors.active_sh_degree, gabors.get_features[sl].transpose(1,2), direction)+0.5).clamp_min(0)
        b = (eval_sh(gabors.active_sh_degree, gabors.get_features2[sl].transpose(1,2), direction)+0.5).clamp_min(0)
        contrast = ((a-b)/2).square().mean(-1)
        energies.append(((weights[sl]*high).square()*profile).mean(-1)*contrast*stable)
    energy = torch.cat(energies)
    weighted_energy = sampled_prior * energy
    raw_loss = weighted_energy.sum() / sampled_prior.sum().clamp_min(1e-6)
    loss = raw_loss * cap_scale
    stats["sky_band_energy_mean"] = weighted_energy.sum().detach() / sampled_prior.sum().clamp_min(1e-6)
    stats["sky_band_loss"] = loss.detach()
    return loss, stats


def sky_band_opacity_scale_regularization(
    gabors,
    viewpoint_camera,
    visibility_filter,
    sky_prior,
    min_pixels=16,
    min_points=16,
    max_point_frac=0.02,
    cap_mode="soft_scale",
    cap_scale_floor=0.25,
    opacity_weight=1.0,
    scale_weight=0.1,
    scale_target=0.015,
):
    opacity = gabors.get_opacity.reshape(-1)
    device = opacity.device
    dtype = opacity.dtype
    zero = opacity.sum() * 0.0
    stats = {
        "sky_band_os_prior_pixels": torch.zeros((), device=device, dtype=dtype),
        "sky_band_os_prior_frac": torch.zeros((), device=device, dtype=dtype),
        "sky_band_os_sampled_points": torch.zeros((), device=device, dtype=dtype),
        "sky_band_os_sampled_point_frac": torch.zeros((), device=device, dtype=dtype),
        "sky_band_os_capped": torch.zeros((), device=device, dtype=dtype),
        "sky_band_os_cap_scale": torch.ones((), device=device, dtype=dtype),
        "sky_band_os_overcap_ratio": torch.zeros((), device=device, dtype=dtype),
        "sky_band_os_opacity_mean": torch.zeros((), device=device, dtype=dtype),
        "sky_band_os_scale_mean": torch.zeros((), device=device, dtype=dtype),
        "sky_band_os_scale_over_target_mean": torch.zeros((), device=device, dtype=dtype),
        "sky_band_os_loss": torch.zeros((), device=device, dtype=dtype),
    }
    if cap_mode not in ("skip", "soft_scale"):
        raise ValueError(f"Unknown sky_band_opacity_scale cap_mode: {cap_mode}")
    if sky_prior is None or opacity.numel() == 0:
        return zero, stats

    prior = _single_channel_bchw(sky_prior.detach(), device, dtype).clamp(0.0, 1.0)
    prior_pixels = (prior > 0.0).sum().to(dtype=dtype)
    stats["sky_band_os_prior_pixels"] = prior_pixels
    stats["sky_band_os_prior_frac"] = prior.sum() / torch.as_tensor(float(prior.numel()), device=device, dtype=dtype).clamp_min(1.0)
    if prior_pixels < int(min_pixels):
        return zero, stats

    points = gabors.get_xyz.detach()
    points_h = torch.cat([points, torch.ones_like(points[:, :1])], dim=1)
    full_proj = viewpoint_camera.full_proj_transform.to(device=device, dtype=dtype)
    projected = points_h @ full_proj
    w = projected[:, 3:4]
    valid_w = w.squeeze(-1).abs() > 1e-6
    safe_w = torch.where(valid_w[:, None], w, torch.ones_like(w))
    ndc = projected[:, :3] / safe_w
    inside = valid_w & (ndc[:, 0] >= -1.0) & (ndc[:, 0] <= 1.0) & (ndc[:, 1] >= -1.0) & (ndc[:, 1] <= 1.0)
    if visibility_filter is not None:
        visible = visibility_filter.detach().to(device=device).bool() & inside
    else:
        visible = inside
    if int(visible.sum().item()) <= 0:
        return zero, stats

    grid = ndc[:, :2].view(1, -1, 1, 2)
    visible_float = visible.to(dtype=dtype)
    sampled_prior = F.grid_sample(prior, grid, mode="bilinear", padding_mode="zeros", align_corners=True).reshape(-1)
    sampled_prior = (sampled_prior * visible_float).clamp(0.0, 1.0).detach()
    sampled_points = (sampled_prior > 0.0).sum().to(dtype=dtype)
    num_points = torch.as_tensor(float(opacity.shape[0]), device=device, dtype=dtype).clamp_min(1.0)
    sampled_frac = sampled_points / num_points
    stats["sky_band_os_sampled_points"] = sampled_points
    stats["sky_band_os_sampled_point_frac"] = sampled_frac
    if sampled_points < int(min_points):
        return zero, stats

    cap_scale = torch.ones((), device=device, dtype=dtype)
    if float(max_point_frac) > 0.0:
        max_point_frac_tensor = torch.as_tensor(float(max_point_frac), device=device, dtype=dtype)
        stats["sky_band_os_overcap_ratio"] = sampled_frac / max_point_frac_tensor.clamp_min(1e-6)
        if sampled_frac > float(max_point_frac):
            stats["sky_band_os_capped"] = torch.ones((), device=device, dtype=dtype)
            if cap_mode == "skip":
                return zero, stats
            cap_scale = (max_point_frac_tensor / sampled_frac.clamp_min(1e-6)).clamp(max=1.0)
            cap_scale = cap_scale.clamp_min(min(max(float(cap_scale_floor), 0.0), 1.0))
    stats["sky_band_os_cap_scale"] = cap_scale.detach()

    max_scale = gabors.get_scaling.max(dim=1).values
    target = torch.as_tensor(max(float(scale_target), 1e-8), device=device, dtype=dtype)
    scale_over_target = (max_scale - target).clamp_min(0.0) / target
    opacity_term = max(float(opacity_weight), 0.0) * opacity.square()
    scale_term = max(float(scale_weight), 0.0) * scale_over_target.square()
    per_point = opacity_term + scale_term
    raw_loss = (sampled_prior * per_point).sum() / sampled_prior.sum().clamp_min(1e-6)
    loss = raw_loss * cap_scale

    active = sampled_prior > 0.0
    stats["sky_band_os_opacity_mean"] = torch.where(active.any(), opacity[active].mean().detach(), torch.zeros((), device=device, dtype=dtype))
    stats["sky_band_os_scale_mean"] = torch.where(active.any(), max_scale[active].mean().detach(), torch.zeros((), device=device, dtype=dtype))
    stats["sky_band_os_scale_over_target_mean"] = torch.where(active.any(), scale_over_target[active].mean().detach(), torch.zeros((), device=device, dtype=dtype))
    stats["sky_band_os_loss"] = loss.detach()
    return loss, stats


def _empty_hfleak_stats(device, dtype):
    return {
        "gate_pixels": torch.zeros((), device=device, dtype=dtype),
        "gate_frac": torch.zeros((), device=device, dtype=dtype),
        "safety_pixels": torch.zeros((), device=device, dtype=dtype),
        "h_mean": torch.zeros((), device=device, dtype=dtype),
        "error_mean": torch.zeros((), device=device, dtype=dtype),
        "raw_gate_pixels": torch.zeros((), device=device, dtype=dtype),
        "raw_gate_frac": torch.zeros((), device=device, dtype=dtype),
        "protected_core_pixels": torch.zeros((), device=device, dtype=dtype),
        "gate_capped": torch.zeros((), device=device, dtype=dtype),
        "edge_protected_pixels": torch.zeros((), device=device, dtype=dtype),
        "core_protected_pixels": torch.zeros((), device=device, dtype=dtype),
        "c1_removed_pixels": torch.zeros((), device=device, dtype=dtype),
        "c1_keep_frac": torch.zeros((), device=device, dtype=dtype),
        "c1_protect_mean": torch.zeros((), device=device, dtype=dtype),
        "c3_lowconf_gate_pixels": torch.zeros((), device=device, dtype=dtype),
        "c3_texture_gate_pixels": torch.zeros((), device=device, dtype=dtype),
        "c3_other_gate_pixels": torch.zeros((), device=device, dtype=dtype),
        "c3_lowconf_keep_frac": torch.zeros((), device=device, dtype=dtype),
        "c3_texture_keep_frac": torch.zeros((), device=device, dtype=dtype),
        "c3_protect_mean": torch.zeros((), device=device, dtype=dtype),
        "c3b_lowconf_raw_pixels": torch.zeros((), device=device, dtype=dtype),
        "c3b_lowconf_expanded_pixels": torch.zeros((), device=device, dtype=dtype),
        "c3b_lowconf_added_pixels": torch.zeros((), device=device, dtype=dtype),
        "c3b_lowconf_expand_frac": torch.zeros((), device=device, dtype=dtype),
        "c3b_texture_keep_floor": torch.zeros((), device=device, dtype=dtype),
        "sky_region_pixels": torch.zeros((), device=device, dtype=dtype),
        "sky_raw_gate_pixels": torch.zeros((), device=device, dtype=dtype),
        "sky_gate_pixels": torch.zeros((), device=device, dtype=dtype),
        "sky_gate_frac": torch.zeros((), device=device, dtype=dtype),
        "sky_expanded_pixels": torch.zeros((), device=device, dtype=dtype),
        "sky_added_pixels": torch.zeros((), device=device, dtype=dtype),
        "sky_keep_frac": torch.zeros((), device=device, dtype=dtype),
        "sky_edge_protected_pixels": torch.zeros((), device=device, dtype=dtype),
        "sky_texture_rejected_pixels": torch.zeros((), device=device, dtype=dtype),
        "sky_lowconf_overlap_pixels": torch.zeros((), device=device, dtype=dtype),
        "sky_subject_overlap_pixels": torch.zeros((), device=device, dtype=dtype),
    }


def hfleak_regularization(
    full_image,
    low_image,
    gt_image,
    weight_map,
    h_percentile=90.0,
    error_percentile=90.0,
    weight_threshold=0.5,
    lowconf_threshold=0.5,
    shell_inner_pixels=7,
    shell_outer_pixels=24,
    min_gate_pixels=16,
    error_weight=True,
    variant="legacy",
    blob_open_pixels=1,
    blob_dilate_pixels=0,
    core_protect_pixels=12,
    max_gate_frac=0.02,
    gate_mode="and",
    c1_edge_percentile=85.0,
    c1_edge_dilate_pixels=1,
    c1_edge_soft_width=0.15,
    c1_min_edge_protect=0.25,
    c1_core_dilate_pixels=5,
    c1_protect_strength=1.0,
    c3_edge_percentile=85.0,
    c3_edge_dilate_pixels=1,
    c3_edge_soft_width=0.15,
    c3_min_edge_protect=0.25,
    c3_core_dilate_pixels=5,
    c3_shell_protect_strength=1.0,
    c3_lowconf_protect_strength=0.0,
    c3_texture_confidence_threshold=0.5,
    c3b_lowconf_expand_pixels=1,
    c3b_lowconf_expand_h_percentile=85.0,
    c3b_lowconf_expand_error_percentile=85.0,
    c3b_texture_keep_floor=0.20,
    c3b_shell_protect_strength=1.0,
    sky_edge_percentile=70.0,
    sky_edge_dilate_pixels=2,
    sky_low_edge_percentile=60.0,
    sky_texture_window=9,
    sky_texture_percentile=60.0,
    sky_outer_pixels=48,
    sky_expand_pixels=1,
    sky_h_percentile=90.0,
    sky_error_percentile=90.0,
    sky_expand_h_percentile=85.0,
    sky_expand_error_percentile=85.0,
    sky_min_gate_pixels=16,
    sky_max_gate_frac=0.02,
):
    device = full_image.device
    dtype = full_image.dtype
    zero = torch.zeros((), device=device, dtype=dtype)
    stats = _empty_hfleak_stats(device, dtype)
    if weight_map is None:
        return zero, stats

    variant = str(variant).lower()
    gate_mode = str(gate_mode).lower()
    if variant not in ("legacy", "conservative_blob", "c1", "c3", "c3b", "d1_sky"):
        raise ValueError(f"Unknown HFLeak variant: {variant}")
    if gate_mode != "and":
        raise ValueError(f"Unknown HFLeak gate mode: {gate_mode}")

    confidence = _single_channel_bchw(weight_map.detach(), device, dtype).clamp(0.0, 1.0)
    threshold = min(max(float(weight_threshold), 0.0), 1.0)
    subject = (confidence >= threshold).to(dtype=dtype)
    if subject.sum() <= 0:
        return zero, stats

    subject_core = _morphological_pool(subject, shell_inner_pixels, "erode").clamp(0.0, 1.0)
    protected_core = subject_core
    if variant == "conservative_blob":
        extra_protect_pixels = max(int(core_protect_pixels) - int(shell_inner_pixels), 0)
        protected_core = _morphological_pool(subject_core, extra_protect_pixels, "dilate").clamp(0.0, 1.0)
    stats["protected_core_pixels"] = protected_core.sum()

    support = _morphological_pool(subject, shell_outer_pixels, "dilate").clamp(0.0, 1.0)
    shell = (support - subject_core).clamp(0.0, 1.0)
    lowconf = (confidence < float(lowconf_threshold)).to(dtype=dtype)
    safety_region = (torch.maximum(lowconf, shell) * (1.0 - protected_core)).clamp(0.0, 1.0).detach()
    safety_bool = safety_region > 0.0
    safety_pixels = int(safety_bool.sum().item())
    stats["safety_pixels"] = torch.as_tensor(float(safety_pixels), device=device, dtype=dtype)
    if safety_pixels < int(min_gate_pixels):
        return zero, stats

    full_detached = full_image.detach()
    low_detached = low_image.detach()
    gt_detached = gt_image.detach().to(device=device, dtype=dtype)
    h_map = torch.mean(torch.abs(full_detached - low_detached), dim=0, keepdim=True)[None]
    error_map = torch.mean(torch.abs(full_detached - gt_detached), dim=0, keepdim=True)[None]
    h_values = h_map[safety_bool]
    error_values = error_map[safety_bool]
    if h_values.numel() < int(min_gate_pixels):
        return zero, stats

    h_q = min(max(float(h_percentile), 0.0), 100.0) / 100.0
    e_q = min(max(float(error_percentile), 0.0), 100.0) / 100.0
    h_threshold = torch.quantile(h_values, h_q)
    error_threshold = torch.quantile(error_values, e_q)
    raw_gate = ((h_map >= h_threshold) & (error_map >= error_threshold) & (h_map > 0.0) & (error_map > 0.0) & safety_bool).to(dtype=dtype).detach()
    raw_gate_pixels = int(raw_gate.sum().item())
    stats["raw_gate_pixels"] = torch.as_tensor(float(raw_gate_pixels), device=device, dtype=dtype)
    stats["raw_gate_frac"] = torch.as_tensor(float(raw_gate_pixels) / max(float(safety_pixels), 1.0), device=device, dtype=dtype)
    stats["h_mean"] = h_values.mean()
    stats["error_mean"] = error_values.mean()

    gate = raw_gate
    effective_min_gate_pixels = int(min_gate_pixels)
    effective_max_gate_frac = 0.0
    if variant == "conservative_blob":
        effective_max_gate_frac = float(max_gate_frac)
    elif variant == "d1_sky":
        effective_min_gate_pixels = int(sky_min_gate_pixels)
        effective_max_gate_frac = float(sky_max_gate_frac)
    if variant == "conservative_blob":
        open_pixels = max(int(blob_open_pixels), 0)
        if open_pixels > 0:
            gate = _morphological_pool(gate, open_pixels, "erode").clamp(0.0, 1.0)
            gate = _morphological_pool(gate, open_pixels, "dilate").clamp(0.0, 1.0)
        dilate_pixels = max(int(blob_dilate_pixels), 0)
        if dilate_pixels > 0:
            gate = _morphological_pool(gate, dilate_pixels, "dilate").clamp(0.0, 1.0)
        gate = (gate * safety_region).clamp(0.0, 1.0).detach()
    elif variant == "c1":
        _, _, gt_edges = sobel_gradients(gt_detached, grayscale=True)
        gt_edges = _single_channel_bchw(gt_edges, device, dtype).detach()
        edge_values = gt_edges[safety_bool]
        c1_edge_q = min(max(float(c1_edge_percentile), 0.0), 100.0) / 100.0
        edge_threshold = torch.quantile(edge_values, c1_edge_q)
        edge_scale = torch.quantile(edge_values, 0.99).clamp_min(1e-6)
        hard_edge = (gt_edges >= edge_threshold).to(dtype=dtype)
        edge_width = max(float(c1_edge_soft_width), 1e-6)
        edge_protect = ((gt_edges / edge_scale - edge_threshold / edge_scale) / edge_width).clamp(0.0, 1.0)
        min_edge_protect = min(max(float(c1_min_edge_protect), 0.0), 1.0)
        edge_protect = torch.maximum(edge_protect, hard_edge * min_edge_protect)
        edge_protect = _morphological_pool(edge_protect, max(int(c1_edge_dilate_pixels), 0), "dilate").clamp(0.0, 1.0)
        edge_protect = (edge_protect * safety_region).clamp(0.0, 1.0).detach()

        core_protect = _morphological_pool(subject_core, max(int(c1_core_dilate_pixels), 0), "dilate").clamp(0.0, 1.0)
        core_protect = (core_protect * safety_region).clamp(0.0, 1.0).detach()

        protect = torch.maximum(edge_protect, core_protect).clamp(0.0, 1.0).detach()
        protect_strength = max(float(c1_protect_strength), 0.0)
        gate = (raw_gate * (1.0 - protect_strength * protect)).clamp(0.0, 1.0).detach()
        raw_active = raw_gate > 0.0
        stats["edge_protected_pixels"] = ((edge_protect > 0.0) & raw_active).sum().to(dtype=dtype)
        stats["core_protected_pixels"] = ((core_protect > 0.0) & raw_active).sum().to(dtype=dtype)
        stats["c1_removed_pixels"] = (raw_gate.sum() - gate.sum()).clamp_min(0.0)
        stats["c1_keep_frac"] = gate.sum() / raw_gate.sum().clamp_min(1e-6)
        if raw_active.any():
            stats["c1_protect_mean"] = protect[raw_active].mean()
    elif variant in ("c3", "c3b"):
        lowconf_priority = (lowconf * safety_region).clamp(0.0, 1.0).detach()
        texture_threshold = min(max(float(c3_texture_confidence_threshold), 0.0), 1.0)
        texture_confidence = (confidence >= texture_threshold).to(dtype=dtype)
        texture_shell = (shell * safety_region * texture_confidence * (1.0 - lowconf_priority)).clamp(0.0, 1.0).detach()
        other_region = (safety_region * (1.0 - lowconf_priority) * (1.0 - texture_shell)).clamp(0.0, 1.0).detach()

        _, _, gt_edges = sobel_gradients(gt_detached, grayscale=True)
        gt_edges = _single_channel_bchw(gt_edges, device, dtype).detach()
        edge_values = gt_edges[safety_bool]
        c3_edge_q = min(max(float(c3_edge_percentile), 0.0), 100.0) / 100.0
        edge_threshold = torch.quantile(edge_values, c3_edge_q)
        edge_scale = torch.quantile(edge_values, 0.99).clamp_min(1e-6)
        hard_edge = (gt_edges >= edge_threshold).to(dtype=dtype)
        edge_width = max(float(c3_edge_soft_width), 1e-6)
        edge_protect = ((gt_edges / edge_scale - edge_threshold / edge_scale) / edge_width).clamp(0.0, 1.0)
        min_edge_protect = min(max(float(c3_min_edge_protect), 0.0), 1.0)
        edge_protect = torch.maximum(edge_protect, hard_edge * min_edge_protect)
        edge_protect = _morphological_pool(edge_protect, max(int(c3_edge_dilate_pixels), 0), "dilate").clamp(0.0, 1.0)
        edge_protect = (edge_protect * safety_region).clamp(0.0, 1.0).detach()

        core_protect = _morphological_pool(subject_core, max(int(c3_core_dilate_pixels), 0), "dilate").clamp(0.0, 1.0)
        core_protect = (core_protect * safety_region).clamp(0.0, 1.0).detach()

        protect = torch.maximum(edge_protect, core_protect).clamp(0.0, 1.0).detach()
        lowconf_strength = max(float(c3_lowconf_protect_strength), 0.0)
        shell_strength = max(float(c3_shell_protect_strength), 0.0)
        if variant == "c3b":
            shell_strength = max(float(c3b_shell_protect_strength), 0.0)
        lowconf_raw_gate = raw_gate * lowconf_priority
        texture_raw_gate = raw_gate * texture_shell
        other_raw_gate = raw_gate * other_region
        if variant == "c3b":
            stats["c3b_lowconf_raw_pixels"] = (lowconf_raw_gate > 0.0).sum().to(dtype=dtype)
            lowconf_gate = lowconf_raw_gate
            expand_pixels = max(int(c3b_lowconf_expand_pixels), 0)
            lowconf_bool = lowconf_priority > 0.0
            if expand_pixels > 0 and int(lowconf_bool.sum().item()) >= int(min_gate_pixels):
                h_lowconf = h_map[lowconf_bool]
                e_lowconf = error_map[lowconf_bool]
                c3b_h_q = min(max(float(c3b_lowconf_expand_h_percentile), 0.0), 100.0) / 100.0
                c3b_e_q = min(max(float(c3b_lowconf_expand_error_percentile), 0.0), 100.0) / 100.0
                h_expand_threshold = torch.quantile(h_lowconf, c3b_h_q)
                e_expand_threshold = torch.quantile(e_lowconf, c3b_e_q)
                expand_support = ((h_map >= h_expand_threshold) & (error_map >= e_expand_threshold) & (h_map > 0.0) & (error_map > 0.0) & lowconf_bool).to(dtype=dtype).detach()
                expanded = _morphological_pool(lowconf_raw_gate, expand_pixels, "dilate").clamp(0.0, 1.0)
                expanded = (expanded * expand_support).clamp(0.0, 1.0).detach()
                lowconf_gate = torch.maximum(lowconf_raw_gate, expanded).detach()
            added_lowconf = (lowconf_gate - lowconf_raw_gate).clamp_min(0.0)
            stats["c3b_lowconf_expanded_pixels"] = (lowconf_gate > 0.0).sum().to(dtype=dtype)
            stats["c3b_lowconf_added_pixels"] = (added_lowconf > 0.0).sum().to(dtype=dtype)
            stats["c3b_lowconf_expand_frac"] = lowconf_gate.sum() / lowconf_raw_gate.sum().clamp_min(1e-6)
        else:
            lowconf_gate = lowconf_raw_gate * (1.0 - lowconf_strength * protect).clamp(0.0, 1.0)
        texture_factor = (1.0 - shell_strength * protect).clamp(0.0, 1.0)
        if variant == "c3b":
            keep_floor = min(max(float(c3b_texture_keep_floor), 0.0), 1.0)
            texture_factor = torch.maximum(texture_factor, torch.as_tensor(keep_floor, device=device, dtype=dtype))
            stats["c3b_texture_keep_floor"] = torch.as_tensor(keep_floor, device=device, dtype=dtype)
        texture_gate = texture_raw_gate * texture_factor
        gate = (lowconf_gate + texture_gate + other_raw_gate).clamp(0.0, 1.0).detach()

        stats["edge_protected_pixels"] = ((edge_protect > 0.0) & (texture_raw_gate > 0.0)).sum().to(dtype=dtype)
        stats["core_protected_pixels"] = ((core_protect > 0.0) & (texture_raw_gate > 0.0)).sum().to(dtype=dtype)
        stats["c1_removed_pixels"] = (raw_gate.sum() - gate.sum()).clamp_min(0.0)
        stats["c1_keep_frac"] = gate.sum() / raw_gate.sum().clamp_min(1e-6)
        stats["c3_lowconf_gate_pixels"] = (lowconf_gate > 0.0).sum().to(dtype=dtype)
        stats["c3_texture_gate_pixels"] = (texture_gate > 0.0).sum().to(dtype=dtype)
        stats["c3_other_gate_pixels"] = (other_raw_gate > 0.0).sum().to(dtype=dtype)
        stats["c3_lowconf_keep_frac"] = lowconf_gate.sum() / lowconf_raw_gate.sum().clamp_min(1e-6)
        stats["c3_texture_keep_frac"] = texture_gate.sum() / texture_raw_gate.sum().clamp_min(1e-6)
        texture_active = texture_raw_gate > 0.0
        if texture_active.any():
            stats["c3_protect_mean"] = protect[texture_active].mean()
    elif variant == "d1_sky":
        _, _, gt_edges = sobel_gradients(gt_detached, grayscale=True)
        gt_edges = _single_channel_bchw(gt_edges, device, dtype).detach()
        lowconf_region = lowconf.clamp(0.0, 1.0).detach()
        lowconf_bool = lowconf_region > 0.0
        if int(lowconf_bool.sum().item()) < effective_min_gate_pixels:
            return zero, stats

        sky_edge_q = min(max(float(sky_edge_percentile), 0.0), 100.0) / 100.0
        sky_low_edge_q = min(max(float(sky_low_edge_percentile), 0.0), 100.0) / 100.0
        edge_values = gt_edges[lowconf_bool]
        edge_threshold = torch.quantile(edge_values, sky_edge_q)
        low_edge_threshold = torch.quantile(edge_values, sky_low_edge_q)
        edge_protect = (gt_edges > edge_threshold).to(dtype=dtype)
        edge_protect = _morphological_pool(edge_protect, max(int(sky_edge_dilate_pixels), 0), "dilate").clamp(0.0, 1.0).detach()
        low_edge = (gt_edges <= low_edge_threshold).to(dtype=dtype).detach()

        texture_window = max(int(sky_texture_window), 1)
        if texture_window % 2 == 0:
            texture_window += 1
        gt_gray = _single_channel_bchw(gt_detached, device, dtype).detach()
        gt_blur = F.avg_pool2d(gt_gray, kernel_size=texture_window, stride=1, padding=texture_window // 2)
        local_texture = F.avg_pool2d(torch.abs(gt_gray - gt_blur), kernel_size=texture_window, stride=1, padding=texture_window // 2).detach()
        texture_values = local_texture[lowconf_bool]
        texture_q = min(max(float(sky_texture_percentile), 0.0), 100.0) / 100.0
        texture_threshold = torch.quantile(texture_values, texture_q)
        low_texture = (local_texture <= texture_threshold).to(dtype=dtype).detach()

        near_subject = _morphological_pool(subject, max(int(sky_outer_pixels), 0), "dilate").clamp(0.0, 1.0)
        outside_subject = (1.0 - subject).clamp(0.0, 1.0)
        sky_region = (lowconf_region * near_subject * outside_subject * low_edge * low_texture * (1.0 - edge_protect)).clamp(0.0, 1.0).detach()
        sky_bool = sky_region > 0.0
        sky_pixels = int(sky_bool.sum().item())
        stats["sky_region_pixels"] = torch.as_tensor(float(sky_pixels), device=device, dtype=dtype)
        stats["sky_edge_protected_pixels"] = ((edge_protect > 0.0) & lowconf_bool).sum().to(dtype=dtype)
        stats["sky_texture_rejected_pixels"] = ((low_texture <= 0.0) & lowconf_bool).sum().to(dtype=dtype)
        if sky_pixels < effective_min_gate_pixels:
            gate = sky_region
        else:
            sky_h_q = min(max(float(sky_h_percentile), 0.0), 100.0) / 100.0
            sky_e_q = min(max(float(sky_error_percentile), 0.0), 100.0) / 100.0
            sky_h_threshold = torch.quantile(h_map[sky_bool], sky_h_q)
            sky_error_threshold = torch.quantile(error_map[sky_bool], sky_e_q)
            sky_raw_gate = ((h_map >= sky_h_threshold) & (error_map >= sky_error_threshold) & (h_map > 0.0) & (error_map > 0.0) & sky_bool).to(dtype=dtype).detach()
            sky_gate = sky_raw_gate
            expand_pixels = max(int(sky_expand_pixels), 0)
            if expand_pixels > 0:
                sky_expand_h_q = min(max(float(sky_expand_h_percentile), 0.0), 100.0) / 100.0
                sky_expand_e_q = min(max(float(sky_expand_error_percentile), 0.0), 100.0) / 100.0
                h_expand_threshold = torch.quantile(h_map[sky_bool], sky_expand_h_q)
                e_expand_threshold = torch.quantile(error_map[sky_bool], sky_expand_e_q)
                expand_support = ((h_map >= h_expand_threshold) & (error_map >= e_expand_threshold) & (h_map > 0.0) & (error_map > 0.0) & sky_bool).to(dtype=dtype).detach()
                sky_expanded = _morphological_pool(sky_raw_gate, expand_pixels, "dilate").clamp(0.0, 1.0)
                sky_expanded = (sky_expanded * expand_support).clamp(0.0, 1.0).detach()
                sky_gate = torch.maximum(sky_raw_gate, sky_expanded).detach()
            added_sky = (sky_gate - sky_raw_gate).clamp_min(0.0)
            gate = sky_gate
            stats["sky_raw_gate_pixels"] = (sky_raw_gate > 0.0).sum().to(dtype=dtype)
            stats["sky_gate_pixels"] = (sky_gate > 0.0).sum().to(dtype=dtype)
            stats["sky_gate_frac"] = sky_gate.sum() / torch.as_tensor(float(sky_pixels), device=device, dtype=dtype).clamp_min(1.0)
            stats["sky_expanded_pixels"] = (sky_gate > 0.0).sum().to(dtype=dtype)
            stats["sky_added_pixels"] = (added_sky > 0.0).sum().to(dtype=dtype)
            stats["sky_keep_frac"] = sky_gate.sum() / sky_raw_gate.sum().clamp_min(1e-6)
            stats["sky_lowconf_overlap_pixels"] = ((sky_gate > 0.0) & lowconf_bool).sum().to(dtype=dtype)
            stats["sky_subject_overlap_pixels"] = ((sky_gate > 0.0) & (subject_core > 0.0)).sum().to(dtype=dtype)

    gate_pixels = int((gate > 0.0).sum().item())
    gate_frac = float(gate_pixels) / max(float(safety_pixels), 1.0)
    stats["gate_pixels"] = torch.as_tensor(float(gate_pixels), device=device, dtype=dtype)
    stats["gate_frac"] = torch.as_tensor(gate_frac, device=device, dtype=dtype)
    if effective_max_gate_frac > 0.0 and gate_frac > effective_max_gate_frac:
        stats["gate_capped"] = torch.ones((), device=device, dtype=dtype)
        return zero, stats
    if gate_pixels < effective_min_gate_pixels:
        return zero, stats

    penalty = torch.mean(torch.abs(full_image - low_image.detach()), dim=0, keepdim=True)[None]
    weight = gate
    if error_weight:
        error_gate = error_map.detach() * gate
        normalized_error = error_gate / error_gate[gate > 0.0].mean().clamp_min(1e-6)
        weight = gate * normalized_error.clamp(0.0, 4.0)
    return (penalty * weight).sum() / weight.sum().clamp_min(1e-6), stats


def _project_visible_points(xyz, camera, visibility_filter, radii):
    device = xyz.device
    dtype = xyz.dtype
    visible = visibility_filter.to(device=device).bool()
    if radii is not None:
        visible = visible & (radii.to(device=device) > 0)
    selected = torch.nonzero(visible, as_tuple=False).squeeze(1)
    if selected.numel() == 0:
        empty_grid = torch.empty((1, 0, 1, 2), device=device, dtype=dtype)
        empty_mask = torch.empty((0,), device=device, dtype=torch.bool)
        return selected, empty_grid, empty_mask

    points = xyz.detach()[selected]
    points_h = torch.cat([points, torch.ones_like(points[:, :1])], dim=1)
    full_proj = camera.full_proj_transform.to(device=device, dtype=dtype)
    projected = points_h @ full_proj
    w = projected[:, 3:4]
    valid_w = w.squeeze(-1).abs() > 1e-6
    safe_w = torch.where(valid_w[:, None], w, torch.ones_like(w))
    ndc = projected[:, :3] / safe_w
    grid = ndc[:, :2].view(1, -1, 1, 2)
    inside = valid_w & (ndc[:, 0] >= -1.0) & (ndc[:, 0] <= 1.0) & (ndc[:, 1] >= -1.0) & (ndc[:, 1] <= 1.0)
    return selected, grid, inside

def gabor_angle_regularization(
    gt_image,
    gabor_weights,
    xyz,
    camera,
    visibility_filter,
    radii,
    weight_map=None,
    frequency_lengths=None,
    scales=None,
    rotations=None,
    colors_a=None,
    colors_b=None,
    angle_bins=4,
    edge_threshold=0.25,
    angle_softness=1.0,
    subject_weighted=False,
    confidence_map=None,
):
    if gabor_weights.dim() != 2:
        raise ValueError("gabor_weights must have shape [num_points, angle_bins]")
    weight_bins = gabor_weights.shape[1]
    if angle_bins <= 0:
        angle_bins = weight_bins
    if angle_bins != weight_bins:
        raise ValueError(f"gabor_angle_bins ({angle_bins}) must match weights_for_frequency_angle dimension ({weight_bins})")

    zero_loss = gabor_weights.sum() * 0.0
    if gabor_weights.shape[0] == 0:
        return zero_loss

    selected, grid, inside = _project_visible_points(xyz, camera, visibility_filter, radii)
    if selected.numel() == 0:
        return zero_loss

    grad_x, grad_y, edge_mag = sobel_gradients(gt_image, grayscale=True)
    device = gabor_weights.device
    dtype = gabor_weights.dtype
    grad_x = grad_x.detach()
    grad_y = grad_y.detach()
    edge_mag = edge_mag.detach()

    sampled_edge = _sample_single_channel(edge_mag, grid, device, dtype)
    sampled_grad_x = _sample_single_channel(grad_x, grid, device, dtype)
    sampled_grad_y = _sample_single_channel(grad_y, grid, device, dtype)

    threshold = min(max(float(edge_threshold), 0.0), 0.999)
    edge_norm = sampled_edge / edge_mag.to(device=device, dtype=dtype).max().clamp_min(1e-6)
    edge_weight = ((edge_norm - threshold) / max(1.0 - threshold, 1e-6)).clamp_min(0.0)
    if subject_weighted and weight_map is not None:
        edge_weight = edge_weight * _sample_single_channel(weight_map, grid, device, dtype).clamp_min(0.0)
    if confidence_map is not None:
        edge_weight = edge_weight * _sample_single_channel(confidence_map.detach(), grid, device, dtype).clamp(0.0, 1.0)

    valid = inside & (edge_weight > 0)
    if valid.sum() == 0:
        return zero_loss

    if any(value is None for value in (frequency_lengths, scales, rotations, colors_a, colors_b)):
        raise ValueError("Direction supervision requires physical frequencies, tangent frames and endpoint colors")
    indices = selected[valid]
    screen, stable = project_wavevectors(xyz.detach()[indices], scales.detach()[indices],
                                         rotations.detach()[indices], frequency_lengths[indices], camera)
    target = torch.stack((sampled_grad_x[valid], sampled_grad_y[valid]), -1)
    per_point, active = orientation_energy_loss(screen, gabor_weights[indices],
                                               (colors_a[indices]-colors_b[indices])/2, target, stable)
    valid_edge_weight = edge_weight[valid].detach() * active
    return (per_point*valid_edge_weight).sum() / valid_edge_weight.sum().clamp_min(1e-6)


def gabor_kernel_consistency_regularization(
    gt_image,
    gabor_weights,
    frequency_lengths,
    phases,
    xyz,
    camera,
    visibility_filter,
    radii,
    weight_map=None,
    edge_threshold=0.25,
    subject_weighted=False,
    neighbors=4,
    max_points=2048,
    confidence_map=None,
    scales=None,
    rotations=None,
    colors_a=None,
    colors_b=None,
):
    if gabor_weights.dim() != 2 or frequency_lengths.dim() != 2 or phases.dim() != 2:
        raise ValueError("Gabor kernel parameters must have shape [num_points, channels]")
    if gabor_weights.shape != frequency_lengths.shape or gabor_weights.shape != phases.shape:
        raise ValueError("Gabor kernel parameter tensors must have matching shapes")

    zero_loss = (gabor_weights.sum() + frequency_lengths.sum() + phases.sum()) * 0.0
    if gabor_weights.shape[0] < 2:
        return zero_loss

    selected, grid, inside = _project_visible_points(xyz, camera, visibility_filter, radii)
    if selected.numel() < 2:
        return zero_loss

    _, _, edge_mag = sobel_gradients(gt_image, grayscale=True)
    device = gabor_weights.device
    dtype = gabor_weights.dtype
    edge_mag = edge_mag.detach()
    sampled_edge = _sample_single_channel(edge_mag, grid, device, dtype)

    threshold = min(max(float(edge_threshold), 0.0), 0.999)
    edge_norm = sampled_edge / edge_mag.to(device=device, dtype=dtype).max().clamp_min(1e-6)
    edge_weight = ((edge_norm - threshold) / max(1.0 - threshold, 1e-6)).clamp_min(0.0)
    if subject_weighted and weight_map is not None:
        edge_weight = edge_weight * _sample_single_channel(weight_map, grid, device, dtype).clamp_min(0.0)
    if confidence_map is not None:
        edge_weight = edge_weight * _sample_single_channel(confidence_map.detach(), grid, device, dtype).clamp(0.0, 1.0)

    valid = inside & (edge_weight > 0)
    if valid.sum() < 2:
        return zero_loss

    point_indices = selected[valid]
    point_weights = edge_weight[valid].detach()
    if max_points > 0 and point_indices.numel() > max_points:
        keep = torch.topk(point_weights, k=int(max_points), largest=True).indices
        point_indices = point_indices[keep]
        point_weights = point_weights[keep]
    if point_indices.numel() < 2:
        return zero_loss

    if any(value is None for value in (scales, rotations, colors_a, colors_b)):
        raise ValueError("Kernel consistency requires tangent frames and endpoint colors")
    return field_consistency(
        gabor_weights[point_indices], frequency_lengths[point_indices], phases[point_indices],
        colors_a[point_indices], colors_b[point_indices], xyz[point_indices],
        scales[point_indices], rotations[point_indices], neighbors)


def gabor_confidence_regularization(gabors, camera, confidence_map, visibility_filter, radii,
                                    colors_a, colors_b, cutoff=0.125):
    """Training-only prior on observable high-frequency RGB amplitude.

    GT priors constrain shared scene parameters, never the inference forward.
    """
    weights = gabors.get_weights_for_frequency_angle
    selected, grid, inside = _project_visible_points(gabors.get_xyz, camera, visibility_filter, radii)
    if selected.numel() == 0:
        return weights.sum()*0
    # Bound training-prior memory independently of scene primitive count.
    step = max(1, math.ceil(selected.numel()/65536))
    selected, grid, inside = selected[::step], grid[:, ::step], inside[::step]
    confidence = _sample_single_channel(confidence_map.detach(), grid, weights.device, weights.dtype).clamp(0, 1)
    screen, stable = project_wavevectors(gabors.get_xyz.detach()[selected], gabors.get_scaling.detach()[selected],
                                         gabors.get_rotation.detach()[selected],
                                         gabors.get_frequency_lengths[selected], camera)
    high = 1-lowpass_gate(screen, cutoff)
    contrast = ((colors_a[selected]-colors_b[selected])/2).square().mean(-1)
    energy = (weights[selected]*high).square().mean(-1)*contrast
    prior = (1-confidence) * inside * stable
    return (energy*prior).sum() / prior.sum().clamp_min(1e-6)


def alpha_edge_alignment_loss(
    rend_alpha,
    gt_image,
    category_masks=None,
    category_names=None,
    weight_map=None,
    alpha_edge_percentile=80.0,
    gt_edge_percentile=80.0,
    tolerance_pixels=2,
    edge_dilate_pixels=0,
    edge_blur_pixels=0,
    min_mask_pixels=16,
    precision_weight=1.0,
    recall_weight=1.0,
    row_profile_weight=0.25,
    category_weights=None,
    subject_weighted=False,
):
    alpha = _single_channel_bchw(rend_alpha, rend_alpha.device, rend_alpha.dtype)
    device = alpha.device
    dtype = alpha.dtype
    gt = _single_channel_bchw(gt_image.detach(), device, dtype)
    _, _, alpha_edges = sobel_gradients(alpha, grayscale=True)
    _, _, gt_edges = sobel_gradients(gt, grayscale=True)
    gt_edges = gt_edges.detach()
    zero = alpha.sum() * 0.0
    zero_detached = zero.detach()
    stats = {
        "d16_alpha_edge_active": zero_detached,
        "d16_alpha_edge_loss": zero_detached,
        "d16_alpha_edge_precision_loss": zero_detached,
        "d16_alpha_edge_recall_loss": zero_detached,
        "d16_alpha_edge_row_loss": zero_detached,
        "d16_alpha_edge_crop_pixels": zero_detached,
        "d16_alpha_edge_gt_edge_pixels": zero_detached,
        "d16_alpha_edge_alpha_edge_pixels": zero_detached,
    }

    if category_masks is None:
        category_masks = {"global": torch.ones_like(alpha)}
    if category_names is None:
        category_names = list(category_masks.keys())
    if category_weights is None:
        category_weights = [1.0] * len(category_names)

    weight = None
    if subject_weighted and weight_map is not None:
        weight = _single_channel_bchw(weight_map.detach(), device, dtype).clamp(0.0, 1.0)

    valid_losses = []
    valid_weights = []
    precision_losses = []
    recall_losses = []
    row_losses = []
    crop_pixels_total = zero
    gt_edge_pixels_total = zero
    alpha_edge_pixels_total = zero

    for category_index, category in enumerate(category_names):
        mask = category_masks.get(category)
        if mask is None:
            continue
        mask = _single_channel_bchw(mask.detach(), device, dtype).clamp(0.0, 1.0)
        if edge_dilate_pixels > 0:
            mask = _morphological_pool(mask, edge_dilate_pixels, "dilate").clamp(0.0, 1.0)
        if edge_blur_pixels > 0:
            radius = int(edge_blur_pixels)
            kernel_size = radius * 2 + 1
            mask = F.avg_pool2d(mask, kernel_size=kernel_size, stride=1, padding=radius).clamp(0.0, 1.0)
        if weight is not None:
            mask = (mask * weight).clamp(0.0, 1.0)
        mask_bool = mask > 0.0
        crop_pixels = mask_bool.sum().to(dtype=dtype)
        if crop_pixels.item() < int(min_mask_pixels):
            continue

        def _normalize_edges(edges):
            values = edges[mask_bool]
            edge_min = values.min()
            edge_max = values.max()
            scale = (edge_max - edge_min).clamp_min(1e-6)
            return ((edges - edge_min) / scale).clamp(0.0, 1.0)

        alpha_soft = _normalize_edges(alpha_edges)
        gt_soft = _normalize_edges(gt_edges).detach()
        alpha_values = alpha_soft[mask_bool]
        gt_values = gt_soft[mask_bool]
        alpha_threshold = torch.quantile(alpha_values.float(), max(min(float(alpha_edge_percentile), 100.0), 0.0) / 100.0).to(dtype=dtype)
        gt_threshold = torch.quantile(gt_values.float(), max(min(float(gt_edge_percentile), 100.0), 0.0) / 100.0).to(dtype=dtype)
        alpha_hard = ((alpha_soft > alpha_threshold) & mask_bool).to(dtype=dtype)
        gt_hard = ((gt_soft > gt_threshold) & mask_bool).to(dtype=dtype)
        alpha_support = _morphological_pool(alpha_hard, tolerance_pixels, "dilate").clamp(0.0, 1.0)
        gt_support = _morphological_pool(gt_hard, tolerance_pixels, "dilate").clamp(0.0, 1.0)

        alpha_mass = (alpha_soft * mask).sum().clamp_min(1e-6)
        gt_mass = (gt_soft * mask).sum().clamp_min(1e-6)
        precision_loss = (alpha_soft * mask * (1.0 - gt_support)).sum() / alpha_mass
        recall_loss = (gt_soft * mask * (1.0 - alpha_support)).sum() / gt_mass

        alpha_profile = (alpha_soft * mask).sum(dim=3).reshape(-1)
        gt_profile = (gt_soft * mask).sum(dim=3).reshape(-1)
        alpha_profile = alpha_profile / alpha_profile.sum().clamp_min(1e-6)
        gt_profile = gt_profile / gt_profile.sum().clamp_min(1e-6)
        row_loss = (alpha_profile - gt_profile).abs().mean()

        category_weight = float(category_weights[category_index]) if category_index < len(category_weights) else 1.0
        category_weight_tensor = torch.as_tensor(category_weight, device=device, dtype=dtype)
        category_loss = (
            float(precision_weight) * precision_loss
            + float(recall_weight) * recall_loss
            + float(row_profile_weight) * row_loss
        )
        valid_losses.append(category_loss * category_weight_tensor)
        valid_weights.append(category_weight_tensor)
        precision_losses.append(precision_loss * category_weight_tensor)
        recall_losses.append(recall_loss * category_weight_tensor)
        row_losses.append(row_loss * category_weight_tensor)
        crop_pixels_total = crop_pixels_total + crop_pixels
        gt_edge_pixels = (gt_hard * mask).sum()
        alpha_edge_pixels = (alpha_hard * mask).sum()
        gt_edge_pixels_total = gt_edge_pixels_total + gt_edge_pixels
        alpha_edge_pixels_total = alpha_edge_pixels_total + alpha_edge_pixels

        safe_category = str(category).replace("/", "_")
        stats[f"d16_{safe_category}_loss"] = category_loss.detach()
        stats[f"d16_{safe_category}_precision_loss"] = precision_loss.detach()
        stats[f"d16_{safe_category}_recall_loss"] = recall_loss.detach()
        stats[f"d16_{safe_category}_row_loss"] = row_loss.detach()
        stats[f"d16_{safe_category}_crop_pixels"] = crop_pixels.detach()
        stats[f"d16_{safe_category}_gt_edge_pixels"] = gt_edge_pixels.detach()
        stats[f"d16_{safe_category}_alpha_edge_pixels"] = alpha_edge_pixels.detach()

    if not valid_losses:
        return zero, stats

    total_weight = torch.stack(valid_weights).sum().clamp_min(1e-6)
    loss = torch.stack(valid_losses).sum() / total_weight
    stats["d16_alpha_edge_active"] = torch.ones((), device=device, dtype=dtype)
    stats["d16_alpha_edge_loss"] = loss.detach()
    stats["d16_alpha_edge_precision_loss"] = (torch.stack(precision_losses).sum() / total_weight).detach()
    stats["d16_alpha_edge_recall_loss"] = (torch.stack(recall_losses).sum() / total_weight).detach()
    stats["d16_alpha_edge_row_loss"] = (torch.stack(row_losses).sum() / total_weight).detach()
    stats["d16_alpha_edge_crop_pixels"] = crop_pixels_total.detach()
    stats["d16_alpha_edge_gt_edge_pixels"] = gt_edge_pixels_total.detach()
    stats["d16_alpha_edge_alpha_edge_pixels"] = alpha_edge_pixels_total.detach()
    return loss, stats


def projected_structure_alignment_loss(
    render_image,
    gt_image,
    category_masks=None,
    category_names=None,
    weight_map=None,
    edge_percentile=80.0,
    gt_edge_percentile=80.0,
    tolerance_pixels=2,
    edge_dilate_pixels=0,
    edge_blur_pixels=0,
    min_mask_pixels=16,
    max_shift_pixels=16,
    shift_temperature=0.02,
    category_weights=None,
    edge_f1_weight=1.0,
    zero_profile_weight=0.5,
    row_shift_weight=1.0,
    col_profile_weight=0.0,
    orientation_weight=0.0,
    category_row_shift_weights=None,
    category_col_profile_weights=None,
    category_orientation_weights=None,
    subject_weighted=False,
):
    render_gray = _single_channel_bchw(render_image, render_image.device, render_image.dtype)
    device = render_gray.device
    dtype = render_gray.dtype
    gt_gray = _single_channel_bchw(gt_image.detach(), device, dtype)
    render_dx, render_dy, render_edges = sobel_gradients(render_gray, grayscale=True)
    gt_dx, gt_dy, gt_edges = sobel_gradients(gt_gray, grayscale=True)
    gt_dx = gt_dx.detach()
    gt_dy = gt_dy.detach()
    gt_edges = gt_edges.detach()
    zero = render_gray.sum() * 0.0
    zero_detached = zero.detach()
    stats = {
        "d17_projected_structure_active": zero_detached,
        "d17_projected_structure_loss": zero_detached,
        "d17_projected_structure_edge_f1_loss": zero_detached,
        "d17_projected_structure_precision_loss": zero_detached,
        "d17_projected_structure_recall_loss": zero_detached,
        "d17_projected_structure_zero_profile_loss": zero_detached,
        "d17_projected_structure_row_shift_loss": zero_detached,
        "d17_projected_structure_row_soft_shift_px": zero_detached,
        "d17_projected_structure_row_soft_abs_shift_px": zero_detached,
        "d17_projected_structure_col_profile_loss": zero_detached,
        "d17_projected_structure_orientation_loss": zero_detached,
        "d17_projected_structure_crop_pixels": zero_detached,
        "d17_projected_structure_gt_edge_pixels": zero_detached,
        "d17_projected_structure_render_edge_pixels": zero_detached,
    }

    if category_masks is None:
        category_masks = {"global": torch.ones_like(render_gray)}
    if category_names is None:
        category_names = list(category_masks.keys())
    if category_weights is None:
        category_weights = [1.0] * len(category_names)
    if category_row_shift_weights is None:
        category_row_shift_weights = [1.0] * len(category_names)
    if category_col_profile_weights is None:
        category_col_profile_weights = [1.0] * len(category_names)
    if category_orientation_weights is None:
        category_orientation_weights = [1.0] * len(category_names)

    weight = None
    if subject_weighted and weight_map is not None:
        weight = _single_channel_bchw(weight_map.detach(), device, dtype).clamp(0.0, 1.0)

    def _list_value(values, index, default=1.0):
        if values is None or index >= len(values):
            return float(default)
        return float(values[index])

    def _normalize_edges(edges, mask_bool):
        values = edges[mask_bool]
        edge_min = values.min()
        edge_max = values.max()
        scale = (edge_max - edge_min).clamp_min(1e-6)
        return ((edges - edge_min) / scale).clamp(0.0, 1.0)

    def _normalize_profile(profile):
        return profile / profile.sum().clamp_min(1e-6)

    def _shifted_profile_l1(render_profile, gt_profile, shift):
        length = render_profile.numel()
        if shift > 0:
            render_segment = render_profile[shift:]
            gt_segment = gt_profile[: length - shift]
        elif shift < 0:
            offset = -shift
            render_segment = render_profile[: length - offset]
            gt_segment = gt_profile[offset:]
        else:
            render_segment = render_profile
            gt_segment = gt_profile
        if render_segment.numel() == 0:
            return torch.ones((), device=device, dtype=dtype)
        return (render_segment - gt_segment).abs().sum()

    valid_losses = []
    valid_weights = []
    edge_f1_losses = []
    precision_losses = []
    recall_losses = []
    zero_profile_losses = []
    row_shift_losses = []
    row_soft_shifts = []
    row_soft_abs_shifts = []
    col_profile_losses = []
    orientation_losses = []
    crop_pixels_total = zero
    gt_edge_pixels_total = zero
    render_edge_pixels_total = zero

    for category_index, category in enumerate(category_names):
        mask = category_masks.get(category)
        if mask is None:
            continue
        mask = _single_channel_bchw(mask.detach(), device, dtype).clamp(0.0, 1.0)
        if edge_dilate_pixels > 0:
            mask = _morphological_pool(mask, edge_dilate_pixels, "dilate").clamp(0.0, 1.0)
        if edge_blur_pixels > 0:
            radius = int(edge_blur_pixels)
            kernel_size = radius * 2 + 1
            mask = F.avg_pool2d(mask, kernel_size=kernel_size, stride=1, padding=radius).clamp(0.0, 1.0)
        if weight is not None:
            mask = (mask * weight).clamp(0.0, 1.0)
        mask_bool = mask > 0.0
        crop_pixels = mask_bool.sum().to(dtype=dtype)
        if crop_pixels.item() < int(min_mask_pixels):
            continue

        render_soft = _normalize_edges(render_edges, mask_bool)
        gt_soft = _normalize_edges(gt_edges, mask_bool).detach()
        render_values = render_soft[mask_bool]
        gt_values = gt_soft[mask_bool]
        render_threshold = torch.quantile(render_values.float(), max(min(float(edge_percentile), 100.0), 0.0) / 100.0).to(dtype=dtype)
        gt_threshold = torch.quantile(gt_values.float(), max(min(float(gt_edge_percentile), 100.0), 0.0) / 100.0).to(dtype=dtype)
        render_hard = ((render_soft > render_threshold) & mask_bool).to(dtype=dtype)
        gt_hard = ((gt_soft > gt_threshold) & mask_bool).to(dtype=dtype)
        render_support = _morphological_pool(render_hard, tolerance_pixels, "dilate").clamp(0.0, 1.0)
        gt_support = _morphological_pool(gt_hard, tolerance_pixels, "dilate").clamp(0.0, 1.0)

        render_mass = (render_soft * mask).sum().clamp_min(1e-6)
        gt_mass = (gt_soft * mask).sum().clamp_min(1e-6)
        precision_loss = (render_soft * mask * (1.0 - gt_support)).sum() / render_mass
        recall_loss = (gt_soft * mask * (1.0 - render_support)).sum() / gt_mass
        edge_f1_loss = precision_loss + recall_loss

        render_row_profile = _normalize_profile((render_soft * mask).sum(dim=3).reshape(-1))
        gt_row_profile = _normalize_profile((gt_soft * mask).sum(dim=3).reshape(-1))
        zero_profile_loss = (render_row_profile - gt_row_profile).abs().sum()
        max_shift = max(int(max_shift_pixels), 0)
        if max_shift > 0:
            shift_values = torch.arange(-max_shift, max_shift + 1, device=device, dtype=dtype)
            shift_l1_values = torch.stack([
                _shifted_profile_l1(render_row_profile, gt_row_profile, int(shift.item()))
                for shift in shift_values
            ])
            temperature = max(float(shift_temperature), 1e-6)
            shift_weights = torch.softmax(-shift_l1_values / temperature, dim=0)
            row_soft_shift = (shift_weights * shift_values).sum()
            row_soft_abs_shift = (shift_weights * shift_values.abs()).sum()
            row_soft_l1 = (shift_weights * shift_l1_values).sum()
            row_zero_l1 = shift_l1_values[max_shift]
            row_shift_loss = row_soft_l1 + row_zero_l1 + row_soft_abs_shift / max(float(max_shift), 1.0)
        else:
            row_soft_shift = zero
            row_soft_abs_shift = zero
            row_zero_l1 = zero_profile_loss
            row_shift_loss = zero_profile_loss

        render_col_profile = _normalize_profile((render_soft * mask).sum(dim=2).reshape(-1))
        gt_col_profile = _normalize_profile((gt_soft * mask).sum(dim=2).reshape(-1))
        col_loss = (render_col_profile - gt_col_profile).abs().sum()

        render_norm = torch.sqrt(render_dx * render_dx + render_dy * render_dy + 1e-6)
        gt_norm = torch.sqrt(gt_dx * gt_dx + gt_dy * gt_dy + 1e-6)
        render_ux = render_dx / render_norm.clamp_min(1e-6)
        render_uy = render_dy / render_norm.clamp_min(1e-6)
        gt_ux = (gt_dx / gt_norm.clamp_min(1e-6)).detach()
        gt_uy = (gt_dy / gt_norm.clamp_min(1e-6)).detach()
        orientation_support = (((render_hard + gt_hard) > 0.0).to(dtype=dtype) * mask).detach()
        orientation_loss = (
            orientation_support * ((render_ux - gt_ux).abs() + (render_uy - gt_uy).abs())
        ).sum() / orientation_support.sum().clamp_min(1e-6)

        category_weight = _list_value(category_weights, category_index, 1.0)
        category_row_weight = _list_value(category_row_shift_weights, category_index, 1.0)
        category_col_weight = _list_value(category_col_profile_weights, category_index, 1.0)
        category_orientation_weight = _list_value(category_orientation_weights, category_index, 1.0)
        category_weight_tensor = torch.as_tensor(category_weight, device=device, dtype=dtype)
        category_loss = (
            float(edge_f1_weight) * edge_f1_loss
            + float(zero_profile_weight) * zero_profile_loss
            + float(row_shift_weight) * category_row_weight * row_shift_loss
            + float(col_profile_weight) * category_col_weight * col_loss
            + float(orientation_weight) * category_orientation_weight * orientation_loss
        )
        valid_losses.append(category_loss * category_weight_tensor)
        valid_weights.append(category_weight_tensor)
        edge_f1_losses.append(edge_f1_loss * category_weight_tensor)
        precision_losses.append(precision_loss * category_weight_tensor)
        recall_losses.append(recall_loss * category_weight_tensor)
        zero_profile_losses.append(zero_profile_loss * category_weight_tensor)
        row_shift_losses.append(row_shift_loss * category_weight_tensor)
        row_soft_shifts.append(row_soft_shift * category_weight_tensor)
        row_soft_abs_shifts.append(row_soft_abs_shift * category_weight_tensor)
        col_profile_losses.append(col_loss * category_weight_tensor)
        orientation_losses.append(orientation_loss * category_weight_tensor)
        crop_pixels_total = crop_pixels_total + crop_pixels
        gt_edge_pixels = (gt_hard * mask).sum()
        render_edge_pixels = (render_hard * mask).sum()
        gt_edge_pixels_total = gt_edge_pixels_total + gt_edge_pixels
        render_edge_pixels_total = render_edge_pixels_total + render_edge_pixels

        safe_category = str(category).replace("/", "_")
        stats[f"d17_{safe_category}_loss"] = category_loss.detach()
        stats[f"d17_{safe_category}_edge_f1_loss"] = edge_f1_loss.detach()
        stats[f"d17_{safe_category}_precision_loss"] = precision_loss.detach()
        stats[f"d17_{safe_category}_recall_loss"] = recall_loss.detach()
        stats[f"d17_{safe_category}_zero_profile_loss"] = zero_profile_loss.detach()
        stats[f"d17_{safe_category}_row_shift_loss"] = row_shift_loss.detach()
        stats[f"d17_{safe_category}_row_soft_shift_px"] = row_soft_shift.detach()
        stats[f"d17_{safe_category}_row_soft_abs_shift_px"] = row_soft_abs_shift.detach()
        stats[f"d17_{safe_category}_row_zero_l1"] = row_zero_l1.detach()
        stats[f"d17_{safe_category}_col_profile_loss"] = col_loss.detach()
        stats[f"d17_{safe_category}_orientation_loss"] = orientation_loss.detach()
        stats[f"d17_{safe_category}_crop_pixels"] = crop_pixels.detach()
        stats[f"d17_{safe_category}_gt_edge_pixels"] = gt_edge_pixels.detach()
        stats[f"d17_{safe_category}_render_edge_pixels"] = render_edge_pixels.detach()

    if not valid_losses:
        return zero, stats

    total_weight = torch.stack(valid_weights).sum().clamp_min(1e-6)
    loss = torch.stack(valid_losses).sum() / total_weight
    stats["d17_projected_structure_active"] = torch.ones((), device=device, dtype=dtype)
    stats["d17_projected_structure_loss"] = loss.detach()
    stats["d17_projected_structure_edge_f1_loss"] = (torch.stack(edge_f1_losses).sum() / total_weight).detach()
    stats["d17_projected_structure_precision_loss"] = (torch.stack(precision_losses).sum() / total_weight).detach()
    stats["d17_projected_structure_recall_loss"] = (torch.stack(recall_losses).sum() / total_weight).detach()
    stats["d17_projected_structure_zero_profile_loss"] = (torch.stack(zero_profile_losses).sum() / total_weight).detach()
    stats["d17_projected_structure_row_shift_loss"] = (torch.stack(row_shift_losses).sum() / total_weight).detach()
    stats["d17_projected_structure_row_soft_shift_px"] = (torch.stack(row_soft_shifts).sum() / total_weight).detach()
    stats["d17_projected_structure_row_soft_abs_shift_px"] = (torch.stack(row_soft_abs_shifts).sum() / total_weight).detach()
    stats["d17_projected_structure_col_profile_loss"] = (torch.stack(col_profile_losses).sum() / total_weight).detach()
    stats["d17_projected_structure_orientation_loss"] = (torch.stack(orientation_losses).sum() / total_weight).detach()
    stats["d17_projected_structure_crop_pixels"] = crop_pixels_total.detach()
    stats["d17_projected_structure_gt_edge_pixels"] = gt_edge_pixels_total.detach()
    stats["d17_projected_structure_render_edge_pixels"] = render_edge_pixels_total.detach()
    return loss, stats


def edge_loss(network_output, gt, weight_map=None):
    return weighted_l1_loss(sobel_edges(network_output), sobel_edges(gt), weight_map)



# Import D22 high-error region HF suppression
from utils.d22_higherr_hf_loss import d22_higherr_region_hf_suppression
