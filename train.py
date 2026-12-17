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

import csv
import json
import math
import os
import random
import torch
import torch.nn.functional as F
import torchvision
from pathlib import Path
from PIL import Image
from random import randint
from utils.gabor_frequency import FrequencyCutoff
from utils.loss_utils import l1_loss, ssim, weighted_l1_loss, weighted_ssim, edge_loss, alpha_edge_alignment_loss, projected_structure_alignment_loss, sample_boundary_responsibility_for_gabors, boundary_point_pull_loss, validate_boundary_row_shift_sign_convention, compute_crop_gating_weights, gabor_angle_regularization, gabor_kernel_consistency_regularization, build_gabor_confidence_map, gabor_confidence_regularization, hfleak_regularization, build_sky_band_prior, build_d14_spatial_structure_support_map, build_d15_category_structure_support_maps, sky_band_energy_regularization, sky_band_opacity_scale_regularization, sample_sky_prior_for_gabors, sample_subject_prior_for_gabors, sobel_edges
from utils.d25_lifecycle import unpack_sky_risk_sample
from gabor_renderer import render, network_gui
import sys
from scene import Scene, GaborModel
from utils.general_utils import safe_state
import uuid
from tqdm import tqdm
from utils.image_utils import psnr, render_net_image
from argparse import ArgumentParser, Namespace
from arguments import ModelParams, PipelineParams, OptimizationParams
try:
    from torch.utils.tensorboard import SummaryWriter
    TENSORBOARD_FOUND = True
except ImportError:
    TENSORBOARD_FOUND = False

def current_gpu_memory_gb():
    return torch.cuda.memory_allocated() / (1024 ** 3)

def safe_stop_reason(opt, gabors):
    if not opt.safe_stop:
        return None
    points = len(gabors.get_xyz)
    if opt.max_points > 0 and points >= opt.max_points:
        return f"point count {points} reached --max_points {opt.max_points}"
    if opt.max_gpu_mem_gb > 0 and current_gpu_memory_gb() >= opt.max_gpu_mem_gb:
        return f"GPU memory {current_gpu_memory_gb():.2f} GiB reached --max_gpu_mem_gb {opt.max_gpu_mem_gb:.2f}"
    return None

def save_safe_stop_state(scene, gabors, iteration):
    print("\n[ITER {}] Saving safe-stop Gabors".format(iteration))
    scene.save(iteration)
    torch.save((gabors.capture(), iteration), scene.model_path + "/chkpnt_safe_stop_" + str(iteration) + ".pth")


def handle_training_exception(opt, scene, gabors, iteration, error):
    if not (opt.safe_stop or opt.stop_on_training_exception):
        return False
    print("\n[ITER {}] Safe stop after training exception: {}: {}".format(iteration, type(error).__name__, error))
    try:
        torch.cuda.empty_cache()
    except Exception:
        pass
    if opt.save_on_safe_stop:
        try:
            save_safe_stop_state(scene, gabors, iteration)
        except Exception as save_error:
            print("\n[ITER {}] Safe-stop save failed: {}: {}".format(iteration, type(save_error).__name__, save_error))
    return True


@torch.no_grad()
def render_test_set_after_training(scene, gabors, pipe, background, model_path, iteration, limit=0):
    test_cameras = scene.getTestCameras()
    if limit and limit > 0:
        test_cameras = test_cameras[:limit]

    if len(test_cameras) == 0:
        print("No test cameras found; skipping test render export.")
        return

    test_dir = os.path.join(model_path, 'test', f'ours_{iteration}')
    renders_dir = os.path.join(test_dir, 'renders')
    gt_dir = os.path.join(test_dir, 'gt')
    os.makedirs(renders_dir, exist_ok=True)
    os.makedirs(gt_dir, exist_ok=True)

    print(f"Rendering {len(test_cameras)} test cameras to {test_dir}")
    for viewpoint in tqdm(test_cameras, desc="render test cameras"):
        render_pkg = render(viewpoint, gabors, pipe, background)
        image = torch.clamp(render_pkg['render'], 0.0, 1.0)
        gt_image = torch.clamp(viewpoint.original_image.to("cuda"), 0.0, 1.0)
        image_name = Path(viewpoint.image_name).stem + ".png"
        torchvision.utils.save_image(image, os.path.join(renders_dir, image_name))
        torchvision.utils.save_image(gt_image, os.path.join(gt_dir, image_name))
        torch.cuda.synchronize()

    torch.cuda.empty_cache()


def point_growth_stop_reason(opt, before_points, after_points):
    if not opt.safe_stop:
        return None
    growth = after_points - before_points
    if opt.max_point_growth_per_densify > 0 and growth > opt.max_point_growth_per_densify:
        return f"point growth {growth} exceeded --max_point_growth_per_densify {opt.max_point_growth_per_densify}"
    if opt.max_point_growth_ratio_per_densify > 0 and before_points > 0:
        growth_ratio = after_points / before_points
        if growth_ratio > opt.max_point_growth_ratio_per_densify:
            return f"point growth ratio {growth_ratio:.3f} exceeded --max_point_growth_ratio_per_densify {opt.max_point_growth_ratio_per_densify:.3f}"
    return None


def scheduled_weight(base_weight, iteration, start_iter, warmup_iters, schedule="linear"):
    if base_weight <= 0 or iteration < start_iter:
        return 0.0
    if warmup_iters <= 0:
        return base_weight
    if schedule == "linear":
        progress = min(max((iteration - start_iter + 1) / warmup_iters, 0.0), 1.0)
    else:
        progress = min(max((iteration - start_iter) / warmup_iters, 0.0), 1.0)
    return base_weight * frequency_schedule_value(progress, schedule)


def build_regularizer_mask(mode, value_map, render_pkg, gabor_confidence_map, floor=0.0, threshold=0.0):
    mode = str(mode or "none")
    if mode == "none":
        return None

    if mode in {"alpha", "alpha_confidence"}:
        mask = render_pkg.get("rend_alpha", None)
        if mask is None:
            return None
        mask = mask.detach().to(device=value_map.device, dtype=value_map.dtype)
    else:
        mask = None

    if mode in {"confidence", "alpha_confidence"}:
        if gabor_confidence_map is None:
            if mode == "confidence":
                return None
        else:
            confidence = gabor_confidence_map.detach().to(device=value_map.device, dtype=value_map.dtype)
            if confidence.dim() == value_map.dim() - 1:
                confidence = confidence.unsqueeze(0)
            mask = confidence if mask is None else mask * confidence

    if mask is None:
        raise ValueError(f"Unknown regularizer mask mode: {mode}")

    while mask.dim() < value_map.dim():
        mask = mask.unsqueeze(0)
    if mask.shape != value_map.shape:
        mask = mask.expand_as(value_map)

    floor = float(floor)
    threshold = float(threshold)
    if threshold > 0.0:
        active = mask >= threshold
        mask = mask.clamp(0.0, 1.0)
        if floor > 0.0:
            mask = floor + (1.0 - floor) * mask
        mask = mask * active.to(dtype=mask.dtype)
    elif floor > 0.0:
        mask = floor + (1.0 - floor) * mask.clamp(0.0, 1.0)
    return mask


def _percentile_normalize_map(value_map, percentile):
    percentile = float(percentile)
    flat = value_map.detach().flatten()
    if flat.numel() == 0:
        return torch.zeros_like(value_map)
    scale = torch.quantile(flat, min(max(percentile / 100.0, 0.0), 1.0))
    scale = scale.clamp_min(torch.finfo(value_map.dtype).eps)
    return value_map / scale


def build_dist_structure_protect_map(gt_image, target_map, opt):
    if not getattr(opt, "dist_structure_protect", False):
        return None
    source = str(getattr(opt, "dist_structure_source", "gt_edge_hf") or "gt_edge_hf")
    if source != "gt_edge_hf":
        raise ValueError(f"Unknown dist_structure_source: {source}")

    image = gt_image.detach().to(device=target_map.device, dtype=target_map.dtype)
    if image.dim() == 4:
        image = image.squeeze(0)
    if image.dim() != 3:
        raise ValueError("dist_structure_protect expects gt_image with shape CxHxW")
    if image.size(0) >= 3:
        luminance = 0.299 * image[0:1] + 0.587 * image[1:2] + 0.114 * image[2:3]
    else:
        luminance = image[:1]

    edge = sobel_edges(luminance)
    blur_pixels = max(int(getattr(opt, "dist_structure_blur_pixels", 9) or 9), 1)
    if blur_pixels % 2 == 0:
        blur_pixels += 1
    if blur_pixels > 1:
        pad = blur_pixels // 2
        blurred = F.avg_pool2d(
            F.pad(luminance.unsqueeze(0), (pad, pad, pad, pad), mode="reflect"),
            kernel_size=blur_pixels,
            stride=1,
        ).squeeze(0)
    else:
        blurred = luminance
    hf = (luminance - blurred).abs()

    edge_norm = _percentile_normalize_map(edge, getattr(opt, "dist_structure_edge_percentile", 75.0))
    hf_norm = _percentile_normalize_map(hf, getattr(opt, "dist_structure_hf_percentile", 75.0))
    raw = torch.maximum(edge_norm, hf_norm)
    soft_width = float(getattr(opt, "dist_structure_soft_width", 0.15) or 0.15)
    soft_width = max(soft_width, torch.finfo(raw.dtype).eps)
    protect = ((raw - (1.0 - soft_width)) / soft_width).clamp(0.0, 1.0)
    protect = protect * protect * (3.0 - 2.0 * protect)

    while protect.dim() < target_map.dim():
        protect = protect.unsqueeze(0)
    if protect.shape[-2:] != target_map.shape[-2:]:
        protect = F.interpolate(
            protect.reshape(1, -1, protect.shape[-2], protect.shape[-1]),
            size=target_map.shape[-2:],
            mode="bilinear",
            align_corners=False,
        ).reshape(protect.shape[:-2] + target_map.shape[-2:])
    if protect.shape != target_map.shape:
        protect = protect.expand_as(target_map)
    return protect.detach().clamp(0.0, 1.0)


def apply_dist_structure_protection(mask, gt_image, value_map, opt):
    stats = {
        "dist_structure_protect_enabled": torch.zeros((), device=value_map.device, dtype=value_map.dtype),
        "dist_structure_protect_mean": torch.zeros((), device=value_map.device, dtype=value_map.dtype),
        "dist_structure_protect_max": torch.zeros((), device=value_map.device, dtype=value_map.dtype),
        "dist_mask_mean_before_structure": torch.ones((), device=value_map.device, dtype=value_map.dtype),
        "dist_mask_mean_after_structure": torch.ones((), device=value_map.device, dtype=value_map.dtype),
    }
    if not getattr(opt, "dist_structure_protect", False):
        return mask, stats

    if mask is None:
        mask = torch.ones_like(value_map)
    else:
        mask = mask.to(device=value_map.device, dtype=value_map.dtype)
    while mask.dim() < value_map.dim():
        mask = mask.unsqueeze(0)
    if mask.shape != value_map.shape:
        mask = mask.expand_as(value_map)

    protect = build_dist_structure_protect_map(gt_image, value_map, opt)
    strength = float(getattr(opt, "dist_structure_protect_strength", 0.5) or 0.0)
    protected_mask = mask * (1.0 - strength * protect).clamp(0.0, 1.0)
    stats = {
        "dist_structure_protect_enabled": torch.ones((), device=value_map.device, dtype=value_map.dtype),
        "dist_structure_protect_mean": protect.mean().detach(),
        "dist_structure_protect_max": protect.max().detach(),
        "dist_mask_mean_before_structure": mask.mean().detach(),
        "dist_mask_mean_after_structure": protected_mask.mean().detach(),
    }
    return protected_mask, stats


def reduce_regularizer_map(value_map, mask=None, min_pixels=16):
    if mask is None:
        raw = value_map.mean()
        stats = {
            "mask_valid": torch.ones((), device=value_map.device, dtype=value_map.dtype),
            "mask_mean": torch.ones((), device=value_map.device, dtype=value_map.dtype),
            "mask_pixels": torch.full((), float(value_map.numel()), device=value_map.device, dtype=value_map.dtype),
        }
        return raw, stats

    mask = mask.to(device=value_map.device, dtype=value_map.dtype)
    positive = mask > 0
    pixel_count = positive.to(dtype=value_map.dtype).sum()
    mask_mean = mask.mean()
    min_pixels = max(int(min_pixels), 1)
    if pixel_count.item() < min_pixels:
        raw = torch.zeros((), device=value_map.device, dtype=value_map.dtype)
        stats = {
            "mask_valid": torch.zeros((), device=value_map.device, dtype=value_map.dtype),
            "mask_mean": mask_mean.detach(),
            "mask_pixels": pixel_count.detach(),
        }
        return raw, stats

    denom = mask.sum().clamp_min(torch.finfo(value_map.dtype).eps)
    raw = (value_map * mask).sum() / denom
    stats = {
        "mask_valid": torch.ones((), device=value_map.device, dtype=value_map.dtype),
        "mask_mean": mask_mean.detach(),
        "mask_pixels": pixel_count.detach(),
    }
    return raw, stats


def frequency_schedule_value(progress, schedule):
    progress = min(max(float(progress), 0.0), 1.0)
    if schedule == "cosine":
        return 0.5 - 0.5 * math.cos(math.pi * progress)
    if schedule == "linear":
        return progress
    if schedule == "hard":
        return 1.0 if progress >= 1.0 else 0.0
    raise ValueError(f"Unknown gabor_frequency_schedule: {schedule}")


def build_gabor_frequency_mask(iteration, num_bands, opt, device, dtype):
    if not opt.gabor_frequency_warmup:
        return None
    if num_bands <= 0:
        raise ValueError("num_bands must be positive")

    if opt.gabor_frequency_min_bands != 1:
        raise ValueError("min_bands is obsolete; configure a cutoff in cycles/pixel")
    start = int(opt.gabor_frequency_warmup_start_iter)
    end = int(opt.gabor_frequency_warmup_end_iter)
    if end <= start:
        raise ValueError("Frequency warmup end must exceed start")
    progress = frequency_schedule_value((iteration-start)/(end-start), opt.gabor_frequency_schedule)
    if progress >= 1:
        return None  # Fully open at convergence and in ordinary saved-model rendering.
    cutoff = float(getattr(opt, "gabor_frequency_initial_cutoff", 0.0625))
    if not math.isfinite(cutoff) or cutoff <= 0:
        raise ValueError("Initial frequency cutoff must be positive cycles/pixel")
    return FrequencyCutoff(cutoff / max(1-progress, 1e-6),
                           detach_geometry=getattr(opt, "gabor_gate_detach_geometry", False))


def build_hfleak_low_band_mask(num_bands, low_bands, device, dtype, cutoff=0.125):
    if num_bands <= 0:
        raise ValueError("num_bands must be positive")
    if low_bands != 1:
        raise ValueError("HF low_bands is obsolete; configure hfleak_lowpass_cutoff in cycles/pixel")
    if not math.isfinite(cutoff) or cutoff <= 0:
        raise ValueError("HF lowpass cutoff must be positive cycles/pixel")
    return FrequencyCutoff(float(cutoff))


def load_image_weight_table(source_path, weights_path, preferred_column):
    if not weights_path:
        return {}
    if os.path.isabs(weights_path):
        path = weights_path
    else:
        dataset_relative_path = os.path.join(source_path, weights_path)
        project_relative_path = os.path.abspath(weights_path)
        path = dataset_relative_path if os.path.exists(dataset_relative_path) else project_relative_path
    table = {}
    with open(path, newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            image_name = row.get("image") or row.get("image_name") or row.get("name")
            if not image_name:
                continue
            value = row.get(preferred_column) or row.get("weight")
            if value in (None, ""):
                continue
            stem = os.path.splitext(os.path.basename(image_name))[0]
            table[stem] = float(value)
    return table


def _parse_d14_categories(categories):
    return {category.strip() for category in str(categories).split(",") if category.strip()}


def _ordered_d15_categories(categories):
    ordered = [category.strip() for category in str(categories).split(",") if category.strip()]
    if not ordered:
        raise ValueError("--d15_category_names must contain at least one category")
    return ordered


def _parse_d15_float_list(value, expected_len, name):
    values = [float(item.strip()) for item in str(value).split(",") if item.strip()]
    if len(values) != expected_len:
        raise ValueError(f"--{name} expects {expected_len} comma-separated values, got {len(values)}")
    return values


def _parse_d15_bool_list(value, expected_len, name):
    parsed = []
    for item in str(value).split(","):
        token = item.strip().lower()
        if not token:
            continue
        if token in ("true", "1", "yes", "y", "on"):
            parsed.append(True)
        elif token in ("false", "0", "no", "n", "off"):
            parsed.append(False)
        else:
            raise ValueError(f"--{name} contains invalid boolean value: {item}")
    if len(parsed) != expected_len:
        raise ValueError(f"--{name} expects {expected_len} comma-separated values, got {len(parsed)}")
    return parsed


def resolve_d14_crop_spec_path(source_path, crop_spec):
    if crop_spec:
        candidate = Path(crop_spec)
        if candidate.is_absolute():
            return candidate
        if candidate.exists():
            return candidate
        return Path(source_path) / candidate
    raise ValueError("Crop-based supervision requires a scene-specific crop specification.")


def load_d14_crop_spec(source_path, images_dir, crop_spec, allowed_categories, valid_image_stems=None):
    spec_path = resolve_d14_crop_spec_path(source_path, crop_spec)
    if not spec_path.exists():
        raise FileNotFoundError(f"D14 crop spec not found: {spec_path}")
    with open(spec_path, "r", encoding="utf-8") as handle:
        spec = json.load(handle)
    if spec.get("coordinate_mode") != "pixel_xyxy":
        raise ValueError("D14 crop spec requires coordinate_mode='pixel_xyxy'")
    valid_stems = set(valid_image_stems) if valid_image_stems is not None else None
    image_root = Path(source_path) / images_dir
    crop_index = {}
    skipped_missing_image = 0
    skipped_non_train = 0
    for crop in spec.get("crops", []):
        category = crop.get("category")
        if allowed_categories and category not in allowed_categories:
            continue
        image_name = crop.get("image")
        box = crop.get("box_xyxy")
        crop_id = crop.get("id")
        if not image_name or not box or len(box) != 4:
            raise ValueError(f"Invalid D14 crop entry: {crop}")
        stem = Path(image_name).stem
        if valid_stems is not None and stem not in valid_stems:
            skipped_non_train += 1
            continue
        image_path = None
        image_stem = Path(image_name).stem
        candidates = [
            image_root / image_name,
            image_root / f"{image_stem}.png",
            image_root / f"{image_stem}.jpg",
            image_root / f"{image_stem}.jpeg",
            Path(source_path) / image_name,
        ]
        for candidate in candidates:
            if candidate.exists():
                image_path = candidate
                break
        if image_path is None:
            skipped_missing_image += 1
            continue
        with Image.open(image_path) as image:
            orig_w, orig_h = image.size
        crop_index.setdefault(stem, []).append({
            "id": crop_id,
            "category": category,
            "box_xyxy": [float(value) for value in box],
            "orig_width": float(orig_w),
            "orig_height": float(orig_h),
        })
    if not crop_index:
        raise ValueError("D14 crop spec has no crops matching current training cameras after filtering")
    if skipped_non_train > 0 or skipped_missing_image > 0:
        print(f"D14 crop loader skipped {skipped_non_train} non-training crops and {skipped_missing_image} missing-image crops")
    return crop_index


def build_d14_view_category_masks(viewpoint_cam, d14_crop_index, mask_cache, device, dtype):
    if not d14_crop_index:
        return {}
    crops = d14_crop_index.get(viewpoint_cam.image_name)
    if not crops:
        return {}
    height = int(viewpoint_cam.image_height)
    width = int(viewpoint_cam.image_width)
    cache_key = (viewpoint_cam.image_name, height, width, str(device), str(dtype))
    if cache_key in mask_cache:
        return mask_cache[cache_key]
    category_masks = {}
    for crop in crops:
        orig_w = max(float(crop["orig_width"]), 1.0)
        orig_h = max(float(crop["orig_height"]), 1.0)
        sx = float(width) / orig_w
        sy = float(height) / orig_h
        x0, y0, x1, y1 = crop["box_xyxy"]
        ix0 = max(min(int(round(x0 * sx)), width), 0)
        iy0 = max(min(int(round(y0 * sy)), height), 0)
        ix1 = max(min(int(round(x1 * sx)), width), 0)
        iy1 = max(min(int(round(y1 * sy)), height), 0)
        if ix1 <= ix0 or iy1 <= iy0:
            continue
        category = crop["category"]
        mask = category_masks.get(category)
        if mask is None:
            mask = torch.zeros((1, 1, height, width), device=device, dtype=dtype)
            category_masks[category] = mask
        mask[:, :, iy0:iy1, ix0:ix1] = 1.0
    mask_cache[cache_key] = category_masks
    return category_masks


def _parse_crop_id_list(crop_ids):
    return [crop_id.strip() for crop_id in str(crop_ids).split(",") if crop_id.strip()]


def _selected_crop_ids(crop_ids):
    selected = set(_parse_crop_id_list(crop_ids))
    if not selected:
        raise ValueError("Local supervision requires explicit crop identifiers.")
    return selected


def _category_from_crop_id(crop_id):
    prefix, sep, suffix = str(crop_id).rpartition("_")
    if sep and suffix.isdigit() and prefix:
        return prefix
    return str(crop_id)


def _categories_from_crop_ids(crop_ids):
    return {_category_from_crop_id(crop_id) for crop_id in crop_ids}


def build_d21_view_crop_mask(viewpoint_cam, d14_crop_index, mask_cache, crop_ids, device, dtype):
    height = int(viewpoint_cam.image_height)
    width = int(viewpoint_cam.image_width)
    zero = torch.zeros((), device=device, dtype=dtype)
    stats = {
        "d21_roofhf_crop_pixels": zero,
        "d21_roofhf_crop_frac": zero,
        "d21_roofhf_matching_crops": zero,
    }
    if not d14_crop_index or not crop_ids:
        return None, stats
    crop_id_set = frozenset(crop_ids)
    cache_key = ("d21", viewpoint_cam.image_name, height, width, str(device), str(dtype), tuple(sorted(crop_id_set)))
    if cache_key in mask_cache:
        mask, cached_stats = mask_cache[cache_key]
        return mask, {key: value.to(device=device, dtype=dtype) for key, value in cached_stats.items()}
    crops = d14_crop_index.get(viewpoint_cam.image_name)
    if not crops:
        return None, stats
    mask = torch.zeros((1, 1, height, width), device=device, dtype=dtype)
    matching_crops = 0
    for crop in crops:
        if crop.get("id") not in crop_id_set:
            continue
        orig_w = max(float(crop["orig_width"]), 1.0)
        orig_h = max(float(crop["orig_height"]), 1.0)
        sx = float(width) / orig_w
        sy = float(height) / orig_h
        x0, y0, x1, y1 = crop["box_xyxy"]
        ix0 = max(min(int(round(x0 * sx)), width), 0)
        iy0 = max(min(int(round(y0 * sy)), height), 0)
        ix1 = max(min(int(round(x1 * sx)), width), 0)
        iy1 = max(min(int(round(y1 * sy)), height), 0)
        if ix1 <= ix0 or iy1 <= iy0:
            continue
        mask[:, :, iy0:iy1, ix0:ix1] = 1.0
        matching_crops += 1
    crop_pixels = (mask > 0.0).sum().to(dtype=dtype)
    stats = {
        "d21_roofhf_crop_pixels": crop_pixels,
        "d21_roofhf_crop_frac": mask.sum() / torch.as_tensor(float(mask.numel()), device=device, dtype=dtype).clamp_min(1.0),
        "d21_roofhf_matching_crops": torch.as_tensor(float(matching_crops), device=device, dtype=dtype),
    }
    if matching_crops <= 0 or crop_pixels.item() <= 0:
        mask = None
    mask_cache[cache_key] = (mask, {key: value.detach().cpu() for key, value in stats.items()})
    return mask, stats


def sample_train_camera(train_cameras, viewpoint_stack, sampling_weights):
    if sampling_weights:
        weights = [max(sampling_weights.get(cam.image_name, 1.0), 0.0) for cam in train_cameras]
        if sum(weights) > 0:
            return random.choices(train_cameras, weights=weights, k=1)[0], viewpoint_stack
    if not viewpoint_stack:
        viewpoint_stack = train_cameras.copy()
    return viewpoint_stack.pop(randint(0, len(viewpoint_stack)-1)), viewpoint_stack

def _d25_min_observed_points(opt):
    return int(getattr(opt, "d25_boundary_min_observed_points", getattr(opt, "d25_boundary_min_points", 16)) or 0)


def validate_d25_configuration(dataset, opt, *, check_output_path=True):
    if not getattr(opt, "d25_boundary_lifecycle", False):
        return
    errors = []
    model_path = getattr(dataset, "model_path", "")
    if check_output_path:
        if not model_path:
            errors.append("D25 requires an explicit --model_path; auto-generated output paths are not allowed")
        elif os.path.exists(model_path):
            errors.append(f"D25 output path already exists: {model_path}")
    if not getattr(opt, "safe_stop", False):
        errors.append("D25 requires --safe_stop")
    if not getattr(opt, "save_on_safe_stop", False):
        errors.append("D25 requires --save_on_safe_stop")
    for name in ("max_points", "max_gpu_mem_gb", "max_total_points", "max_new_points_per_densify"):
        if float(getattr(opt, name, 0) or 0) <= 0:
            errors.append(f"D25 requires --{name} > 0")
    if float(getattr(opt, "max_point_growth_per_densify", 0) or 0) <= 0 and float(getattr(opt, "max_point_growth_ratio_per_densify", 0) or 0) <= 0:
        errors.append("D25 requires at least one point-growth cap: --max_point_growth_per_densify or --max_point_growth_ratio_per_densify")
    if getattr(opt, "d20_gating_enabled", False):
        errors.append("D25 must not be combined with D20 gating")
    if getattr(opt, "d21_roofhf_guard_enabled", False) or float(getattr(opt, "lambda_d21_roofhf_guard", 0.0) or 0.0) > 0.0:
        errors.append("D25 must not be combined with D21 roof-HF guard")
    if getattr(opt, "d18_boundary_responsibility", False):
        errors.append("D25 must not be combined with legacy D18 lifecycle routing (--d18_boundary_responsibility)")
    if not getattr(opt, "d18_boundary_use_crop_masks", True):
        errors.append("D25 requires D18 boundary sampler crop masks enabled")
    if int(getattr(opt, "d25_boundary_min_observations", 0) or 0) < 1:
        errors.append("D25 requires --d25_boundary_min_observations >= 1")
    if _d25_min_observed_points(opt) < 1:
        errors.append("D25 requires --d25_boundary_min_observed_points >= 1")
    for name in ("d25_boundary_clone_threshold", "d25_boundary_split_threshold", "d25_boundary_support_threshold", "d25_boundary_reset_threshold", "d25_boundary_reset_target"):
        value = float(getattr(opt, name, 0.0) or 0.0)
        if value < 0.0 or value > 1.0:
            errors.append(f"D25 requires --{name} in [0, 1]")
    if errors:
        raise ValueError("Invalid D25 configuration:\n  - " + "\n  - ".join(errors))


def validate_total_loss_regularizer_configuration(opt):
    errors = []
    for name in ("dist_start_iter", "normal_start_iter", "dist_warmup_iters", "normal_warmup_iters"):
        if int(getattr(opt, name, 0) or 0) < 0:
            errors.append(f"--{name} must be >= 0")
    for name in ("dist_warmup_schedule", "normal_warmup_schedule"):
        if getattr(opt, name, "") not in {"linear", "cosine", "hard"}:
            errors.append(f"--{name} must be one of: linear, cosine, hard")
    for name in ("dist_mask_mode", "normal_mask_mode"):
        if getattr(opt, name, "") not in {"none", "alpha", "confidence", "alpha_confidence"}:
            errors.append(f"--{name} must be one of: none, alpha, confidence, alpha_confidence")
    if getattr(opt, "dist_structure_source", "gt_edge_hf") not in {"gt_edge_hf"}:
        errors.append("--dist_structure_source must be one of: gt_edge_hf")
    for name in ("dist_mask_floor", "normal_mask_floor", "dist_mask_threshold", "normal_mask_threshold", "dist_structure_protect_strength", "dist_structure_soft_width"):
        value = float(getattr(opt, name, 0.0) or 0.0)
        if not 0.0 <= value <= 1.0:
            errors.append(f"--{name} must be in [0, 1]")
    for name in ("dist_structure_edge_percentile", "dist_structure_hf_percentile"):
        value = float(getattr(opt, name, 0.0) or 0.0)
        if not 0.0 < value <= 100.0:
            errors.append(f"--{name} must be in (0, 100]")
    if int(getattr(opt, "dist_structure_blur_pixels", 0) or 0) < 1:
        errors.append("--dist_structure_blur_pixels must be >= 1")
    if int(getattr(opt, "regularizer_mask_min_pixels", 0) or 0) < 1:
        errors.append("--regularizer_mask_min_pixels must be >= 1")
    if errors:
        raise ValueError("Invalid total-loss regularizer configuration:\n  - " + "\n  - ".join(errors))


def validate_w06_subject_densify_configuration(dataset, opt, train_cameras=None):
    """Validate the stateless W06-B1 gradient-scale route before training."""
    if not getattr(opt, "w06_subject_densify", False):
        return

    errors = []
    if getattr(opt, "w06_subject_densify_mode", "") != "gradient_scale":
        errors.append("W06-B1 supports only --w06_subject_densify_mode gradient_scale")

    weight_maps = str(getattr(dataset, "weight_maps", "") or "")
    if not weight_maps:
        errors.append("W06-B1 requires an explicit --weight_maps directory")
    else:
        if os.path.isabs(weight_maps):
            weight_map_root = weight_maps
        else:
            dataset_relative_root = os.path.join(dataset.source_path, weight_maps)
            project_relative_root = os.path.abspath(weight_maps)
            weight_map_root = dataset_relative_root if os.path.isdir(dataset_relative_root) else project_relative_root
        if not os.path.isdir(weight_map_root):
            errors.append(f"W06-B1 weight-map directory does not exist: {weight_map_root}")
    weight_map_scale = float(getattr(dataset, "weight_map_scale", 1.0))
    if not math.isfinite(weight_map_scale) or not math.isclose(weight_map_scale, 1.0, rel_tol=0.0, abs_tol=1e-8):
        errors.append("W06-B1 requires --weight_map_scale 1.0 so map floor/ceiling remain calibrated")

    map_floor = float(getattr(opt, "w06_subject_densify_map_floor", 0.0))
    map_ceiling = float(getattr(opt, "w06_subject_densify_map_ceiling", 1.0))
    if not math.isfinite(map_floor) or not math.isfinite(map_ceiling) or not 0.0 <= map_floor < map_ceiling <= 1.0:
        errors.append("W06-B1 requires 0 <= --w06_subject_densify_map_floor < --w06_subject_densify_map_ceiling <= 1")

    background_weight = float(getattr(opt, "w06_subject_densify_background_weight", 0.0))
    subject_weight = float(getattr(opt, "w06_subject_densify_subject_weight", 0.0))
    if not all(math.isfinite(value) for value in (background_weight, subject_weight)) or not 0.0 <= background_weight <= 1.0 <= subject_weight <= 2.0:
        errors.append("W06-B1 requires 0 <= background weight <= 1 <= subject weight <= 2")
    for name in ("w06_subject_densify_min_pixels", "w06_subject_densify_min_points"):
        if int(getattr(opt, name, 0) or 0) < 1:
            errors.append(f"W06-B1 requires --{name} >= 1")
    if int(getattr(opt, "w06_subject_densify_start_iter", 0) or 0) < 0:
        errors.append("W06-B1 requires --w06_subject_densify_start_iter >= 0")
    if int(getattr(opt, "w06_subject_densify_warmup_iters", 0) or 0) < 0:
        errors.append("W06-B1 requires --w06_subject_densify_warmup_iters >= 0")
    if getattr(opt, "w06_subject_densify_warmup_schedule", "") not in {"linear", "cosine", "hard"}:
        errors.append("W06-B1 requires a linear, cosine, or hard warmup schedule")

    if int(getattr(opt, "densification_interval", 0) or 0) < 1:
        errors.append("W06-B1 requires --densification_interval >= 1")
    densify_from = int(getattr(opt, "densify_from_iter", 0) or 0)
    densify_until = int(getattr(opt, "densify_until_iter", 0) or 0)
    if densify_until <= densify_from:
        errors.append("W06-B1 requires --densify_until_iter > --densify_from_iter")
    if int(getattr(opt, "w06_subject_densify_start_iter", 0) or 0) >= densify_until:
        errors.append("W06-B1 start iteration must be before --densify_until_iter")

    if not getattr(opt, "safe_stop", False) or not getattr(opt, "save_on_safe_stop", False):
        errors.append("W06-B1 requires --safe_stop and --save_on_safe_stop")
    for name in ("max_points", "max_gpu_mem_gb", "max_total_points", "max_new_points_per_densify"):
        if float(getattr(opt, name, 0) or 0) <= 0:
            errors.append(f"W06-B1 requires --{name} > 0")
    if float(getattr(opt, "max_point_growth_per_densify", 0) or 0) <= 0 and float(getattr(opt, "max_point_growth_ratio_per_densify", 0) or 0) <= 0:
        errors.append("W06-B1 requires at least one point-growth cap")

    if train_cameras is not None:
        missing_maps = [camera.image_name for camera in train_cameras if getattr(camera, "loss_weight_map", None) is None]
        if missing_maps:
            errors.append("W06-B1 is missing weight maps for training cameras: " + ", ".join(missing_maps[:8]))
        elif train_cameras:
            tolerance = 1.0 / 255.0 + 1e-6
            for camera in train_cameras:
                weight_map = camera.loss_weight_map
                if not torch.isfinite(weight_map).all().item():
                    errors.append(f"W06-B1 weight map for {camera.image_name} contains non-finite values")
                    break
                map_min = float(weight_map.min().item())
                map_max = float(weight_map.max().item())
                if map_min < map_floor - tolerance or map_max > map_ceiling + tolerance:
                    errors.append(
                        f"W06-B1 weight map for {camera.image_name} is outside "
                        f"[{map_floor}, {map_ceiling}] (found [{map_min}, {map_max}])"
                    )
                    break

    if errors:
        raise ValueError("Invalid W06-B1 configuration:\n  - " + "\n  - ".join(errors))


def validate_d25_crop_coverage(opt, d14_crop_index):
    if not getattr(opt, "d25_boundary_lifecycle", False):
        return
    categories = _parse_d14_categories(getattr(opt, "d25_boundary_categories", ""))
    if not categories:
        raise ValueError("D25 requires at least one --d25_boundary_categories entry")
    if "roof_sky_boundary" not in categories:
        raise ValueError("D25 v1 requires roof_sky_boundary in --d25_boundary_categories")
    matching_crops = 0
    for crops in (d14_crop_index or {}).values():
        for crop in crops:
            if crop.get("category") in categories:
                matching_crops += 1
    if matching_crops <= 0:
        raise ValueError("D25 found no training-view crops for the requested boundary categories")


def training(dataset, opt, pipe, testing_iterations, saving_iterations, checkpoint_iterations, checkpoint,
             *, frequency_probe=None):
    if opt.gabor_confidence_gate:
        raise ValueError("GT-conditioned forward gate was removed; use --gabor_confidence_regularizer with --weight_maps")
    if opt.gabor_freq_band_decoupling or opt.gabor_confidence_band_gate:
        raise ValueError("Index-based frequency bands are obsolete; use physical cutoffs")
    if opt.gabor_confidence_regularizer and not dataset.weight_maps:
        raise ValueError("Confidence supervision requires --weight_maps; the old configuration silently did nothing")
    if opt.gabor_confidence_regularizer and opt.lambda_gabor_confidence <= 0:
        raise ValueError("Confidence supervision requires positive --lambda_gabor_confidence")
    validate_w06_subject_densify_configuration(dataset, opt)
    validate_d25_configuration(dataset, opt)
    if opt.sky_band_d3_protect and opt.sky_band_w05_protect:
        raise ValueError("--sky_band_d3_protect and --sky_band_w05_protect are mutually exclusive")
    if opt.sky_densify_risk_opacity_reset and opt.sky_densify_risk_edge_aware_reset:
        raise ValueError("Use only one sky-risk opacity reset mode")
    first_iter = 0
    tb_writer = prepare_output_and_logger(dataset)
    gabors = GaborModel(dataset.sh_degree)
    scene = Scene(dataset, gabors)
    train_cameras = scene.getTrainCameras()
    track_position = None
    track_scale = None
    directional = getattr(opt, "gabor_track_direction", False)
    all_rays = getattr(opt, "gabor_track_all_rays", False)
    track_support = getattr(opt, "gabor_track_support", False)
    support_refresh = getattr(opt, "gabor_track_support_refresh", False)
    support_density = getattr(opt, "gabor_track_support_density", False)
    support_blend = getattr(opt, "gabor_track_support_blend", False)
    transfer = getattr(opt, "gabor_track_transfer", False)
    all_seeds = getattr(opt, "gabor_track_all_seeds", False)
    visibility_weight = getattr(opt, "gabor_visibility_weight", 0.)
    seed_fit = getattr(opt, "gabor_seed_fit", False)
    receiver_fit = getattr(opt, "gabor_receiver_fit", False)
    visibility_scale = getattr(opt, "gabor_visibility_scale", False)
    conflict_guard = getattr(opt, "gabor_conflict_guard", False)
    reprojection_band = getattr(opt, "gabor_reprojection_band", False)
    shared_support = getattr(opt, "gabor_shared_support", False)
    bounded_fit = getattr(opt, "gabor_bounded_seed_fit", False)
    xyz_impulse = getattr(opt, "gabor_xyz_impulse_rms", 0.)
    if not 0 <= xyz_impulse < float("inf") or (xyz_impulse and not transfer):
        raise ValueError("XYZ innovation control requires a nonnegative finite value and track transfer")
    if xyz_impulse:
        from utils.gabor_position_impulse import limit_xyz_innovation
    if bounded_fit and not seed_fit:
        raise ValueError("Bounded seed fitting requires seed fitting")
    if shared_support and not (receiver_fit and reprojection_band):
        raise ValueError("Shared support requires receiver fitting and reprojection bands")
    if reprojection_band and not (seed_fit and visibility_weight):
        raise ValueError("Reprojection support requires seed fit and visibility supervision")
    if conflict_guard and not (receiver_fit and visibility_scale):
        raise ValueError("Conflict guard requires receiver initialization and visibility scale gradients")
    if getattr(opt, "gabor_share_clone_opacity", False) and getattr(opt, "gabor_budget_clone_opacity", False):
        raise ValueError("Select one clone opacity policy")
    if visibility_scale and not visibility_weight:
        raise ValueError("Visibility scale derivatives require positive visibility weight")
    if receiver_fit and not seed_fit:
        raise ValueError("Receiver fit requires joint seed initialization")
    if seed_fit and (not all_seeds or support_refresh):
        raise ValueError("Joint initialization requires all seeds and replaces support refresh")
    if not 0 <= visibility_weight < float('inf') or (visibility_weight and not all_seeds):
        raise ValueError("Visibility supervision needs a nonnegative weight and --gabor_track_all_seeds")
    if all_seeds and not transfer:
        raise ValueError("All-seed initialization requires --gabor_track_transfer")
    gabors.preserve_structure_grad = getattr(opt, "gabor_preserve_structure_grad", False)
    if transfer:
        if not (track_support and gabors.preserve_structure_grad):
            raise ValueError("Track transfer requires support and preserved structural gradients")
        gabors.track_ids = torch.arange(len(gabors.get_xyz), device=gabors.get_xyz.device)
    if support_density and support_blend:
        raise ValueError("Choose one coverage comparison")
    if (support_density or support_blend) and not support_refresh:
        raise ValueError("Coverage comparison requires --gabor_track_support_refresh")
    if support_refresh and not track_support:
        raise ValueError("Support refresh requires --gabor_track_support")
    if track_support and (not all_rays or not getattr(opt, "gabor_track_scale_recover", False)
                          or getattr(opt, "gabor_surface_scale", False)):
        raise ValueError("Track support needs full rays and scale recovery without a second initializer")
    if all_rays and not directional:
        raise ValueError("Full track evidence requires --gabor_track_direction")
    if directional and not getattr(opt, "gabor_track_scale", False):
        raise ValueError("Directional votes require --gabor_track_scale")
    if getattr(opt, "gabor_track_scale_recover", False) and not getattr(opt, "gabor_track_scale", False):
        raise ValueError("Scale recovery requires --gabor_track_scale")
    if getattr(opt, "gabor_track_scale", False) and not getattr(opt, "gabor_track_position", False):
        raise ValueError("Track scale checks require the registered observations from --gabor_track_position")
    if getattr(opt, "gabor_track_position", False):
        if checkpoint:
            raise ValueError("Initial COLMAP position correction requires a fresh run with verified point order")
        from utils.gabor_track_position import build_track_position
        track_position = build_track_position(gabors.get_xyz, train_cameras, dataset.source_path, dataset.model_path)
    if getattr(opt, "gabor_surface_scale", False) and not checkpoint:
        from utils.gabor_surface_scale import initialize_surface_scales
        initialize_surface_scales(gabors, train_cameras, dataset.source_path, dataset.model_path)
    if getattr(opt, "gabor_track_scale", False):
        from utils.gabor_track_scale import TrackScale
        recovery = opt.scaling_lr if getattr(opt, "gabor_track_scale_recover", False) else 0.
        track_scale = TrackScale(gabors, train_cameras, dataset.source_path, dataset.model_path, recovery,
                                 directional=directional, sample_limit=None if all_rays else 1024,
                                 transfer=transfer, all_seeds=all_seeds, conflict_guard=conflict_guard,
                                 reprojection_band=reprojection_band, shared_support=shared_support)
        if seed_fit:
            from utils.gabor_seed_fit import initialize_seed_fit
            from utils.gabor_visibility import DepthVisibility
            initialize_seed_fit(gabors, train_cameras, track_scale, bounded=bounded_fit)
            if hasattr(frequency_probe, "before_receiver"):
                frequency_probe.before_receiver(gabors, track_scale)
            if receiver_fit:
                from utils.gabor_receiver import initialize_receivers
                initialize_receivers(gabors, train_cameras, track_scale)
        elif track_support:
            track_scale.initialize_support(gabors, train_cameras, dataset.source_path,
                                           refresh=support_refresh, density=support_density,
                                           blend=support_blend)
            if visibility_weight:
                from utils.gabor_visibility import DepthVisibility, initialize_visibility
                initialize_visibility(gabors, train_cameras, track_scale)
        if hasattr(frequency_probe, "instrument_scale"):
            track_scale = frequency_probe.instrument_scale(
                track_scale, gabors, train_cameras, dataset.source_path, all_rays
            )
    if opt.gabor_confidence_regularizer:
        missing = [cam.image_name for cam in train_cameras if cam.loss_weight_map is None]
        if missing:
            raise ValueError(f"Confidence supervision is missing {len(missing)} training maps; examples: {missing[:5]}")
    with open(os.path.join(dataset.model_path, "frequency_config.json"), "w") as frequency_config_file:
        json.dump({
            "contract": "gabor_frequency_v2",
            "split_mode": opt.gabor_split_mode,
            "frequency_warmup": opt.gabor_frequency_warmup,
            "gate_detach_geometry": getattr(opt, "gabor_gate_detach_geometry", False),
            "track_position_before_densification": track_position is not None,
            "track_scale_before_densification": track_scale is not None,
            "track_scale_recover": getattr(opt, "gabor_track_scale_recover", False),
            "track_direction": directional,
            "track_all_rays": all_rays,
            "track_support": track_support,
            "track_support_refresh": support_refresh,
            "track_support_density": support_density,
            "track_support_blend": support_blend,
            "track_transfer": transfer,
            "track_all_seeds": all_seeds,
            "visibility_weight": visibility_weight,
            "seed_fit": seed_fit,
            "receiver_fit": receiver_fit,
            "visibility_scale": visibility_scale,
            "conflict_guard": conflict_guard,
            "reprojection_band": reprojection_band,
            "shared_support": shared_support,
            "bounded_seed_fit": bounded_fit,
            "share_clone_opacity": getattr(opt, "gabor_share_clone_opacity", False),
            "budget_clone_opacity": getattr(opt, "gabor_budget_clone_opacity", False),
            "preserve_structure_grad": gabors.preserve_structure_grad,
            "initial_cutoff_cycles_per_pixel": opt.gabor_frequency_initial_cutoff,
            "confidence_role": "training_regularizer_only",
            "confidence_enabled": opt.gabor_confidence_regularizer,
            "confidence_weight": opt.lambda_gabor_confidence,
            "confidence_cutoff_cycles_per_pixel": opt.gabor_confidence_frequency_cutoff,
            "confidence_map_count": sum(cam.loss_weight_map is not None for cam in train_cameras),
        }, frequency_config_file, indent=2)
    validate_w06_subject_densify_configuration(dataset, opt, train_cameras)
    sampling_weights = load_image_weight_table(dataset.source_path, dataset.image_sampling_weights, "sampling_weight")
    loss_weights = load_image_weight_table(dataset.source_path, dataset.image_loss_weights, "loss_weight")
    if sampling_weights:
        print(f"Loaded image sampling weights for {len(sampling_weights)} images")
    if loss_weights:
        print(f"Loaded image loss weights for {len(loss_weights)} images")
    d14_crop_index = None
    d14_mask_cache = {}
    d15_category_names = []
    d15_thresholds = None
    d15_strengths = None
    d15_floors = None
    d15_requires = None
    d16_alpha_edge_categories = []
    d16_category_weights = None
    d16_alpha_edge_active = opt.lambda_d16_alpha_edge > 0
    if d16_alpha_edge_active:
        d16_alpha_edge_categories = _ordered_d15_categories(opt.d16_alpha_edge_categories)
        d16_category_weights = _parse_d15_float_list(opt.d16_category_weights, len(d16_alpha_edge_categories), "d16_category_weights")
    d17_projected_structure_categories = []
    d17_category_weights = None
    d17_category_row_shift_weights = None
    d17_category_col_profile_weights = None
    d17_category_orientation_weights = None
    d17_projected_structure_active = opt.lambda_d17_projected_structure > 0
    if d17_projected_structure_active:
        d17_projected_structure_categories = _ordered_d15_categories(opt.d17_projected_structure_categories)
        d17_category_weights = _parse_d15_float_list(opt.d17_category_weights, len(d17_projected_structure_categories), "d17_category_weights")
        d17_category_row_shift_weights = _parse_d15_float_list(opt.d17_category_row_shift_weights, len(d17_projected_structure_categories), "d17_category_row_shift_weights")
        d17_category_col_profile_weights = _parse_d15_float_list(opt.d17_category_col_profile_weights, len(d17_projected_structure_categories), "d17_category_col_profile_weights")
        d17_category_orientation_weights = _parse_d15_float_list(opt.d17_category_orientation_weights, len(d17_projected_structure_categories), "d17_category_orientation_weights")
    d18_boundary_categories = []
    d18_boundary_active = opt.d18_boundary_responsibility
    if d18_boundary_active:
        d18_boundary_categories = _ordered_d15_categories(opt.d18_boundary_categories)
    d25_boundary_categories = []
    d25_boundary_active = opt.d25_boundary_lifecycle
    if d25_boundary_active:
        d25_boundary_categories = _ordered_d15_categories(opt.d25_boundary_categories)
    d19_boundary_categories = []
    d19_boundary_point_pull_active = opt.lambda_d19_boundary_point_pull > 0
    if d19_boundary_point_pull_active:
        d19_boundary_categories = _ordered_d15_categories(opt.d19_boundary_categories)
    d21_roofhf_guard_crop_ids = _parse_crop_id_list(opt.d21_roofhf_guard_crops)
    d21_roofhf_guard_active = opt.d21_roofhf_guard_enabled and opt.lambda_d21_roofhf_guard > 0
    d21_roofhf_guard_categories = _categories_from_crop_ids(d21_roofhf_guard_crop_ids)
    if d21_roofhf_guard_active:
        if not d21_roofhf_guard_crop_ids:
            raise ValueError("The local frequency guard requires explicit crop identifiers.")
        print(f"D21 roof-HF guard enabled for crops: {', '.join(d21_roofhf_guard_crop_ids)}")

    # D22: high-error region HF suppression
    d22_higherr_hf_active = opt.lambda_d22_higherr_hf_suppression > 0
    d22_crop_specs = []
    d22_crop_ids = set()
    if d22_higherr_hf_active:
        if opt.d22_higherr_hf_reference_json:
            ref_path = Path(opt.d22_higherr_hf_reference_json)
            if not ref_path.exists():
                raise FileNotFoundError(f"D22 reference JSON not found: {ref_path}")
            ref_data = json.loads(ref_path.read_text())
            all_crops = ref_data if isinstance(ref_data, list) else ref_data.get('crops', [])
            target_crop_ids = _selected_crop_ids(opt.d22_higherr_hf_crops)
            d22_crop_specs = [c for c in all_crops if c['id'] in target_crop_ids]
            d22_crop_ids = {c['id'] for c in d22_crop_specs}
            print(f"D22 high-error HF suppression enabled for {len(d22_crop_specs)} crops: {', '.join(sorted(d22_crop_ids))}")
            print(f"D22 error_percentile={opt.d22_higherr_hf_error_percentile}, min_points={opt.d22_higherr_hf_min_points}")
            print(f"D22 loss_mode={opt.d22_higherr_hf_loss_mode}, frequency_threshold={opt.d22_higherr_hf_frequency_threshold}, targeting_mode={opt.d22_higherr_hf_targeting_mode}, debug={opt.d22_higherr_hf_debug}")
        else:
            print("Warning: D22 active but no reference JSON provided, will not activate")

    # D23: sky/roof color-pollution suppression
    d23_sky_pollution_active = opt.lambda_d23_sky_pollution > 0
    d23_crop_specs = []
    d23_crop_ids = set()
    if d23_sky_pollution_active:
        if opt.d23_sky_pollution_reference_json:
            ref_path = Path(opt.d23_sky_pollution_reference_json)
            if not ref_path.exists():
                raise FileNotFoundError(f"D23 reference JSON not found: {ref_path}")
            ref_data = json.loads(ref_path.read_text())
            all_crops = ref_data if isinstance(ref_data, list) else ref_data.get('crops', [])
            target_crop_ids = _selected_crop_ids(opt.d23_sky_pollution_crops)
            d23_crop_specs = [c for c in all_crops if c['id'] in target_crop_ids]
            d23_crop_ids = {c['id'] for c in d23_crop_specs}
            print(f"D23 sky pollution suppression enabled for {len(d23_crop_specs)} crops: {', '.join(sorted(d23_crop_ids))}")
            print(f"D23 targeting_mode={opt.d23_sky_pollution_targeting_mode}, margins=(green={opt.d23_sky_pollution_green_margin}, dark={opt.d23_sky_pollution_dark_margin}, blue={opt.d23_sky_pollution_blue_margin})")
        else:
            print("Warning: D23 active but no reference JSON provided, will not activate")

    # D20: crop-local correction gating
    d20_gating_active = opt.d20_gating_enabled and d19_boundary_point_pull_active
    d20_gating_reference = {}
    d20_gating_crop_specs = {}
    d20_gating_last_check_iter = -999
    d20_gating_weights = {}
    if d20_gating_active:
        if not opt.d20_gating_reference_json:
            raise ValueError("Crop gating requires a reference file.")
        ref_path = Path(opt.d20_gating_reference_json)
        if not ref_path.exists():
            raise FileNotFoundError(f"D20 gating reference not found: {ref_path}")
        ref_data = json.loads(ref_path.read_text())
        d20_gating_reference = ref_data.get('crops', {})
        d20_gating_crop_ids = _selected_crop_ids(opt.d20_gating_crops)
        d20_gating_reference = {k: v for k, v in d20_gating_reference.items() if k in d20_gating_crop_ids}
        print(f"D20 gating enabled for crops: {', '.join(sorted(d20_gating_reference.keys()))}")
        print(f"D20 gating tolerance: edge_dens={opt.d20_gating_edge_dens_tolerance:.3f}, higherr_dens={opt.d20_gating_higherr_dens_tolerance:.3f}")

    if (
        opt.d14_spatial_relief
        or opt.d15_category_relief
        or (d16_alpha_edge_active and opt.d16_alpha_edge_use_crop_masks)
        or (d17_projected_structure_active and opt.d17_projected_structure_use_crop_masks)
        or (d18_boundary_active and opt.d18_boundary_use_crop_masks)
        or d25_boundary_active
        or (d19_boundary_point_pull_active and opt.d19_boundary_use_crop_masks)
        or d21_roofhf_guard_active
    ):
        if opt.d14_spatial_relief and not opt.sky_densify_risk:
            raise ValueError("--d14_spatial_relief requires --sky_densify_risk")
        if opt.d14_spatial_relief and not opt.sky_densify_risk_structure_support:
            raise ValueError("--d14_spatial_relief requires --sky_densify_risk_structure_support")
        if opt.d15_category_relief and not opt.sky_densify_risk:
            raise ValueError("--d15_category_relief requires --sky_densify_risk")
        if opt.d15_category_relief and not opt.sky_densify_risk_structure_support:
            raise ValueError("--d15_category_relief requires --sky_densify_risk_structure_support")
        relief_categories = set()
        if opt.d14_spatial_relief:
            relief_categories.update(_parse_d14_categories(opt.d14_relief_categories))
        if opt.d15_category_relief:
            d15_category_names = _ordered_d15_categories(opt.d15_category_names)
            d15_thresholds = _parse_d15_float_list(opt.d15_category_support_thresholds, len(d15_category_names), "d15_category_support_thresholds")
            d15_strengths = _parse_d15_float_list(opt.d15_category_support_strengths, len(d15_category_names), "d15_category_support_strengths")
            d15_floors = _parse_d15_float_list(opt.d15_category_relief_floors, len(d15_category_names), "d15_category_relief_floors")
            d15_requires = _parse_d15_bool_list(opt.d15_category_require_thresholds, len(d15_category_names), "d15_category_require_thresholds")
            relief_categories.update(d15_category_names)
        if d16_alpha_edge_active and opt.d16_alpha_edge_use_crop_masks:
            relief_categories.update(d16_alpha_edge_categories)
        if d17_projected_structure_active and opt.d17_projected_structure_use_crop_masks:
            relief_categories.update(d17_projected_structure_categories)
        if d18_boundary_active and opt.d18_boundary_use_crop_masks:
            relief_categories.update(d18_boundary_categories)
        if d25_boundary_active:
            relief_categories.update(d25_boundary_categories)
        if d19_boundary_point_pull_active and opt.d19_boundary_use_crop_masks:
            relief_categories.update(d19_boundary_categories)
        if d21_roofhf_guard_active:
            relief_categories.update(d21_roofhf_guard_categories)
        train_camera_stems = {cam.image_name for cam in train_cameras}
        d14_crop_index = load_d14_crop_spec(dataset.source_path, dataset.images, opt.d14_crop_spec, relief_categories, train_camera_stems)
        loaded_modes = []
        if opt.d14_spatial_relief:
            loaded_modes.append("D14 spatial relief")
        if opt.d15_category_relief:
            loaded_modes.append("D15 category relief")
        if d16_alpha_edge_active and opt.d16_alpha_edge_use_crop_masks:
            loaded_modes.append("D16 alpha-edge")
        if d17_projected_structure_active and opt.d17_projected_structure_use_crop_masks:
            loaded_modes.append("D17 projected-structure")
        if d18_boundary_active and opt.d18_boundary_use_crop_masks:
            loaded_modes.append("D18 boundary responsibility")
        if d25_boundary_active:
            loaded_modes.append("D25 boundary lifecycle")
        if d19_boundary_point_pull_active and opt.d19_boundary_use_crop_masks:
            loaded_modes.append("D19 boundary point-pull")
        if d21_roofhf_guard_active:
            loaded_modes.append("D21 roof-HF guard")
        print(f"Loaded {' + '.join(loaded_modes)} crops for {len(d14_crop_index)} images")
    validate_d25_crop_coverage(opt, d14_crop_index)
    if d25_boundary_active:
        print(
            "D25 boundary lifecycle enabled: "
            f"start_iter={opt.d25_boundary_start_iter}, categories={opt.d25_boundary_categories}, "
            f"min_observed_points={_d25_min_observed_points(opt)}, min_observations={opt.d25_boundary_min_observations}, "
            f"clone_threshold={opt.d25_boundary_clone_threshold:.3f}, split_threshold={opt.d25_boundary_split_threshold:.3f}, "
            f"support_threshold={opt.d25_boundary_support_threshold:.3f}, reset={opt.d25_boundary_opacity_reset}, "
            f"D20=false, D21=false, legacy_D18=false, safe_stop={opt.safe_stop}, "
            f"caps=(max_points={opt.max_points}, max_total_points={opt.max_total_points}, max_new={opt.max_new_points_per_densify}, max_mem_gb={opt.max_gpu_mem_gb})"
        )
    gabors.training_setup(opt)
    if checkpoint:
        (model_params, first_iter) = torch.load(checkpoint)
        gabors.restore(model_params, opt)

    bg_color = [1, 1, 1] if dataset.white_background else [0, 0, 0]
    background = torch.tensor(bg_color, dtype=torch.float32, device="cuda")
    if frequency_probe is not None:
        frequency_probe.start(train_cameras, gabors, pipe, background, opt)

    iter_start = torch.cuda.Event(enable_timing = True)
    iter_end = torch.cuda.Event(enable_timing = True)

    viewpoint_stack = None
    if hasattr(frequency_probe, "restore_progress"):
        first_iter, viewpoint_stack = frequency_probe.restore_progress(gabors, train_cameras)
    ema_loss_for_log = 0.0
    ema_total_loss_for_log = 0.0
    ema_dist_for_log = 0.0
    ema_dist_raw_for_log = 0.0
    ema_normal_for_log = 0.0
    ema_normal_raw_for_log = 0.0
    ema_gabor_angle_for_log = 0.0
    ema_gabor_kernel_for_log = 0.0
    ema_hfleak_for_log = 0.0
    ema_sky_band_for_log = 0.0
    ema_sky_band_os_for_log = 0.0
    ema_d21_roofhf_guard_for_log = 0.0
    ema_d22_higherr_hf_for_log = 0.0
    ema_d23_sky_pollution_for_log = 0.0
    ema_d16_alpha_edge_for_log = 0.0
    ema_d17_projected_structure_for_log = 0.0
    ema_d19_boundary_point_pull_for_log = 0.0
    hfleak_stats_for_log = {}
    sky_band_stats_for_log = {}
    d21_roofhf_guard_stats_for_log = {}
    d21_roofhf_guard_last_stats_for_log = {}
    d16_alpha_edge_stats_for_log = {}
    d16_alpha_edge_last_stats_for_log = {}
    d17_projected_structure_stats_for_log = {}
    d17_projected_structure_last_stats_for_log = {}
    d18_boundary_stats_for_log = {}
    d18_boundary_last_stats_for_log = {}
    d25_boundary_stats_for_log = {}
    d25_boundary_last_stats_for_log = {}
    d19_boundary_point_pull_stats_for_log = {}
    d19_boundary_point_pull_last_stats_for_log = {}
    w06_subject_densify_stats_for_log = {}
    densify_stats_for_log = {}

    progress_bar = tqdm(range(first_iter, opt.iterations), desc="Training progress")
    first_iter += 1
    for iteration in range(first_iter, opt.iterations + 1):        

        try:
            iter_start.record()

            gabors.update_learning_rate(iteration)

            # Every 1000 its we increase the levels of SH up to a maximum degree.
            # In the pure-Gabor default max_sh_degree=0, this is a no-op.
            if iteration % 1000 == 0:
                gabors.oneupSHdegree()

            # Pick a random Camera
            viewpoint_cam, viewpoint_stack = sample_train_camera(train_cameras, viewpoint_stack, sampling_weights)
            weight_map = viewpoint_cam.loss_weight_map
            gt_image = viewpoint_cam.original_image.cuda()
            gabor_frequency_mask = build_gabor_frequency_mask(
                iteration,
                gabors.get_weights_for_frequency_angle.shape[1],
                opt,
                gabors.get_weights_for_frequency_angle.device,
                gabors.get_weights_for_frequency_angle.dtype,
            )
            gabor_confidence_weight = scheduled_weight(
                1.0 if opt.gabor_confidence_regularizer else 0.0,
                iteration,
                opt.gabor_confidence_start_iter,
                opt.gabor_confidence_warmup_iters,
                opt.gabor_confidence_warmup_schedule,
            )
            gabor_confidence_map = None
            if gabor_confidence_weight > 0 and weight_map is not None:
                gabor_confidence_map = build_gabor_confidence_map(
                    weight_map,
                    opt.gabor_confidence_subject_threshold,
                    opt.gabor_confidence_erode_pixels,
                    opt.gabor_confidence_exclusion_pixels,
                    opt.gabor_confidence_mode,
                    opt.gabor_confidence_soft_width,
                    opt.gabor_confidence_soft_floor,
                    opt.gabor_confidence_soft_dilate_pixels,
                    structure_image=gt_image,
                    structure_gate=opt.gabor_confidence_structure_gate,
                    structure_weight=opt.gabor_confidence_structure_weight,
                    structure_threshold=opt.gabor_confidence_structure_threshold,
                    structure_width=opt.gabor_confidence_structure_width,
                    structure_floor=opt.gabor_confidence_structure_floor,
                    structure_dilate_pixels=opt.gabor_confidence_structure_dilate_pixels,
                    asym_boundary=opt.gabor_confidence_asym_boundary,
                    inside_band_weight=opt.gabor_confidence_inside_band_weight,
                    outside_band_weight=opt.gabor_confidence_outside_band_weight,
                    shell_inner_pixels=opt.gabor_confidence_shell_inner_pixels,
                    shell_outer_pixels=opt.gabor_confidence_shell_outer_pixels,
                    shell_strength=opt.gabor_confidence_shell_strength,
                    shell_floor=opt.gabor_confidence_shell_floor,
                    shell_blur_pixels=opt.gabor_confidence_shell_blur_pixels,
                )

            render_pkg = render(
                viewpoint_cam,
                gabors,
                pipe,
                background,
                gabor_frequency_mask=gabor_frequency_mask,
                gabor_confidence_map=None,
                gabor_confidence_weight=gabor_confidence_weight,
                gabor_confidence_high_band_floor=opt.gabor_confidence_high_band_floor,
                gabor_frequency_min_bands=opt.gabor_frequency_min_bands,
                gabor_confidence_band_gate=opt.gabor_confidence_band_gate,
                gabor_confidence_band_alpha_start=opt.gabor_confidence_band_alpha_start,
                gabor_confidence_band_alpha_end=opt.gabor_confidence_band_alpha_end,
                gabor_freq_band_decoupling=opt.gabor_freq_band_decoupling,
                gabor_progressive_bands=opt.gabor_progressive_bands,
                gabor_structure_bands=opt.gabor_structure_bands,
            )
            image, viewspace_point_tensor, visibility_filter, radii = render_pkg["render"], render_pkg["viewspace_points"], render_pkg["visibility_filter"], render_pkg["radii"]
            if visibility_weight:
                visibility = DepthVisibility(gabors._opacity,
                                             log_scales=gabors._scaling if visibility_scale else None)
                track_scale.observe(viewpoint_cam, render_pkg, visibility=visibility)
                visibility_loss = visibility.loss()
                del visibility
            elif track_scale is not None:
                track_scale.observe(viewpoint_cam, render_pkg)
            w06_subject_densify_weight = None
            w06_subject_densify_stats = {}
            # W06-B1 is stateless: sample only while gradient statistics can still affect densification.
            w06_subject_densify_active = opt.w06_subject_densify and iteration < opt.densify_until_iter
            w06_subject_densify_alpha = scheduled_weight(
                1.0 if w06_subject_densify_active else 0.0,
                iteration,
                opt.w06_subject_densify_start_iter,
                opt.w06_subject_densify_warmup_iters,
                opt.w06_subject_densify_warmup_schedule,
            )
            if w06_subject_densify_alpha > 0:
                subject_values, subject_visible, w06_subject_densify_stats = sample_subject_prior_for_gabors(
                    gabors,
                    viewpoint_cam,
                    visibility_filter,
                    weight_map,
                    min_pixels=opt.w06_subject_densify_min_pixels,
                    map_floor=opt.w06_subject_densify_map_floor,
                    map_ceiling=opt.w06_subject_densify_map_ceiling,
                )
                if w06_subject_densify_stats["w06_subject_sampled_points"].item() >= opt.w06_subject_densify_min_points:
                    bg = float(opt.w06_subject_densify_background_weight)
                    fg = float(opt.w06_subject_densify_subject_weight)
                    target_weight = bg + subject_values * (fg - bg)
                    w06_subject_densify_weight = 1.0 + w06_subject_densify_alpha * (target_weight - 1.0)
                    w06_subject_densify_weight = w06_subject_densify_weight.clamp(min=0.0).detach()
                    w06_subject_densify_stats["w06_subject_densify_weight_mean"] = torch.where(
                        subject_visible.any(),
                        w06_subject_densify_weight[subject_visible].mean().detach(),
                        torch.zeros((), device=image.device, dtype=image.dtype),
                    )

            Ll1 = weighted_l1_loss(image, gt_image, weight_map)
            ssim_value = weighted_ssim(image, gt_image, weight_map) if weight_map is not None else ssim(image, gt_image)
            loss = (1.0 - opt.lambda_dssim) * Ll1 + opt.lambda_dssim * (1.0 - ssim_value)
            if opt.lambda_edge > 0:
                loss = loss + opt.lambda_edge * edge_loss(image, gt_image, weight_map)
            d16_alpha_edge_loss = torch.zeros((), device=image.device, dtype=image.dtype)
            d16_alpha_edge_stats = {}
            d16_alpha_edge_weight = scheduled_weight(
                opt.lambda_d16_alpha_edge,
                iteration,
                opt.d16_alpha_edge_start_iter,
                opt.d16_alpha_edge_warmup_iters,
                opt.d16_alpha_edge_warmup_schedule,
            )
            if d16_alpha_edge_weight > 0:
                d16_category_masks = None
                d16_category_names_for_loss = None
                d16_category_weights_for_loss = None
                if opt.d16_alpha_edge_use_crop_masks:
                    d16_category_masks = build_d14_view_category_masks(
                        viewpoint_cam,
                        d14_crop_index,
                        d14_mask_cache,
                        gt_image.device,
                        gt_image.dtype,
                    )
                    d16_category_names_for_loss = d16_alpha_edge_categories
                    d16_category_weights_for_loss = d16_category_weights
                rend_alpha = render_pkg.get("rend_alpha")
                if rend_alpha is not None:
                    d16_alpha_edge_loss, d16_alpha_edge_stats = alpha_edge_alignment_loss(
                        rend_alpha,
                        gt_image,
                        category_masks=d16_category_masks,
                        category_names=d16_category_names_for_loss,
                        weight_map=weight_map,
                        alpha_edge_percentile=opt.d16_alpha_edge_percentile,
                        gt_edge_percentile=opt.d16_gt_edge_percentile,
                        tolerance_pixels=opt.d16_edge_tolerance_pixels,
                        edge_dilate_pixels=opt.d16_edge_dilate_pixels,
                        edge_blur_pixels=opt.d16_edge_blur_pixels,
                        min_mask_pixels=opt.d16_edge_min_mask_pixels,
                        precision_weight=opt.d16_alpha_precision_weight,
                        recall_weight=opt.d16_alpha_recall_weight,
                        row_profile_weight=opt.d16_row_profile_weight,
                        category_weights=d16_category_weights_for_loss,
                        subject_weighted=opt.d16_alpha_edge_subject_weighted,
                    )
                    loss = loss + d16_alpha_edge_weight * d16_alpha_edge_loss
            d17_projected_structure_loss = torch.zeros((), device=image.device, dtype=image.dtype)
            d17_projected_structure_stats = {}
            d17_projected_structure_weight = scheduled_weight(
                opt.lambda_d17_projected_structure,
                iteration,
                opt.d17_projected_structure_start_iter,
                opt.d17_projected_structure_warmup_iters,
                opt.d17_projected_structure_warmup_schedule,
            )
            if d17_projected_structure_weight > 0:
                d17_category_masks = None
                d17_category_names_for_loss = None
                d17_category_weights_for_loss = None
                if opt.d17_projected_structure_use_crop_masks:
                    d17_category_masks = build_d14_view_category_masks(
                        viewpoint_cam,
                        d14_crop_index,
                        d14_mask_cache,
                        gt_image.device,
                        gt_image.dtype,
                    )
                    d17_category_names_for_loss = d17_projected_structure_categories
                    d17_category_weights_for_loss = d17_category_weights
                d17_projected_structure_loss, d17_projected_structure_stats = projected_structure_alignment_loss(
                    image,
                    gt_image,
                    category_masks=d17_category_masks,
                    category_names=d17_category_names_for_loss,
                    weight_map=weight_map,
                    edge_percentile=opt.d17_edge_percentile,
                    gt_edge_percentile=opt.d17_gt_edge_percentile,
                    tolerance_pixels=opt.d17_edge_tolerance_pixels,
                    edge_dilate_pixels=opt.d17_edge_dilate_pixels,
                    edge_blur_pixels=opt.d17_edge_blur_pixels,
                    min_mask_pixels=opt.d17_min_mask_pixels,
                    max_shift_pixels=opt.d17_max_shift_pixels,
                    shift_temperature=opt.d17_shift_temperature,
                    category_weights=d17_category_weights_for_loss,
                    edge_f1_weight=opt.d17_edge_f1_weight,
                    zero_profile_weight=opt.d17_zero_profile_weight,
                    row_shift_weight=opt.d17_row_shift_weight,
                    col_profile_weight=opt.d17_col_profile_weight,
                    orientation_weight=opt.d17_orientation_weight,
                    category_row_shift_weights=d17_category_row_shift_weights,
                    category_col_profile_weights=d17_category_col_profile_weights,
                    category_orientation_weights=d17_category_orientation_weights,
                    subject_weighted=opt.d17_projected_structure_subject_weighted,
                )
                loss = loss + d17_projected_structure_weight * d17_projected_structure_loss
            d18_boundary_stats = {}
            d18_boundary_risk = None
            d18_boundary_support = None
            d18_boundary_visible = None
            d25_boundary_observation = None
            d25_boundary_stats = {}
            d19_boundary_point_pull_loss = torch.zeros((), device=image.device, dtype=image.dtype)
            d19_boundary_point_pull_stats = {}
            d19_boundary_point_pull_weight = scheduled_weight(
                opt.lambda_d19_boundary_point_pull,
                iteration,
                opt.d19_boundary_point_pull_start_iter,
                opt.d19_boundary_point_pull_warmup_iters,
                opt.d19_boundary_point_pull_warmup_schedule,
            )
            d18_boundary_active_now = opt.d18_boundary_responsibility and iteration >= opt.d18_boundary_start_iter
            d25_boundary_active_now = opt.d25_boundary_lifecycle and iteration >= opt.d25_boundary_start_iter
            d19_boundary_point_pull_active_now = d19_boundary_point_pull_weight > 0
            need_boundary_sampler = d18_boundary_active_now or d25_boundary_active_now or d19_boundary_point_pull_active_now
            if need_boundary_sampler:
                boundary_category_masks = None
                boundary_category_names_for_loss = None
                if d18_boundary_active_now:
                    boundary_use_crop_masks = opt.d18_boundary_use_crop_masks
                    boundary_categories_for_loss = d18_boundary_categories
                    boundary_subject_weighted = opt.d18_boundary_subject_weighted
                elif d25_boundary_active_now:
                    boundary_use_crop_masks = True
                    boundary_categories_for_loss = d25_boundary_categories
                    boundary_subject_weighted = opt.d18_boundary_subject_weighted
                else:
                    boundary_use_crop_masks = opt.d19_boundary_use_crop_masks
                    boundary_categories_for_loss = d19_boundary_categories
                    boundary_subject_weighted = opt.d19_boundary_subject_weighted
                if boundary_use_crop_masks:
                    boundary_category_masks = build_d14_view_category_masks(
                        viewpoint_cam,
                        d14_crop_index,
                        d14_mask_cache,
                        gt_image.device,
                        gt_image.dtype,
                    )
                    boundary_category_names_for_loss = boundary_categories_for_loss
                boundary_sample = sample_boundary_responsibility_for_gabors(
                    gabors,
                    viewpoint_cam,
                    visibility_filter,
                    image,
                    gt_image,
                    category_masks=boundary_category_masks,
                    category_names=boundary_category_names_for_loss,
                    weight_map=weight_map,
                    edge_percentile=opt.d18_boundary_edge_percentile,
                    gt_edge_percentile=opt.d18_boundary_gt_edge_percentile,
                    tolerance_pixels=opt.d18_boundary_tolerance_pixels,
                    max_shift_pixels=opt.d18_boundary_max_shift_pixels,
                    shift_temperature=opt.d18_boundary_shift_temperature,
                    shift_deadzone_pixels=opt.d18_boundary_shift_deadzone_pixels,
                    min_abs_shift_pixels=opt.d18_boundary_min_abs_shift_pixels,
                    risk_strength=opt.d18_boundary_risk_strength,
                    support_strength=opt.d18_boundary_support_strength,
                    min_mask_pixels=opt.d18_boundary_min_mask_pixels,
                    subject_weighted=boundary_subject_weighted,
                    return_observation_filter=d25_boundary_active_now,
                )
                if d25_boundary_active_now:
                    d18_boundary_risk, d18_boundary_support, d18_boundary_visible, d18_boundary_stats, d25_boundary_observation = boundary_sample
                else:
                    d18_boundary_risk, d18_boundary_support, d18_boundary_visible, d18_boundary_stats = boundary_sample
                sampled_risk_points = d18_boundary_stats.get(
                    "d18_boundary_sampled_risk_points",
                    torch.zeros((), device=image.device, dtype=image.dtype),
                ).item()
                if d25_boundary_active_now:
                    d25_observed_points = d18_boundary_stats.get(
                        "d18_boundary_observed_points",
                        torch.zeros((), device=image.device, dtype=image.dtype),
                    ).item()
                    d25_min_observed_points = _d25_min_observed_points(opt)
                    if d25_observed_points >= d25_min_observed_points:
                        gabors.add_boundary_history(d18_boundary_risk, d18_boundary_support, d25_boundary_observation)
                    d25_boundary_stats = {
                        "d25_boundary_sampled_crop_pixels": d18_boundary_stats.get("d18_boundary_crop_pixels", torch.zeros((), device=image.device, dtype=image.dtype)),
                        "d25_boundary_sampled_observed_points": d18_boundary_stats.get("d18_boundary_observed_points", torch.zeros((), device=image.device, dtype=image.dtype)),
                        "d25_boundary_sampled_risk_points": d18_boundary_stats.get("d18_boundary_sampled_risk_points", torch.zeros((), device=image.device, dtype=image.dtype)),
                        "d25_boundary_sampled_risk_mean": d18_boundary_stats.get("d18_boundary_sampled_risk_mean", torch.zeros((), device=image.device, dtype=image.dtype)),
                        "d25_boundary_sampled_risk_max": d18_boundary_stats.get("d18_boundary_sampled_risk_max", torch.zeros((), device=image.device, dtype=image.dtype)),
                        "d25_boundary_sampled_support_points": d18_boundary_stats.get("d18_boundary_sampled_support_points", torch.zeros((), device=image.device, dtype=image.dtype)),
                        "d25_boundary_sampled_support_mean": d18_boundary_stats.get("d18_boundary_sampled_support_mean", torch.zeros((), device=image.device, dtype=image.dtype)),
                        "d25_boundary_history_committed": torch.as_tensor(float(d25_observed_points >= d25_min_observed_points), device=image.device, dtype=image.dtype),
                    }
                if d18_boundary_active_now and not d19_boundary_point_pull_active:
                    if sampled_risk_points >= opt.d18_boundary_min_points:
                        if opt.d18_boundary_risk_to_reset:
                            gabors.add_sky_reset_risk_stats(d18_boundary_risk, d18_boundary_visible)
                        if opt.d18_boundary_risk_to_sky_risk:
                            gabors.add_sky_risk_stats(d18_boundary_risk, d18_boundary_visible)
                    if opt.d18_boundary_support_to_structure:
                        gabors.add_structure_support_stats(d18_boundary_support, d18_boundary_visible)
                if d19_boundary_point_pull_active_now:
                    # D20: compute crop-local gating weight
                    d20_gating_weight = 1.0
                    if d20_gating_active and iteration >= opt.d20_gating_warmup_iters:
                        check_interval = opt.d20_gating_check_every_n_iters
                        if iteration - d20_gating_last_check_iter >= check_interval:
                            # Load crop specs from d14_crop_index if needed
                            if not d20_gating_crop_specs and d14_crop_index:
                                for img_name, crops in d14_crop_index.items():
                                    for crop in crops:
                                        if crop['id'] in d20_gating_reference:
                                            d20_gating_crop_specs[crop['id']] = crop
                            if d20_gating_crop_specs:
                                d20_gating_weights = compute_crop_gating_weights(
                                    gabors,
                                    viewpoint_cam,
                                    render_pkg["visibility_filter"],
                                    image,
                                    gt_image,
                                    d20_gating_reference,
                                    d20_gating_crop_specs,
                                    edge_dens_tolerance=opt.d20_gating_edge_dens_tolerance,
                                    higherr_dens_tolerance=opt.d20_gating_higherr_dens_tolerance,
                                    mode=opt.d20_gating_mode,
                                    soft_width=opt.d20_gating_soft_width,
                                )
                                d20_gating_last_check_iter = iteration
                        # Use minimum gate weight across all crops for this view
                        if d20_gating_weights:
                            d20_gating_weight = min(d20_gating_weights.values())

                    d19_boundary_point_pull_loss, d19_boundary_point_pull_stats = boundary_point_pull_loss(
                        gabors,
                        viewpoint_cam,
                        d18_boundary_risk,
                        d18_boundary_visible,
                        d18_boundary_stats.get(
                            "d18_boundary_row_soft_shift_px",
                            torch.zeros((), device=image.device, dtype=image.dtype),
                        ),
                        image.shape[-2],
                        min_points=opt.d19_boundary_point_pull_min_points,
                        max_points=opt.d19_boundary_point_pull_max_points,
                        responsibility_threshold=opt.d19_boundary_point_pull_responsibility_threshold,
                        min_abs_shift_pixels=opt.d19_boundary_point_pull_min_abs_shift_pixels,
                        max_abs_shift_pixels=opt.d19_boundary_point_pull_max_abs_shift_pixels,
                        shift_scale=opt.d19_boundary_point_pull_shift_scale,
                        max_pull_pixels=opt.d19_boundary_point_pull_max_pull_pixels,
                        stopgrad_responsibility=opt.d19_boundary_point_pull_stopgrad_responsibility,
                        gating_weight=d20_gating_weight,
                    )
                    loss = loss + d19_boundary_point_pull_weight * d19_boundary_point_pull_loss
            image_loss_weight = loss_weights.get(viewpoint_cam.image_name, 1.0) if loss_weights else 1.0
            if image_loss_weight != 1.0:
                loss = loss * image_loss_weight

            hfleak_loss = torch.zeros((), device=image.device, dtype=image.dtype)
            hfleak_stats = {}
            hfleak_weight = scheduled_weight(
                opt.lambda_hfleak,
                iteration,
                opt.hfleak_start_iter,
                opt.hfleak_warmup_iters,
                opt.hfleak_warmup_schedule,
            )
            if hfleak_weight > 0 and weight_map is not None:
                hfleak_low_mask = build_hfleak_low_band_mask(
                    gabors.get_weights_for_frequency_angle.shape[1],
                    opt.hfleak_low_bands,
                    gabors.get_weights_for_frequency_angle.device,
                    gabors.get_weights_for_frequency_angle.dtype,
                    cutoff=opt.hfleak_lowpass_cutoff,
                )
                low_render_pkg = render(
                    viewpoint_cam,
                    gabors,
                    pipe,
                    background,
                    gabor_frequency_mask=hfleak_low_mask,
                    gabor_confidence_map=None,
                    gabor_confidence_weight=gabor_confidence_weight,
                    gabor_confidence_high_band_floor=opt.gabor_confidence_high_band_floor,
                    gabor_frequency_min_bands=opt.gabor_frequency_min_bands,
                    gabor_confidence_band_gate=opt.gabor_confidence_band_gate,
                    gabor_confidence_band_alpha_start=opt.gabor_confidence_band_alpha_start,
                    gabor_confidence_band_alpha_end=opt.gabor_confidence_band_alpha_end,
                    gabor_freq_band_decoupling=opt.gabor_freq_band_decoupling,
                    gabor_progressive_bands=opt.gabor_progressive_bands,
                    gabor_structure_bands=opt.gabor_structure_bands,
                )
                hfleak_loss, hfleak_stats = hfleak_regularization(
                    image,
                    low_render_pkg["render"],
                    gt_image,
                    weight_map,
                    h_percentile=opt.hfleak_h_percentile,
                    error_percentile=opt.hfleak_error_percentile,
                    weight_threshold=opt.hfleak_weight_threshold,
                    lowconf_threshold=opt.hfleak_lowconf_threshold,
                    shell_inner_pixels=opt.hfleak_shell_inner_pixels,
                    shell_outer_pixels=opt.hfleak_shell_outer_pixels,
                    min_gate_pixels=opt.hfleak_min_gate_pixels,
                    error_weight=opt.hfleak_error_weight,
                    variant=opt.hfleak_variant,
                    blob_open_pixels=opt.hfleak_blob_open_pixels,
                    blob_dilate_pixels=opt.hfleak_blob_dilate_pixels,
                    core_protect_pixels=opt.hfleak_core_protect_pixels,
                    max_gate_frac=opt.hfleak_max_gate_frac,
                    gate_mode=opt.hfleak_gate_mode,
                    c1_edge_percentile=opt.hfleak_c1_edge_percentile,
                    c1_edge_dilate_pixels=opt.hfleak_c1_edge_dilate_pixels,
                    c1_edge_soft_width=opt.hfleak_c1_edge_soft_width,
                    c1_min_edge_protect=opt.hfleak_c1_min_edge_protect,
                    c1_core_dilate_pixels=opt.hfleak_c1_core_dilate_pixels,
                    c1_protect_strength=opt.hfleak_c1_protect_strength,
                    c3_edge_percentile=opt.hfleak_c3_edge_percentile,
                    c3_edge_dilate_pixels=opt.hfleak_c3_edge_dilate_pixels,
                    c3_edge_soft_width=opt.hfleak_c3_edge_soft_width,
                    c3_min_edge_protect=opt.hfleak_c3_min_edge_protect,
                    c3_core_dilate_pixels=opt.hfleak_c3_core_dilate_pixels,
                    c3_shell_protect_strength=opt.hfleak_c3_shell_protect_strength,
                    c3_lowconf_protect_strength=opt.hfleak_c3_lowconf_protect_strength,
                    c3_texture_confidence_threshold=opt.hfleak_c3_texture_confidence_threshold,
                    c3b_lowconf_expand_pixels=opt.hfleak_c3b_lowconf_expand_pixels,
                    c3b_lowconf_expand_h_percentile=opt.hfleak_c3b_lowconf_expand_h_percentile,
                    c3b_lowconf_expand_error_percentile=opt.hfleak_c3b_lowconf_expand_error_percentile,
                    c3b_texture_keep_floor=opt.hfleak_c3b_texture_keep_floor,
                    c3b_shell_protect_strength=opt.hfleak_c3b_shell_protect_strength,
                    sky_edge_percentile=opt.hfleak_sky_edge_percentile,
                    sky_edge_dilate_pixels=opt.hfleak_sky_edge_dilate_pixels,
                    sky_low_edge_percentile=opt.hfleak_sky_low_edge_percentile,
                    sky_texture_window=opt.hfleak_sky_texture_window,
                    sky_texture_percentile=opt.hfleak_sky_texture_percentile,
                    sky_outer_pixels=opt.hfleak_sky_outer_pixels,
                    sky_expand_pixels=opt.hfleak_sky_expand_pixels,
                    sky_h_percentile=opt.hfleak_sky_h_percentile,
                    sky_error_percentile=opt.hfleak_sky_error_percentile,
                    sky_expand_h_percentile=opt.hfleak_sky_expand_h_percentile,
                    sky_expand_error_percentile=opt.hfleak_sky_expand_error_percentile,
                    sky_min_gate_pixels=opt.hfleak_sky_min_gate_pixels,
                    sky_max_gate_frac=opt.hfleak_sky_max_gate_frac,
                )
                loss = loss + hfleak_weight * hfleak_loss

            d21_roofhf_guard_loss = torch.zeros((), device=image.device, dtype=image.dtype)
            d21_roofhf_guard_stats = {}
            d21_roofhf_guard_weight = scheduled_weight(
                opt.lambda_d21_roofhf_guard if opt.d21_roofhf_guard_enabled else 0.0,
                iteration,
                opt.d21_roofhf_guard_start_iter,
                opt.d21_roofhf_guard_warmup_iters,
                opt.d21_roofhf_guard_warmup_schedule,
            )
            sky_band_loss = torch.zeros((), device=image.device, dtype=image.dtype)
            sky_band_os_loss = torch.zeros((), device=image.device, dtype=image.dtype)
            sky_band_stats = {}
            sky_prior = None
            sky_band_protect_map = None
            structure_support_map_for_sampling = None
            sky_band_weight = scheduled_weight(
                opt.lambda_sky_band,
                iteration,
                opt.sky_band_start_iter,
                opt.sky_band_warmup_iters,
                opt.sky_band_warmup_schedule,
            )
            sky_band_os_weight = scheduled_weight(
                opt.lambda_sky_band_opacity_scale,
                iteration,
                opt.sky_band_opacity_scale_start_iter,
                opt.sky_band_opacity_scale_warmup_iters,
                opt.sky_band_opacity_scale_warmup_schedule,
            )
            sky_densify_risk_active = (
                opt.sky_densify_risk
                and iteration >= opt.sky_densify_risk_start_iter
                and iteration < opt.densify_until_iter
            )
            if (d21_roofhf_guard_weight > 0 or sky_band_weight > 0 or sky_band_os_weight > 0 or sky_densify_risk_active) and weight_map is not None:
                sky_prior_kwargs = dict(
                    weight_threshold=opt.sky_band_weight_threshold,
                    lowconf_threshold=opt.sky_band_lowconf_threshold,
                    outer_pixels=opt.sky_band_outer_pixels,
                    edge_percentile=opt.sky_band_edge_percentile,
                    edge_dilate_pixels=opt.sky_band_edge_dilate_pixels,
                    low_edge_percentile=opt.sky_band_low_edge_percentile,
                    texture_window=opt.sky_band_texture_window,
                    texture_percentile=opt.sky_band_texture_percentile,
                    variant=opt.sky_band_variant,
                    inner_pixels=opt.sky_band_inner_pixels,
                    subject_protect_pixels=opt.sky_band_subject_protect_pixels,
                    structure_protect_percentile=opt.sky_band_structure_protect_percentile,
                    structure_protect_dilate_pixels=opt.sky_band_structure_protect_dilate_pixels,
                    texture_protect_percentile=opt.sky_band_texture_protect_percentile,
                    texture_protect_dilate_pixels=opt.sky_band_texture_protect_dilate_pixels,
                    prior_open_pixels=opt.sky_band_prior_open_pixels,
                    prior_max_frac=opt.sky_band_prior_max_frac,
                )
                sky_band_protect_map = None
                sky_band_structure_support_map = None
                need_d3_protect_map = opt.sky_band_d3_protect or (sky_densify_risk_active and (opt.sky_densify_risk_d3_protect or opt.sky_densify_risk_edge_aware_reset))
                need_structure_support_map = sky_densify_risk_active and opt.sky_densify_risk_structure_support
                if need_d3_protect_map or need_structure_support_map:
                    d3_protect_dilate_pixels = opt.sky_band_d3_protect_dilate_pixels if opt.sky_band_d3_protect else opt.sky_densify_risk_d3_protect_dilate_pixels
                    d3_protect_blur_pixels = opt.sky_band_d3_protect_blur_pixels if opt.sky_band_d3_protect else opt.sky_densify_risk_d3_protect_blur_pixels
                    d3_protect_strength = opt.sky_band_d3_protect_strength if opt.sky_band_d3_protect else opt.sky_densify_risk_d3_protect_strength
                    sky_prior_result = build_sky_band_prior(
                        gt_image,
                        weight_map,
                        **sky_prior_kwargs,
                        return_d3_protect_map=need_d3_protect_map,
                        d3_protect_dilate_pixels=d3_protect_dilate_pixels,
                        d3_protect_blur_pixels=d3_protect_blur_pixels,
                        d3_protect_strength=d3_protect_strength,
                        return_structure_support_map=need_structure_support_map,
                        structure_support_dilate_pixels=opt.sky_densify_risk_structure_support_dilate_pixels,
                        structure_support_blur_pixels=opt.sky_densify_risk_structure_support_blur_pixels,
                        structure_support_source=opt.sky_densify_risk_structure_support_source,
                        structure_support_edge_min_percentile=opt.sky_densify_risk_structure_support_edge_min_percentile,
                        structure_support_texture_min_percentile=opt.sky_densify_risk_structure_support_texture_min_percentile,
                    )
                    sky_prior = sky_prior_result[0]
                    sky_prior_stats = sky_prior_result[1]
                    result_index = 2
                    if need_d3_protect_map:
                        sky_band_protect_map = sky_prior_result[result_index]
                        result_index += 1
                    if need_structure_support_map:
                        sky_band_structure_support_map = sky_prior_result[result_index]
                else:
                    sky_prior, sky_prior_stats = build_sky_band_prior(
                        gt_image,
                        weight_map,
                        **sky_prior_kwargs,
                    )
                sky_band_stats.update(sky_prior_stats)
                if opt.d14_spatial_relief and sky_band_structure_support_map is not None:
                    d14_category_masks = build_d14_view_category_masks(
                        viewpoint_cam,
                        d14_crop_index,
                        d14_mask_cache,
                        gt_image.device,
                        gt_image.dtype,
                    )
                    if d14_category_masks:
                        sky_band_structure_support_map, d14_stats = build_d14_spatial_structure_support_map(
                            gt_image,
                            weight_map,
                            d14_category_masks,
                            base_structure_support_map=sky_band_structure_support_map,
                            sky_prior=sky_prior,
                            edge_percentile=opt.d14_edge_percentile,
                            texture_percentile=opt.d14_texture_percentile,
                            texture_window=opt.d14_texture_window,
                            support_dilate_pixels=opt.d14_support_dilate_pixels,
                            support_blur_pixels=opt.d14_support_blur_pixels,
                            roof_sky_boundary_strength=opt.d14_roof_sky_boundary_strength,
                            plaque_structure_strength=opt.d14_plaque_structure_strength,
                            tiles_eaves_strength=opt.d14_tiles_eaves_strength,
                            tiles_sky_prior_max=opt.d14_tiles_sky_prior_max,
                            min_mask_pixels=opt.d14_min_mask_pixels,
                        )
                        sky_band_stats.update(d14_stats)
                structure_support_map_for_sampling = sky_band_structure_support_map
                if opt.d15_category_relief and sky_band_structure_support_map is not None:
                    d15_category_masks = build_d14_view_category_masks(
                        viewpoint_cam,
                        d14_crop_index,
                        d14_mask_cache,
                        gt_image.device,
                        gt_image.dtype,
                    )
                    if d15_category_masks:
                        d15_support_maps, d15_stats = build_d15_category_structure_support_maps(
                            gt_image,
                            weight_map,
                            d15_category_masks,
                            d15_category_names,
                            base_structure_support_map=sky_band_structure_support_map,
                            sky_prior=sky_prior,
                            roof_strength=opt.d15_roof_strength,
                            plaque_strength=opt.d15_plaque_strength,
                            tiles_strength=opt.d15_tiles_strength,
                            roof_edge_percentile=opt.d15_roof_edge_percentile,
                            plaque_edge_percentile=opt.d15_plaque_edge_percentile,
                            plaque_texture_percentile=opt.d15_plaque_texture_percentile,
                            tiles_edge_percentile=opt.d15_tiles_edge_percentile,
                            tiles_texture_percentile=opt.d15_tiles_texture_percentile,
                            texture_window=opt.d15_texture_window,
                            support_dilate_pixels=opt.d15_support_dilate_pixels,
                            support_blur_pixels=opt.d15_support_blur_pixels,
                            tiles_sky_prior_max=opt.d15_tiles_sky_prior_max,
                            min_mask_pixels=opt.d15_min_mask_pixels,
                        )
                        structure_support_map_for_sampling = d15_support_maps
                        sky_band_stats.update(d15_stats)
                if d21_roofhf_guard_weight > 0:
                    d21_crop_mask, d21_crop_stats = build_d21_view_crop_mask(
                        viewpoint_cam,
                        d14_crop_index,
                        d14_mask_cache,
                        d21_roofhf_guard_crop_ids,
                        gt_image.device,
                        gt_image.dtype,
                    )
                    d21_roofhf_guard_stats.update(d21_crop_stats)
                    d21_prior = None
                    if sky_prior is not None and d21_crop_mask is not None:
                        d21_prior = (sky_prior * d21_crop_mask).clamp(0.0, 1.0).detach()
                    d21_roofhf_guard_loss, d21_energy_stats = sky_band_energy_regularization(
                        gabors,
                        viewpoint_cam,
                        visibility_filter,
                        d21_prior,
                        min_bands=opt.sky_band_min_bands,
                        min_pixels=opt.sky_band_min_pixels,
                        min_points=opt.d21_roofhf_guard_min_points,
                        max_point_frac=opt.sky_band_max_point_frac,
                        alpha_start=opt.sky_band_alpha_start,
                        alpha_end=opt.sky_band_alpha_end,
                        cap_mode=opt.sky_band_cap_mode,
                        cap_scale_floor=opt.sky_band_cap_scale_floor,
                        protect_map=sky_band_protect_map if opt.sky_band_d3_protect else None,
                        protect_threshold=opt.sky_band_d3_protect_threshold,
                        protect_dilate_pixels=0,
                    )
                    for stat_name, stat_value in d21_energy_stats.items():
                        if stat_name.startswith("sky_band_"):
                            d21_stat_name = "d21_roofhf_" + stat_name[len("sky_band_"):]
                        else:
                            d21_stat_name = "d21_roofhf_" + stat_name
                        d21_roofhf_guard_stats[d21_stat_name] = stat_value
                    d21_roofhf_guard_stats["d21_roofhf_loss"] = d21_roofhf_guard_loss.detach()
                    loss = loss + d21_roofhf_guard_weight * d21_roofhf_guard_loss
                if sky_band_weight > 0:
                    if opt.sky_band_w05_protect:
                        sky_band_protect_map = build_gabor_confidence_map(
                            weight_map,
                            opt.gabor_confidence_subject_threshold,
                            opt.gabor_confidence_erode_pixels,
                            opt.gabor_confidence_exclusion_pixels,
                            opt.gabor_confidence_mode,
                            opt.gabor_confidence_soft_width,
                            opt.gabor_confidence_soft_floor,
                            opt.gabor_confidence_soft_dilate_pixels,
                            structure_image=gt_image,
                            structure_gate=opt.gabor_confidence_structure_gate,
                            structure_weight=opt.gabor_confidence_structure_weight,
                            structure_threshold=opt.gabor_confidence_structure_threshold,
                            structure_width=opt.gabor_confidence_structure_width,
                            structure_floor=opt.gabor_confidence_structure_floor,
                            structure_dilate_pixels=opt.gabor_confidence_structure_dilate_pixels,
                            asym_boundary=opt.gabor_confidence_asym_boundary,
                            inside_band_weight=opt.gabor_confidence_inside_band_weight,
                            outside_band_weight=opt.gabor_confidence_outside_band_weight,
                            shell_inner_pixels=opt.gabor_confidence_shell_inner_pixels,
                            shell_outer_pixels=opt.gabor_confidence_shell_outer_pixels,
                            shell_strength=opt.gabor_confidence_shell_strength,
                            shell_floor=opt.gabor_confidence_shell_floor,
                            shell_blur_pixels=opt.gabor_confidence_shell_blur_pixels,
                        )
                    if opt.sky_band_d3_protect:
                        protect_threshold = opt.sky_band_d3_protect_threshold
                        protect_dilate_pixels = 0
                    else:
                        protect_threshold = opt.sky_band_w05_protect_threshold
                        protect_dilate_pixels = opt.sky_band_w05_protect_dilate_pixels
                    sky_band_loss, sky_band_energy_stats = sky_band_energy_regularization(
                        gabors,
                        viewpoint_cam,
                        visibility_filter,
                        sky_prior,
                        min_bands=opt.sky_band_min_bands,
                        min_pixels=opt.sky_band_min_pixels,
                        min_points=opt.sky_band_min_points,
                        max_point_frac=opt.sky_band_max_point_frac,
                        alpha_start=opt.sky_band_alpha_start,
                        alpha_end=opt.sky_band_alpha_end,
                        cap_mode=opt.sky_band_cap_mode,
                        cap_scale_floor=opt.sky_band_cap_scale_floor,
                        protect_map=sky_band_protect_map,
                        protect_threshold=protect_threshold,
                        protect_dilate_pixels=protect_dilate_pixels,
                    )
                    sky_band_stats.update(sky_band_energy_stats)
                    loss = loss + sky_band_weight * sky_band_loss
                if sky_band_os_weight > 0:
                    sky_band_os_loss, sky_band_os_stats = sky_band_opacity_scale_regularization(
                        gabors,
                        viewpoint_cam,
                        visibility_filter,
                        sky_prior,
                        min_pixels=opt.sky_band_min_pixels,
                        min_points=opt.sky_band_min_points,
                        max_point_frac=opt.sky_band_max_point_frac,
                        cap_mode=opt.sky_band_cap_mode,
                        cap_scale_floor=opt.sky_band_cap_scale_floor,
                        opacity_weight=opt.sky_band_opacity_weight,
                        scale_weight=opt.sky_band_scale_weight,
                        scale_target=opt.sky_band_scale_target,
                    )
                    sky_band_stats.update(sky_band_os_stats)
                    loss = loss + sky_band_os_weight * sky_band_os_loss

            # D22: High-error region HF suppression
            d22_loss = torch.zeros((), device=image.device, dtype=image.dtype)
            d22_stats = {}
            if d22_higherr_hf_active and len(d22_crop_specs) > 0:
                d22_weight = scheduled_weight(
                    opt.lambda_d22_higherr_hf_suppression,
                    iteration,
                    opt.d22_higherr_hf_start_iter,
                    opt.d22_higherr_hf_warmup_iters,
                    opt.d22_higherr_hf_warmup_schedule
                )
                if d22_weight > 0:
                    from utils.d22_higherr_hf_loss import d22_higherr_region_hf_suppression
                    d22_loss, d22_stats = d22_higherr_region_hf_suppression(
                        image,
                        gt_image,
                        viewspace_point_tensor,
                        visibility_filter,
                        gabors,
                        viewpoint_cam,
                        viewpoint_cam.image_name,
                        d22_crop_specs,
                        opt.d22_higherr_hf_error_percentile,
                        opt.d22_higherr_hf_min_points,
                        opt.d22_higherr_hf_loss_mode,
                        opt.d22_higherr_hf_frequency_threshold,
                        opt.d22_higherr_hf_targeting_mode,
                        opt.d22_higherr_hf_debug
                    )
                    loss = loss + d22_weight * d22_loss
                    # Logging
                    for stat_key, stat_val in d22_stats.items():
                        if tb_writer and training_report(iteration):
                            tb_writer.add_scalar(f"d22_higherr_hf/{stat_key}", stat_val.item(), iteration)

            # D23: Sky/roof color-pollution suppression
            d23_loss = torch.zeros((), device=image.device, dtype=image.dtype)
            d23_stats = {}
            if d23_sky_pollution_active and len(d23_crop_specs) > 0:
                d23_weight = scheduled_weight(
                    opt.lambda_d23_sky_pollution,
                    iteration,
                    opt.d23_sky_pollution_start_iter,
                    opt.d23_sky_pollution_warmup_iters,
                    opt.d23_sky_pollution_warmup_schedule,
                )
                if d23_weight > 0:
                    from utils.d23_sky_pollution_loss import d23_sky_pollution_loss
                    d23_loss, d23_stats = d23_sky_pollution_loss(
                        image,
                        gt_image,
                        viewpoint_cam.image_name,
                        d23_crop_specs,
                        opt.d23_sky_pollution_targeting_mode,
                        opt.d23_sky_pollution_green_margin,
                        opt.d23_sky_pollution_dark_margin,
                        opt.d23_sky_pollution_blue_margin,
                        opt.d23_sky_pollution_chroma_eps,
                        opt.d23_sky_pollution_green_weight,
                        opt.d23_sky_pollution_dark_weight,
                        opt.d23_sky_pollution_blue_weight,
                        opt.d23_sky_pollution_chroma_weight,
                        opt.d23_sky_pollution_min_pixels,
                        opt.d23_sky_pollution_debug,
                    )
                    loss = loss + d23_weight * d23_loss
                    for stat_key, stat_val in d23_stats.items():
                        if tb_writer and training_report(iteration):
                            tb_writer.add_scalar(f"d23_sky_pollution/{stat_key}", stat_val.item(), iteration)

            if sky_densify_risk_active:
                if sky_prior is None:
                    raise ValueError("--sky_densify_risk requires a valid weight map for the current training view")
                risk_sample = sample_sky_prior_for_gabors(
                    gabors,
                    viewpoint_cam,
                    visibility_filter,
                    sky_prior,
                    min_pixels=opt.sky_densify_risk_min_pixels,
                    protect_map=sky_band_protect_map if opt.sky_densify_risk_d3_protect else None,
                    protect_strength=opt.sky_densify_risk_d3_protect_strength,
                    reset_protect_map=sky_band_protect_map,
                    reset_protect_threshold=opt.sky_densify_risk_edge_aware_reset_protect_threshold,
                    return_reset_prior=opt.sky_densify_risk_edge_aware_reset,
                    structure_support_map=structure_support_map_for_sampling,
                    structure_support_threshold=opt.sky_densify_risk_structure_support_threshold,
                    return_structure_support=opt.sky_densify_risk_structure_support,
                )
                sampled_risk, risk_visible, risk_stats, sampled_reset_risk, sampled_structure_support = unpack_sky_risk_sample(
                    risk_sample,
                    includes_reset_risk=opt.sky_densify_risk_edge_aware_reset,
                    includes_structure_support=opt.sky_densify_risk_structure_support,
                )
                if risk_stats["sky_densify_risk_sampled_points"].item() >= opt.sky_densify_risk_min_points:
                    gabors.add_sky_risk_stats(sampled_risk, risk_visible)
                if (
                    sampled_reset_risk is not None
                    and risk_stats["sky_densify_risk_reset_far_sampled_points"].item() >= opt.sky_densify_risk_min_points
                ):
                    gabors.add_sky_reset_risk_stats(sampled_reset_risk, risk_visible)
                if sampled_structure_support is not None:
                    gabors.add_structure_support_stats(sampled_structure_support, risk_visible)
                sky_band_stats.update(risk_stats)


            # Endpoint colors must agree with the rasterizer, including SH if present.
            if opt.lambda_gabor_angle > 0 or opt.lambda_gabor_kernel_consistency > 0 or gabor_confidence_map is not None:
                from utils.sh_utils import eval_sh
                direction = torch.nn.functional.normalize(gabors.get_xyz-viewpoint_cam.camera_center, dim=-1)
                gabor_colors_a = (eval_sh(gabors.active_sh_degree, gabors.get_features.transpose(1, 2), direction)+0.5).clamp_min(0)
                gabor_colors_b = (eval_sh(gabors.active_sh_degree, gabors.get_features2.transpose(1, 2), direction)+0.5).clamp_min(0)
            if gabor_confidence_map is not None:
                confidence_loss = gabor_confidence_regularization(
                    gabors, viewpoint_cam, gabor_confidence_map, visibility_filter, radii,
                    gabor_colors_a, gabor_colors_b, opt.gabor_confidence_frequency_cutoff)
                loss = loss + opt.lambda_gabor_confidence * gabor_confidence_weight * confidence_loss
                if tb_writer:
                    tb_writer.add_scalar('train_loss_patches/gabor_confidence_energy', confidence_loss.item(), iteration)

            gabor_angle_loss = torch.zeros((), device=image.device, dtype=image.dtype)
            gabor_angle_weight = scheduled_weight(
                opt.lambda_gabor_angle,
                iteration,
                opt.gabor_angle_start_iter,
                opt.gabor_angle_warmup_iters,
                opt.gabor_angle_warmup_schedule,
            )
            if gabor_angle_weight > 0:
                gabor_angle_loss = gabor_angle_regularization(
                    gt_image=gt_image,
                    gabor_weights=gabors.get_weights_for_frequency_angle,
                    frequency_lengths=gabors.get_frequency_lengths,
                    scales=gabors.get_scaling,
                    rotations=gabors.get_rotation,
                    colors_a=gabor_colors_a,
                    colors_b=gabor_colors_b,
                    xyz=gabors.get_xyz,
                    camera=viewpoint_cam,
                    visibility_filter=visibility_filter,
                    radii=radii,
                    weight_map=weight_map,
                    angle_bins=opt.gabor_angle_bins,
                    edge_threshold=opt.gabor_edge_threshold,
                    angle_softness=opt.gabor_angle_softness,
                    subject_weighted=opt.gabor_subject_weighted,
                    confidence_map=gabor_confidence_map,
                )
                loss = loss + gabor_angle_weight * gabor_angle_loss

            gabor_kernel_loss = torch.zeros((), device=image.device, dtype=image.dtype)
            gabor_kernel_weight = scheduled_weight(
                opt.lambda_gabor_kernel_consistency,
                iteration,
                opt.gabor_kernel_consistency_start_iter,
                opt.gabor_kernel_consistency_warmup_iters,
                opt.gabor_kernel_consistency_warmup_schedule,
            )
            if gabor_kernel_weight > 0:
                gabor_kernel_loss = gabor_kernel_consistency_regularization(
                    gt_image=gt_image,
                    gabor_weights=gabors.get_weights_for_frequency_angle,
                    frequency_lengths=gabors.get_frequency_lengths,
                    phases=gabors.get_phases,
                    scales=gabors.get_scaling,
                    rotations=gabors.get_rotation,
                    colors_a=gabor_colors_a,
                    colors_b=gabor_colors_b,
                    xyz=gabors.get_xyz,
                    camera=viewpoint_cam,
                    visibility_filter=visibility_filter,
                    radii=radii,
                    weight_map=weight_map,
                    edge_threshold=opt.gabor_edge_threshold,
                    subject_weighted=opt.gabor_subject_weighted,
                    neighbors=opt.gabor_kernel_consistency_neighbors,
                    max_points=opt.gabor_kernel_consistency_max_points,
                    confidence_map=gabor_confidence_map,
                )
                loss = loss + gabor_kernel_weight * gabor_kernel_loss

            # regularization
            sup_loss = loss
            dist_weight = scheduled_weight(
                opt.lambda_dist,
                iteration,
                opt.dist_start_iter,
                opt.dist_warmup_iters,
                opt.dist_warmup_schedule,
            )
            normal_weight = scheduled_weight(
                opt.lambda_normal,
                iteration,
                opt.normal_start_iter,
                opt.normal_warmup_iters,
                opt.normal_warmup_schedule,
            )

            rend_dist = render_pkg["rend_dist"]
            rend_normal  = render_pkg['rend_normal']
            surf_normal = render_pkg['surf_normal']
            normal_error = (1 - (rend_normal * surf_normal).sum(dim=0))[None]
            dist_mask = build_regularizer_mask(
                opt.dist_mask_mode,
                rend_dist,
                render_pkg,
                gabor_confidence_map,
                opt.dist_mask_floor,
                opt.dist_mask_threshold,
            )
            normal_mask = build_regularizer_mask(
                opt.normal_mask_mode,
                normal_error,
                render_pkg,
                gabor_confidence_map,
                opt.normal_mask_floor,
                opt.normal_mask_threshold,
            )
            dist_mask, dist_structure_stats = apply_dist_structure_protection(
                dist_mask,
                gt_image,
                rend_dist,
                opt,
            )
            dist_raw, dist_regularizer_stats = reduce_regularizer_map(
                rend_dist,
                dist_mask,
                opt.regularizer_mask_min_pixels,
            )
            dist_regularizer_stats.update(dist_structure_stats)
            normal_raw, normal_regularizer_stats = reduce_regularizer_map(
                normal_error,
                normal_mask,
                opt.regularizer_mask_min_pixels,
            )
            normal_loss = normal_weight * normal_raw
            dist_loss = dist_weight * dist_raw

            # loss
            total_loss = sup_loss + dist_loss + normal_loss
            if visibility_weight:
                total_loss = total_loss + visibility_weight * visibility_loss
                if hasattr(frequency_probe, "record_terms"):
                    frequency_probe.record_terms(
                        gabors, visibility_weight * visibility_loss, sup_loss,
                        (1.0 - opt.lambda_dssim) * Ll1 + opt.lambda_dssim * (1.0 - ssim_value),
                        dist_weight, normal_weight,
                    )

            if hasattr(frequency_probe, "trace_position_terms"):
                frequency_probe.trace_position_terms(gabors, dist_loss, sup_loss, normal_weight)
            total_loss.backward()
        except RuntimeError as error:
            if handle_training_exception(opt, scene, gabors, iteration, error):
                progress_bar.close()
                return
            raise

        iter_end.record()

        with torch.no_grad():
            if frequency_probe is not None:
                frequency_probe.backward(iteration, viewpoint_cam, gabors, render_pkg, total_loss)
            # Progress bar
            ema_loss_for_log = 0.4 * sup_loss.item() + 0.6 * ema_loss_for_log
            ema_total_loss_for_log = 0.4 * total_loss.item() + 0.6 * ema_total_loss_for_log
            ema_dist_for_log = 0.4 * dist_loss.item() + 0.6 * ema_dist_for_log
            ema_dist_raw_for_log = 0.4 * dist_raw.item() + 0.6 * ema_dist_raw_for_log
            ema_normal_for_log = 0.4 * normal_loss.item() + 0.6 * ema_normal_for_log
            ema_normal_raw_for_log = 0.4 * normal_raw.item() + 0.6 * ema_normal_raw_for_log
            ema_gabor_angle_for_log = 0.4 * gabor_angle_loss.item() + 0.6 * ema_gabor_angle_for_log
            ema_gabor_kernel_for_log = 0.4 * gabor_kernel_loss.item() + 0.6 * ema_gabor_kernel_for_log
            ema_hfleak_for_log = 0.4 * hfleak_loss.item() + 0.6 * ema_hfleak_for_log
            ema_sky_band_for_log = 0.4 * sky_band_loss.item() + 0.6 * ema_sky_band_for_log
            ema_sky_band_os_for_log = 0.4 * sky_band_os_loss.item() + 0.6 * ema_sky_band_os_for_log
            ema_d21_roofhf_guard_for_log = 0.4 * d21_roofhf_guard_loss.item() + 0.6 * ema_d21_roofhf_guard_for_log
            if d22_higherr_hf_active and d22_stats.get("d22hf", torch.zeros((), device=image.device)).item() > 0:
                ema_d22_higherr_hf_for_log = 0.4 * d22_loss.item() + 0.6 * ema_d22_higherr_hf_for_log
            if d23_sky_pollution_active and d23_stats.get("d23loss", torch.zeros((), device=image.device)).item() > 0:
                ema_d23_sky_pollution_for_log = 0.4 * d23_loss.item() + 0.6 * ema_d23_sky_pollution_for_log
            ema_d16_alpha_edge_for_log = 0.4 * d16_alpha_edge_loss.item() + 0.6 * ema_d16_alpha_edge_for_log
            ema_d17_projected_structure_for_log = 0.4 * d17_projected_structure_loss.item() + 0.6 * ema_d17_projected_structure_for_log
            ema_d19_boundary_point_pull_for_log = 0.4 * d19_boundary_point_pull_loss.item() + 0.6 * ema_d19_boundary_point_pull_for_log
            hfleak_stats_for_log = {key: value.detach() for key, value in hfleak_stats.items()}
            sky_band_stats_for_log = {key: value.detach() for key, value in sky_band_stats.items()}
            w06_subject_densify_stats_for_log = {key: value.detach() for key, value in w06_subject_densify_stats.items()}
            d21_roofhf_guard_stats_for_log = {key: value.detach() for key, value in d21_roofhf_guard_stats.items()}
            if d21_roofhf_guard_stats_for_log and (
                d21_roofhf_guard_stats_for_log.get("d21_roofhf_crop_pixels", torch.zeros((), device=image.device)).item() > 0
                or d21_roofhf_guard_stats_for_log.get("d21_roofhf_sampled_points", torch.zeros((), device=image.device)).item() > 0
            ):
                d21_roofhf_guard_last_stats_for_log = d21_roofhf_guard_stats_for_log
            d16_alpha_edge_stats_for_log = {key: value.detach() for key, value in d16_alpha_edge_stats.items()}
            if d16_alpha_edge_stats_for_log and d16_alpha_edge_stats_for_log["d16_alpha_edge_crop_pixels"].item() > 0:
                d16_alpha_edge_last_stats_for_log = d16_alpha_edge_stats_for_log
            d17_projected_structure_stats_for_log = {key: value.detach() for key, value in d17_projected_structure_stats.items()}
            if d17_projected_structure_stats_for_log and d17_projected_structure_stats_for_log["d17_projected_structure_crop_pixels"].item() > 0:
                d17_projected_structure_last_stats_for_log = d17_projected_structure_stats_for_log
            d18_boundary_stats_for_log = {key: value.detach() for key, value in d18_boundary_stats.items()}
            if d18_boundary_stats_for_log and d18_boundary_stats_for_log["d18_boundary_crop_pixels"].item() > 0:
                d18_boundary_last_stats_for_log = d18_boundary_stats_for_log
            d25_boundary_stats_for_log = {key: value.detach() for key, value in d25_boundary_stats.items()}
            if d25_boundary_stats_for_log and d25_boundary_stats_for_log["d25_boundary_sampled_crop_pixels"].item() > 0:
                d25_boundary_last_stats_for_log = d25_boundary_stats_for_log
            d19_boundary_point_pull_stats_for_log = {key: value.detach() for key, value in d19_boundary_point_pull_stats.items()}
            if d19_boundary_point_pull_stats_for_log and (
                d19_boundary_point_pull_stats_for_log["d19_boundary_point_pull_candidate_points"].item() > 0
                or d19_boundary_point_pull_stats_for_log["d19_boundary_point_pull_visible_points"].item() > 0
                or d19_boundary_point_pull_stats_for_log["d19_boundary_point_pull_responsibility_nonzero_points"].item() > 0
            ):
                d19_boundary_point_pull_last_stats_for_log = d19_boundary_point_pull_stats_for_log

            if iteration % 10 == 0 or iteration == opt.iterations:
                loss_dict = {
                    "total": f"{ema_total_loss_for_log:.{5}f}",
                    "sup": f"{ema_loss_for_log:.{5}f}",
                    "dist": f"{ema_dist_for_log:.{5}f}",
                    "normal": f"{ema_normal_for_log:.{5}f}",
                    "dist_w": f"{dist_weight:.3g}",
                    "normal_w": f"{normal_weight:.3g}",
                    "Points": f"{len(gabors.get_xyz)}"
                }
                if opt.lambda_gabor_angle > 0:
                    loss_dict["gabor_angle"] = f"{ema_gabor_angle_for_log:.{5}f}"
                if opt.lambda_gabor_kernel_consistency > 0:
                    loss_dict["gabor_kernel"] = f"{ema_gabor_kernel_for_log:.{5}f}"
                if opt.lambda_hfleak > 0:
                    loss_dict["hfleak"] = f"{ema_hfleak_for_log:.{5}f}"
                    loss_dict["hfleak_w"] = f"{hfleak_weight:.4g}"
                    if hfleak_stats_for_log:
                        loss_dict["hfleak_gate"] = f"{hfleak_stats_for_log['gate_frac'].item():.3f}"
                        loss_dict["hfleak_gate_px"] = f"{hfleak_stats_for_log['gate_pixels'].item():.0f}"
                        loss_dict["hfleak_safe_px"] = f"{hfleak_stats_for_log['safety_pixels'].item():.0f}"
                        if opt.hfleak_variant != "legacy":
                            loss_dict["hfleak_raw_px"] = f"{hfleak_stats_for_log['raw_gate_pixels'].item():.0f}"
                            loss_dict["hfleak_cap"] = f"{hfleak_stats_for_log['gate_capped'].item():.0f}"
                        if opt.hfleak_variant in ("c1", "c3", "c3b"):
                            loss_dict["hfleak_keep"] = f"{hfleak_stats_for_log['c1_keep_frac'].item():.2f}"
                            loss_dict["hfleak_edge_px"] = f"{hfleak_stats_for_log['edge_protected_pixels'].item():.0f}"
                            loss_dict["hfleak_core_px"] = f"{hfleak_stats_for_log['core_protected_pixels'].item():.0f}"
                        if opt.hfleak_variant in ("c3", "c3b"):
                            loss_dict["hfleak_lc_px"] = f"{hfleak_stats_for_log['c3_lowconf_gate_pixels'].item():.0f}"
                            loss_dict["hfleak_tex_px"] = f"{hfleak_stats_for_log['c3_texture_gate_pixels'].item():.0f}"
                            loss_dict["hfleak_tex_keep"] = f"{hfleak_stats_for_log['c3_texture_keep_frac'].item():.2f}"
                        if opt.hfleak_variant == "c3b":
                            loss_dict["hfleak_lc_add"] = f"{hfleak_stats_for_log['c3b_lowconf_added_pixels'].item():.0f}"
                        if opt.hfleak_variant == "d1_sky":
                            loss_dict["hfleak_sky_px"] = f"{hfleak_stats_for_log['sky_gate_pixels'].item():.0f}"
                            loss_dict["hfleak_sky_raw"] = f"{hfleak_stats_for_log['sky_raw_gate_pixels'].item():.0f}"
                            loss_dict["hfleak_sky_add"] = f"{hfleak_stats_for_log['sky_added_pixels'].item():.0f}"
                            loss_dict["hfleak_sky_reg"] = f"{hfleak_stats_for_log['sky_region_pixels'].item():.0f}"
                            loss_dict["hfleak_sky_frac"] = f"{hfleak_stats_for_log['sky_gate_frac'].item():.3f}"
                if opt.lambda_d16_alpha_edge > 0:
                    loss_dict["d16ae"] = f"{ema_d16_alpha_edge_for_log:.{5}f}"
                    loss_dict["d16ae_w"] = f"{d16_alpha_edge_weight:.4g}"
                    d16_display_stats = d16_alpha_edge_stats_for_log
                    if d16_alpha_edge_last_stats_for_log and (not d16_display_stats or d16_display_stats["d16_alpha_edge_crop_pixels"].item() <= 0):
                        d16_display_stats = d16_alpha_edge_last_stats_for_log
                    if d16_display_stats:
                        loss_dict["d16ae_px"] = f"{d16_display_stats['d16_alpha_edge_crop_pixels'].item():.0f}"
                        loss_dict["d16row"] = f"{d16_display_stats['d16_alpha_edge_row_loss'].item():.5f}"
                        loss_dict["d16prec"] = f"{d16_display_stats['d16_alpha_edge_precision_loss'].item():.5f}"
                        loss_dict["d16rec"] = f"{d16_display_stats['d16_alpha_edge_recall_loss'].item():.5f}"
                if opt.lambda_d17_projected_structure > 0:
                    loss_dict["d17ps"] = f"{ema_d17_projected_structure_for_log:.{5}f}"
                    loss_dict["d17ps_w"] = f"{d17_projected_structure_weight:.4g}"
                    d17_display_stats = d17_projected_structure_stats_for_log
                    if d17_projected_structure_last_stats_for_log and (not d17_display_stats or d17_display_stats["d17_projected_structure_crop_pixels"].item() <= 0):
                        d17_display_stats = d17_projected_structure_last_stats_for_log
                    if d17_display_stats:
                        loss_dict["d17px"] = f"{d17_display_stats['d17_projected_structure_crop_pixels'].item():.0f}"
                        loss_dict["d17edge"] = f"{d17_display_stats['d17_projected_structure_edge_f1_loss'].item():.5f}"
                        loss_dict["d17row"] = f"{d17_display_stats['d17_projected_structure_row_shift_loss'].item():.5f}"
                        loss_dict["d17sh"] = f"{d17_display_stats['d17_projected_structure_row_soft_shift_px'].item():.2f}"
                        loss_dict["d17col"] = f"{d17_display_stats['d17_projected_structure_col_profile_loss'].item():.5f}"
                        loss_dict["d17ori"] = f"{d17_display_stats['d17_projected_structure_orientation_loss'].item():.5f}"
                if opt.d18_boundary_responsibility:
                    d18_display_stats = d18_boundary_stats_for_log
                    if d18_boundary_last_stats_for_log and (not d18_display_stats or d18_display_stats["d18_boundary_crop_pixels"].item() <= 0):
                        d18_display_stats = d18_boundary_last_stats_for_log
                    if d18_display_stats:
                        loss_dict["d18px"] = f"{d18_display_stats['d18_boundary_crop_pixels'].item():.0f}"
                        loss_dict["d18sh"] = f"{d18_display_stats['d18_boundary_row_soft_shift_px'].item():.2f}"
                        loss_dict["d18abs"] = f"{d18_display_stats['d18_boundary_row_soft_abs_shift_px'].item():.2f}"
                        loss_dict["d18rpts"] = f"{d18_display_stats['d18_boundary_sampled_risk_points'].item():.0f}"
                        loss_dict["d18rmean"] = f"{d18_display_stats['d18_boundary_sampled_risk_mean'].item():.3f}"
                        loss_dict["d18spts"] = f"{d18_display_stats['d18_boundary_sampled_support_points'].item():.0f}"
                        loss_dict["d18smean"] = f"{d18_display_stats['d18_boundary_sampled_support_mean'].item():.3f}"
                if opt.lambda_d19_boundary_point_pull > 0:
                    loss_dict["d19pp"] = f"{ema_d19_boundary_point_pull_for_log:.{5}f}"
                    loss_dict["d19pp_w"] = f"{d19_boundary_point_pull_weight:.4g}"
                    d19_display_stats = d19_boundary_point_pull_stats_for_log
                    if d19_boundary_point_pull_last_stats_for_log and (not d19_display_stats or (
                        d19_display_stats["d19_boundary_point_pull_candidate_points"].item() <= 0
                        and d19_display_stats["d19_boundary_point_pull_visible_points"].item() <= 0
                        and d19_display_stats["d19_boundary_point_pull_responsibility_nonzero_points"].item() <= 0
                    )):
                        d19_display_stats = d19_boundary_point_pull_last_stats_for_log
                    if d19_display_stats:
                        loss_dict["d19pts"] = f"{d19_display_stats['d19_boundary_point_pull_weighted_points'].item():.0f}"
                        loss_dict["d19cand"] = f"{d19_display_stats['d19_boundary_point_pull_candidate_points'].item():.0f}"
                        loss_dict["d19vis"] = f"{d19_display_stats['d19_boundary_point_pull_visible_points'].item():.0f}"
                        loss_dict["d19nz"] = f"{d19_display_stats['d19_boundary_point_pull_responsibility_nonzero_points'].item():.0f}"
                        loss_dict["d19rmax"] = f"{d19_display_stats['d19_boundary_point_pull_responsibility_max'].item():.3f}"
                        loss_dict["d19sh"] = f"{d19_display_stats['d19_boundary_point_pull_row_shift_px'].item():.2f}"
                        loss_dict["d19pull"] = f"{d19_display_stats['d19_boundary_point_pull_pull_px'].item():.3f}"
                        loss_dict["d19resp"] = f"{d19_display_stats['d19_boundary_point_pull_responsibility_mean'].item():.3f}"
                    d19_boundary_sampler_display_stats = d18_boundary_stats_for_log
                    if d18_boundary_last_stats_for_log and (not d19_boundary_sampler_display_stats or d19_boundary_sampler_display_stats["d18_boundary_crop_pixels"].item() <= 0):
                        d19_boundary_sampler_display_stats = d18_boundary_last_stats_for_log
                    if d19_boundary_sampler_display_stats:
                        loss_dict["d19rpts"] = f"{d19_boundary_sampler_display_stats['d18_boundary_sampled_risk_points'].item():.0f}"
                        loss_dict["d19rmean"] = f"{d19_boundary_sampler_display_stats['d18_boundary_sampled_risk_mean'].item():.3f}"
                        loss_dict["d19rawmax"] = f"{d19_boundary_sampler_display_stats['d18_boundary_sampled_risk_max'].item():.3f}"
                if opt.d25_boundary_lifecycle:
                    d25_display_stats = d25_boundary_stats_for_log
                    if d25_boundary_last_stats_for_log and (not d25_display_stats or d25_display_stats["d25_boundary_sampled_crop_pixels"].item() <= 0):
                        d25_display_stats = d25_boundary_last_stats_for_log
                    if d25_display_stats:
                        loss_dict["d25_obs"] = f"{d25_display_stats['d25_boundary_sampled_observed_points'].item():.0f}"
                        loss_dict["d25_mean"] = f"{d25_display_stats['d25_boundary_sampled_risk_mean'].item():.3f}"
                    if densify_stats_for_log:
                        loss_dict["d25_hobs"] = f"{densify_stats_for_log.get('d25_boundary_observed_points', torch.zeros((), device=image.device)).item():.0f}"
                        loss_dict["d25_cblk"] = f"{densify_stats_for_log.get('d25_boundary_clone_blocked', torch.zeros((), device=image.device)).item():.0f}"
                        loss_dict["d25_sblk"] = f"{densify_stats_for_log.get('d25_boundary_split_blocked', torch.zeros((), device=image.device)).item():.0f}"
                        loss_dict["d25_rst"] = f"{densify_stats_for_log.get('d25_boundary_reset_applied', torch.zeros((), device=image.device)).item():.0f}"
                if opt.d21_roofhf_guard_enabled and opt.lambda_d21_roofhf_guard > 0:
                    loss_dict["d21hf"] = f"{ema_d21_roofhf_guard_for_log:.{5}f}"
                    loss_dict["d21hf_w"] = f"{d21_roofhf_guard_weight:.4g}"
                    d21_display_stats = d21_roofhf_guard_stats_for_log
                    if d21_roofhf_guard_last_stats_for_log and (not d21_display_stats or (
                        d21_display_stats.get("d21_roofhf_crop_pixels", torch.zeros((), device=image.device)).item() <= 0
                        and d21_display_stats.get("d21_roofhf_sampled_points", torch.zeros((), device=image.device)).item() <= 0
                    )):
                        d21_display_stats = d21_roofhf_guard_last_stats_for_log
                    if d21_display_stats:
                        loss_dict["d21crop"] = f"{d21_display_stats['d21_roofhf_crop_pixels'].item():.0f}"
                        loss_dict["d21px"] = f"{d21_display_stats['d21_roofhf_prior_pixels'].item():.0f}"
                        loss_dict["d21pts"] = f"{d21_display_stats['d21_roofhf_sampled_points'].item():.0f}"
                        loss_dict["d21frac"] = f"{d21_display_stats['d21_roofhf_sampled_point_frac'].item():.3f}"
                        loss_dict["d21cap"] = f"{d21_display_stats['d21_roofhf_capped'].item():.0f}"
                        if "d21_roofhf_cap_scale" in d21_display_stats:
                            loss_dict["d21scale"] = f"{d21_display_stats['d21_roofhf_cap_scale'].item():.2f}"
                        if "d21_roofhf_energy_mean" in d21_display_stats:
                            loss_dict["d21eng"] = f"{d21_display_stats['d21_roofhf_energy_mean'].item():.5f}"
                        if "d21_roofhf_matching_crops" in d21_display_stats:
                            loss_dict["d21crops"] = f"{d21_display_stats['d21_roofhf_matching_crops'].item():.0f}"

                # D22 logging
                if d22_higherr_hf_active and ema_d22_higherr_hf_for_log > 0:
                    loss_dict["d22hf"] = f"{ema_d22_higherr_hf_for_log:.5f}"
                    if d22_stats:
                        if d22_stats.get("d22crop", torch.zeros((), device=image.device)).item() > 0:
                            loss_dict["d22crop"] = f"{d22_stats['d22crop'].item():.0f}"
                        if d22_stats.get("d22px", torch.zeros((), device=image.device)).item() > 0:
                            loss_dict["d22px"] = f"{d22_stats['d22px'].item():.0f}"
                        if d22_stats.get("d22pts", torch.zeros((), device=image.device)).item() > 0:
                            loss_dict["d22pts"] = f"{d22_stats['d22pts'].item():.0f}"
                        if d22_stats.get("d22eng", torch.zeros((), device=image.device)).item() > 0:
                            loss_dict["d22eng"] = f"{d22_stats['d22eng'].item():.5f}"
                        loss_dict["d21min"] = f"{opt.d21_roofhf_guard_min_points}"

                # D23 logging
                if d23_sky_pollution_active and ema_d23_sky_pollution_for_log > 0:
                    loss_dict["d23sky"] = f"{ema_d23_sky_pollution_for_log:.5f}"
                    if d23_stats:
                        if d23_stats.get("d23crop", torch.zeros((), device=image.device)).item() > 0:
                            loss_dict["d23crop"] = f"{d23_stats['d23crop'].item():.0f}"
                        if d23_stats.get("d23green", torch.zeros((), device=image.device)).item() > 0:
                            loss_dict["d23green"] = f"{d23_stats['d23green'].item():.5f}"
                        if d23_stats.get("d23dark", torch.zeros((), device=image.device)).item() > 0:
                            loss_dict["d23dark"] = f"{d23_stats['d23dark'].item():.5f}"
                        if d23_stats.get("d23blue", torch.zeros((), device=image.device)).item() > 0:
                            loss_dict["d23blue"] = f"{d23_stats['d23blue'].item():.5f}"
                if opt.lambda_sky_band > 0:
                    loss_dict["skyband"] = f"{ema_sky_band_for_log:.{5}f}"
                    loss_dict["skyband_w"] = f"{sky_band_weight:.4g}"
                    if sky_band_stats_for_log:
                        loss_dict["skyband_px"] = f"{sky_band_stats_for_log['sky_band_prior_pixels'].item():.0f}"
                        loss_dict["skyband_pts"] = f"{sky_band_stats_for_log['sky_band_sampled_points'].item():.0f}"
                        loss_dict["skyband_frac"] = f"{sky_band_stats_for_log['sky_band_sampled_point_frac'].item():.3f}"
                        loss_dict["skyband_cap"] = f"{sky_band_stats_for_log['sky_band_capped'].item():.0f}"
                        if "sky_band_cap_scale" in sky_band_stats_for_log:
                            loss_dict["skyband_scale"] = f"{sky_band_stats_for_log['sky_band_cap_scale'].item():.2f}"
                        if "sky_band_overcap_ratio" in sky_band_stats_for_log:
                            loss_dict["skyband_over"] = f"{sky_band_stats_for_log['sky_band_overcap_ratio'].item():.2f}"
                        if "sky_band_inner_protected_pixels" in sky_band_stats_for_log and "sky_band_subject_protected_pixels" in sky_band_stats_for_log:
                            protected_pixels = sky_band_stats_for_log['sky_band_inner_protected_pixels'] + sky_band_stats_for_log['sky_band_subject_protected_pixels']
                            loss_dict["skyband_prot"] = f"{protected_pixels.item():.0f}"
                        if "sky_band_texture_protected_pixels" in sky_band_stats_for_log:
                            loss_dict["skyband_tex"] = f"{sky_band_stats_for_log['sky_band_texture_protected_pixels'].item():.0f}"
                        if opt.sky_band_w05_protect and "sky_band_w05_protect_active" in sky_band_stats_for_log and sky_band_stats_for_log["sky_band_w05_protect_active"].item() > 0:
                            loss_dict["skyband_w05p"] = f"{sky_band_stats_for_log['sky_band_w05_protect_sampled_points'].item():.0f}"
                            loss_dict["skyband_w05rm"] = f"{sky_band_stats_for_log['sky_band_w05_protect_removed_prior_mean'].item():.3f}"
                            if "sky_band_w05_protected_prior_frac" in sky_band_stats_for_log:
                                loss_dict["skyband_w05ov"] = f"{sky_band_stats_for_log['sky_band_w05_protected_prior_frac'].item():.3f}"
                            if "sky_band_w05_removed_prior_sum" in sky_band_stats_for_log:
                                loss_dict["skyband_w05rs"] = f"{sky_band_stats_for_log['sky_band_w05_removed_prior_sum'].item():.2f}"
                        if "sky_band_protect_active" in sky_band_stats_for_log and sky_band_stats_for_log["sky_band_protect_active"].item() > 0:
                            loss_dict["skyband_prp"] = f"{sky_band_stats_for_log['sky_band_protect_sampled_points'].item():.0f}"
                            loss_dict["skyband_prrm"] = f"{sky_band_stats_for_log['sky_band_protect_removed_prior_mean'].item():.3f}"
                            loss_dict["skyband_prov"] = f"{sky_band_stats_for_log['sky_band_protect_protected_prior_frac'].item():.3f}"
                            loss_dict["skyband_prrs"] = f"{sky_band_stats_for_log['sky_band_protect_removed_prior_sum'].item():.2f}"
                        if "sky_band_d3_protect_soft_pixels" in sky_band_stats_for_log and sky_band_stats_for_log["sky_band_d3_protect_soft_pixels"].item() > 0:
                            loss_dict["skyband_d3seed"] = f"{sky_band_stats_for_log['sky_band_d3_protect_seed_pixels'].item():.0f}"
                            loss_dict["skyband_d3soft"] = f"{sky_band_stats_for_log['sky_band_d3_protect_soft_pixels'].item():.0f}"
                            loss_dict["skyband_d3ov"] = f"{sky_band_stats_for_log['sky_band_d3_protect_on_prior_frac'].item():.3f}"
                if opt.lambda_sky_band_opacity_scale > 0:
                    loss_dict["skyband_os"] = f"{ema_sky_band_os_for_log:.{5}f}"
                    loss_dict["skyband_os_w"] = f"{sky_band_os_weight:.4g}"
                    if sky_band_stats_for_log and "sky_band_os_sampled_points" in sky_band_stats_for_log:
                        loss_dict["skyband_os_pts"] = f"{sky_band_stats_for_log['sky_band_os_sampled_points'].item():.0f}"
                        loss_dict["skyband_os_op"] = f"{sky_band_stats_for_log['sky_band_os_opacity_mean'].item():.3f}"
                        loss_dict["skyband_os_sc"] = f"{sky_band_stats_for_log['sky_band_os_scale_mean'].item():.4f}"
                        loss_dict["skyband_os_cap"] = f"{sky_band_stats_for_log['sky_band_os_capped'].item():.0f}"
                if opt.sky_densify_risk:
                    if sky_band_stats_for_log and "sky_densify_risk_sampled_points" in sky_band_stats_for_log:
                        loss_dict["skyr_pts"] = f"{sky_band_stats_for_log['sky_densify_risk_sampled_points'].item():.0f}"
                        loss_dict["skyr_mean"] = f"{sky_band_stats_for_log['sky_densify_risk_sampled_mean'].item():.3f}"
                        if "sky_densify_risk_protect_sampled_mean" in sky_band_stats_for_log:
                            loss_dict["skyr_pmean"] = f"{sky_band_stats_for_log['sky_densify_risk_protect_sampled_mean'].item():.3f}"
                        if "sky_densify_risk_effective_sampled_mean" in sky_band_stats_for_log:
                            loss_dict["skyr_emean"] = f"{sky_band_stats_for_log['sky_densify_risk_effective_sampled_mean'].item():.3f}"
                        if "sky_densify_risk_reset_far_sampled_points" in sky_band_stats_for_log:
                            loss_dict["skyr_fpts"] = f"{sky_band_stats_for_log['sky_densify_risk_reset_far_sampled_points'].item():.0f}"
                            loss_dict["skyr_nprt"] = f"{sky_band_stats_for_log['sky_densify_risk_reset_near_protected_points'].item():.0f}"
                        if "sky_densify_risk_structure_support_sampled_points" in sky_band_stats_for_log:
                            loss_dict["skyr_sp"] = f"{sky_band_stats_for_log['sky_densify_risk_structure_support_sampled_points'].item():.0f}"
                        if opt.d14_spatial_relief and "d14_crop_union_pixels" in sky_band_stats_for_log:
                            loss_dict["d14_px"] = f"{sky_band_stats_for_log['d14_crop_union_pixels'].item():.0f}"
                        if opt.d14_spatial_relief and "d14_support_mean" in sky_band_stats_for_log:
                            loss_dict["d14_sup"] = f"{sky_band_stats_for_log['d14_support_mean'].item():.3f}"
                        if opt.d14_spatial_relief and "d14_tiles_sky_suppressed_pixels" in sky_band_stats_for_log:
                            loss_dict["d14_tsky"] = f"{sky_band_stats_for_log['d14_tiles_sky_suppressed_pixels'].item():.0f}"
                        if opt.d15_category_relief and "d15_crop_union_pixels" in sky_band_stats_for_log:
                            loss_dict["d15_px"] = f"{sky_band_stats_for_log['d15_crop_union_pixels'].item():.0f}"
                        if opt.d15_category_relief and "d15_roof_support_mean" in sky_band_stats_for_log:
                            loss_dict["d15_rsup"] = f"{sky_band_stats_for_log['d15_roof_support_mean'].item():.3f}"
                        if opt.d15_category_relief and "d15_plaque_support_mean" in sky_band_stats_for_log:
                            loss_dict["d15_psup"] = f"{sky_band_stats_for_log['d15_plaque_support_mean'].item():.3f}"
                        if opt.d15_category_relief and "d15_tiles_support_mean" in sky_band_stats_for_log:
                            loss_dict["d15_tsup"] = f"{sky_band_stats_for_log['d15_tiles_support_mean'].item():.3f}"
                    if densify_stats_for_log:
                        loss_dict["skyr_obs"] = f"{densify_stats_for_log['sky_densify_risk_observed_points'].item():.0f}"
                        if "sky_densify_risk_max_value" in densify_stats_for_log:
                            loss_dict["skyr_max"] = f"{densify_stats_for_log['sky_densify_risk_max_value'].item():.3f}"
                        loss_dict["skyr_cblk"] = f"{densify_stats_for_log['sky_densify_risk_clone_blocked'].item():.0f}"
                        loss_dict["skyr_sblk"] = f"{densify_stats_for_log['sky_densify_risk_split_blocked'].item():.0f}"
                        loss_dict["skyr_prn"] = f"{densify_stats_for_log['sky_densify_risk_pruned'].item():.0f}"
                        loss_dict["skyr_ores"] = f"{densify_stats_for_log['sky_densify_risk_opacity_reset_applied'].item():.0f}"
                        loss_dict["skyr_fobs"] = f"{densify_stats_for_log['sky_densify_risk_edge_aware_reset_observed_points'].item():.0f}"
                        loss_dict["skyr_ears"] = f"{densify_stats_for_log['sky_densify_risk_edge_aware_reset_applied'].item():.0f}"
                        if "sky_densify_risk_structure_support_observed_points" in densify_stats_for_log:
                            loss_dict["skyr_sobs"] = f"{densify_stats_for_log['sky_densify_risk_structure_support_observed_points'].item():.0f}"
                        if "sky_densify_risk_edge_aware_reset_structure_protected_candidates" in densify_stats_for_log:
                            loss_dict["skyr_sprt"] = f"{densify_stats_for_log['sky_densify_risk_edge_aware_reset_structure_protected_candidates'].item():.0f}"
                        if "sky_densify_risk_clone_structure_relieved" in densify_stats_for_log and "sky_densify_risk_split_structure_relieved" in densify_stats_for_log:
                            structure_relieved = densify_stats_for_log['sky_densify_risk_clone_structure_relieved'] + densify_stats_for_log['sky_densify_risk_split_structure_relieved']
                            loss_dict["skyr_srel"] = f"{structure_relieved.item():.0f}"
                        if "sky_densify_risk_structure_support_inherited_children" in densify_stats_for_log:
                            loss_dict["skyr_sinh"] = f"{densify_stats_for_log['sky_densify_risk_structure_support_inherited_children'].item():.0f}"
                        if "sky_densify_risk_structure_support_inherited_mean" in densify_stats_for_log:
                            loss_dict["skyr_simean"] = f"{densify_stats_for_log['sky_densify_risk_structure_support_inherited_mean'].item():.3f}"
                        if "sky_densify_risk_structure_relief_floor_capped" in densify_stats_for_log:
                            loss_dict["skyr_rfcap"] = f"{densify_stats_for_log['sky_densify_risk_structure_relief_floor_capped'].item():.0f}"
                        if "sky_densify_risk_structure_relief_eligible_points" in densify_stats_for_log:
                            loss_dict["skyr_relig"] = f"{densify_stats_for_log['sky_densify_risk_structure_relief_eligible_points'].item():.0f}"
                        if opt.d15_category_relief and "sky_densify_risk_d15_plaque_structure_relieved" in densify_stats_for_log:
                            loss_dict["d15_prel"] = f"{densify_stats_for_log['sky_densify_risk_d15_plaque_structure_relieved'].item():.0f}"
                        if opt.d15_category_relief and "sky_densify_risk_d15_tiles_eaves_relieved" in densify_stats_for_log:
                            loss_dict["d15_trel"] = f"{densify_stats_for_log['sky_densify_risk_d15_tiles_eaves_relieved'].item():.0f}"
                if gabor_frequency_mask is not None:
                    loss_dict["gabor_cutoff"] = f"{gabor_frequency_mask.cycles_per_pixel:.3f}"
                if opt.gabor_confidence_regularizer:
                    loss_dict["gabor_conf"] = f"{gabor_confidence_weight:.2f}"
                    if gabor_confidence_map is not None:
                        loss_dict["gabor_conf_mean"] = f"{gabor_confidence_map.mean().item():.2f}"
                progress_bar.set_postfix(loss_dict)

                progress_bar.update(min(10, opt.iterations - progress_bar.n))
            if iteration == opt.iterations:
                progress_bar.close()

            # Log and save
            if tb_writer is not None:
                tb_writer.add_scalar('train_loss_patches/total_loss', total_loss.item(), iteration)
                tb_writer.add_scalar('train_loss_patches/sup_loss', sup_loss.item(), iteration)
                tb_writer.add_scalar('train_loss_patches/dist_loss', ema_dist_for_log, iteration)
                tb_writer.add_scalar('train_loss_patches/dist_loss_raw', ema_dist_raw_for_log, iteration)
                tb_writer.add_scalar('train_loss_patches/dist_loss_weighted', dist_loss.item(), iteration)
                tb_writer.add_scalar('train_loss_patches/lambda_dist_effective', dist_weight, iteration)
                tb_writer.add_scalar('train_loss_patches/dist_mask_mean', dist_regularizer_stats['mask_mean'].item(), iteration)
                tb_writer.add_scalar('train_loss_patches/dist_mask_valid', dist_regularizer_stats['mask_valid'].item(), iteration)
                tb_writer.add_scalar('train_loss_patches/dist_mask_pixels', dist_regularizer_stats['mask_pixels'].item(), iteration)
                tb_writer.add_scalar('train_loss_patches/dist_structure_protect_enabled', dist_regularizer_stats['dist_structure_protect_enabled'].item(), iteration)
                tb_writer.add_scalar('train_loss_patches/dist_structure_protect_mean', dist_regularizer_stats['dist_structure_protect_mean'].item(), iteration)
                tb_writer.add_scalar('train_loss_patches/dist_structure_protect_max', dist_regularizer_stats['dist_structure_protect_max'].item(), iteration)
                tb_writer.add_scalar('train_loss_patches/dist_mask_mean_before_structure', dist_regularizer_stats['dist_mask_mean_before_structure'].item(), iteration)
                tb_writer.add_scalar('train_loss_patches/dist_mask_mean_after_structure', dist_regularizer_stats['dist_mask_mean_after_structure'].item(), iteration)
                tb_writer.add_scalar('train_loss_patches/normal_loss', ema_normal_for_log, iteration)
                tb_writer.add_scalar('train_loss_patches/normal_loss_raw', ema_normal_raw_for_log, iteration)
                tb_writer.add_scalar('train_loss_patches/normal_loss_weighted', normal_loss.item(), iteration)
                tb_writer.add_scalar('train_loss_patches/lambda_normal_effective', normal_weight, iteration)
                tb_writer.add_scalar('train_loss_patches/normal_mask_mean', normal_regularizer_stats['mask_mean'].item(), iteration)
                tb_writer.add_scalar('train_loss_patches/normal_mask_valid', normal_regularizer_stats['mask_valid'].item(), iteration)
                tb_writer.add_scalar('train_loss_patches/normal_mask_pixels', normal_regularizer_stats['mask_pixels'].item(), iteration)
                if opt.lambda_gabor_angle > 0:
                    tb_writer.add_scalar('train_loss_patches/gabor_angle_loss', ema_gabor_angle_for_log, iteration)
                if opt.lambda_gabor_kernel_consistency > 0:
                    tb_writer.add_scalar('train_loss_patches/gabor_kernel_consistency_loss', ema_gabor_kernel_for_log, iteration)
                if opt.lambda_hfleak > 0:
                    tb_writer.add_scalar('train_loss_patches/hfleak_loss', ema_hfleak_for_log, iteration)
                    tb_writer.add_scalar('train_loss_patches/hfleak_weight', hfleak_weight, iteration)
                    if hfleak_stats_for_log:
                        for stat_name, stat_value in hfleak_stats_for_log.items():
                            tb_writer.add_scalar(f'train_loss_patches/hfleak_{stat_name}', stat_value.item(), iteration)
                if opt.lambda_d16_alpha_edge > 0:
                    tb_writer.add_scalar('train_loss_patches/d16_alpha_edge_loss', ema_d16_alpha_edge_for_log, iteration)
                    tb_writer.add_scalar('train_loss_patches/d16_alpha_edge_weight', d16_alpha_edge_weight, iteration)
                    if d16_alpha_edge_stats_for_log:
                        for stat_name, stat_value in d16_alpha_edge_stats_for_log.items():
                            tb_writer.add_scalar(f'train_loss_patches/{stat_name}', stat_value.item(), iteration)
                if opt.lambda_d17_projected_structure > 0:
                    tb_writer.add_scalar('train_loss_patches/d17_projected_structure_loss', ema_d17_projected_structure_for_log, iteration)
                    tb_writer.add_scalar('train_loss_patches/d17_projected_structure_weight', d17_projected_structure_weight, iteration)
                    if d17_projected_structure_stats_for_log:
                        for stat_name, stat_value in d17_projected_structure_stats_for_log.items():
                            tb_writer.add_scalar(f'train_loss_patches/{stat_name}', stat_value.item(), iteration)
                if opt.d18_boundary_responsibility and d18_boundary_stats_for_log:
                    for stat_name, stat_value in d18_boundary_stats_for_log.items():
                        tb_writer.add_scalar(f'train_loss_patches/{stat_name}', stat_value.item(), iteration)
                if opt.d25_boundary_lifecycle:
                    if d25_boundary_stats_for_log:
                        for stat_name, stat_value in d25_boundary_stats_for_log.items():
                            tb_writer.add_scalar(f'train_loss_patches/{stat_name}', stat_value.item(), iteration)
                    if densify_stats_for_log:
                        for stat_name, stat_value in densify_stats_for_log.items():
                            if stat_name.startswith('d25_boundary_'):
                                tb_writer.add_scalar(f'train_loss_patches/{stat_name}', stat_value.item(), iteration)
                if opt.lambda_d19_boundary_point_pull > 0:
                    tb_writer.add_scalar('train_loss_patches/d19_boundary_point_pull_loss', ema_d19_boundary_point_pull_for_log, iteration)
                    tb_writer.add_scalar('train_loss_patches/d19_boundary_point_pull_weight', d19_boundary_point_pull_weight, iteration)
                    if d19_boundary_point_pull_stats_for_log:
                        for stat_name, stat_value in d19_boundary_point_pull_stats_for_log.items():
                            tb_writer.add_scalar(f'train_loss_patches/{stat_name}', stat_value.item(), iteration)
                if opt.d21_roofhf_guard_enabled and opt.lambda_d21_roofhf_guard > 0:
                    tb_writer.add_scalar('train_loss_patches/d21_roofhf_guard_loss', ema_d21_roofhf_guard_for_log, iteration)
                    tb_writer.add_scalar('train_loss_patches/d21_roofhf_guard_weight', d21_roofhf_guard_weight, iteration)
                    if d21_roofhf_guard_stats_for_log:
                        for stat_name, stat_value in d21_roofhf_guard_stats_for_log.items():
                            tb_writer.add_scalar(f'train_loss_patches/{stat_name}', stat_value.item(), iteration)
                if opt.lambda_sky_band > 0:
                    tb_writer.add_scalar('train_loss_patches/sky_band_loss', ema_sky_band_for_log, iteration)
                    tb_writer.add_scalar('train_loss_patches/sky_band_weight', sky_band_weight, iteration)
                    if sky_band_stats_for_log:
                        for stat_name, stat_value in sky_band_stats_for_log.items():
                            tb_writer.add_scalar(f'train_loss_patches/{stat_name}', stat_value.item(), iteration)
                if opt.lambda_sky_band_opacity_scale > 0:
                    tb_writer.add_scalar('train_loss_patches/sky_band_opacity_scale_loss', ema_sky_band_os_for_log, iteration)
                    tb_writer.add_scalar('train_loss_patches/sky_band_opacity_scale_weight', sky_band_os_weight, iteration)
                    if sky_band_stats_for_log:
                        for stat_name, stat_value in sky_band_stats_for_log.items():
                            if stat_name.startswith('sky_band_os_'):
                                tb_writer.add_scalar(f'train_loss_patches/{stat_name}', stat_value.item(), iteration)
                if opt.sky_densify_risk:
                    if sky_band_stats_for_log:
                        for stat_name, stat_value in sky_band_stats_for_log.items():
                            if stat_name.startswith('sky_densify_risk_'):
                                tb_writer.add_scalar(f'train_loss_patches/{stat_name}', stat_value.item(), iteration)
                    if densify_stats_for_log:
                        for stat_name, stat_value in densify_stats_for_log.items():
                            if stat_name.startswith('sky_densify_risk_'):
                                tb_writer.add_scalar(f'train_loss_patches/{stat_name}', stat_value.item(), iteration)
                if opt.d14_spatial_relief and sky_band_stats_for_log:
                    for stat_name, stat_value in sky_band_stats_for_log.items():
                        if stat_name.startswith('d14_'):
                            tb_writer.add_scalar(f'train_loss_patches/{stat_name}', stat_value.item(), iteration)
                if opt.d15_category_relief and sky_band_stats_for_log:
                    for stat_name, stat_value in sky_band_stats_for_log.items():
                        if stat_name.startswith('d15_'):
                            tb_writer.add_scalar(f'train_loss_patches/{stat_name}', stat_value.item(), iteration)
                if gabor_frequency_mask is not None:
                    tb_writer.add_scalar('train_loss_patches/gabor_cutoff_cycles_per_pixel', gabor_frequency_mask.cycles_per_pixel, iteration)
                if opt.gabor_confidence_regularizer:
                    tb_writer.add_scalar('train_loss_patches/gabor_confidence_weight', gabor_confidence_weight, iteration)
                    if gabor_confidence_map is not None:
                        tb_writer.add_scalar('train_loss_patches/gabor_confidence_mean', gabor_confidence_map.mean().item(), iteration)
                        tb_writer.add_scalar('train_loss_patches/gabor_confidence_nonzero_ratio', (gabor_confidence_map > 0).to(dtype=torch.float32).mean().item(), iteration)

            try:
                training_report(tb_writer, iteration, Ll1, total_loss, l1_loss, iter_start.elapsed_time(iter_end), testing_iterations, scene, render, (pipe, background, 1.0, None, gabor_frequency_mask, opt, gabor_confidence_weight), sup_loss=sup_loss)
            except RuntimeError as error:
                if handle_training_exception(opt, scene, gabors, iteration, error):
                    progress_bar.close()
                    return
                raise
            if (iteration in saving_iterations):
                print("\n[ITER {}] Saving Gabors".format(iteration))
                scene.save(iteration)

            stop_reason = safe_stop_reason(opt, gabors)
            if stop_reason is not None:
                print("\n[ITER {}] Safe stop: {}".format(iteration, stop_reason))
                if opt.save_on_safe_stop:
                    save_safe_stop_state(scene, gabors, iteration)
                progress_bar.close()
                return

            # Densification
            if iteration < opt.densify_until_iter:
                gabors.max_radii2D[visibility_filter] = torch.max(gabors.max_radii2D[visibility_filter], radii[visibility_filter])
                gabors.add_densification_stats(
                    viewspace_point_tensor,
                    visibility_filter,
                    gradient_weights=w06_subject_densify_weight,
                )

                if iteration > opt.densify_from_iter and iteration % opt.densification_interval == 0:
                    if not transfer:
                        track_position = None
                        track_scale = None
                    size_threshold = 20 if iteration > opt.opacity_reset_interval else None
                    before_densify_points = len(gabors.get_xyz)
                    try:
                        densify_stats = gabors.densify_and_prune(
                            opt.densify_grad_threshold,
                            opt.opacity_cull,
                            scene.cameras_extent,
                            size_threshold,
                            opt.max_new_points_per_densify,
                            opt.max_total_points,
                            sky_risk_enabled=opt.sky_densify_risk,
                            sky_risk_clone_threshold=opt.sky_densify_risk_clone_threshold,
                            sky_risk_split_threshold=opt.sky_densify_risk_split_threshold,
                            sky_risk_prune=opt.sky_densify_risk_prune,
                            sky_risk_prune_threshold=opt.sky_densify_risk_prune_threshold,
                            sky_risk_prune_opacity=opt.sky_densify_risk_prune_opacity,
                            sky_risk_min_observations=opt.sky_densify_risk_min_observations,
                            sky_risk_score_mode=opt.sky_densify_risk_score_mode,
                            sky_risk_max_weight=opt.sky_densify_risk_max_weight,
                            iteration=iteration,
                            sky_risk_opacity_reset=opt.sky_densify_risk_opacity_reset,
                            sky_risk_opacity_reset_start_iter=opt.sky_densify_risk_opacity_reset_start_iter,
                            sky_risk_opacity_reset_interval=opt.sky_densify_risk_opacity_reset_interval,
                            sky_risk_opacity_reset_threshold=opt.sky_densify_risk_opacity_reset_threshold,
                            sky_risk_opacity_reset_min_opacity=opt.sky_densify_risk_opacity_reset_min_opacity,
                            sky_risk_opacity_reset_target=opt.sky_densify_risk_opacity_reset_target,
                            sky_risk_opacity_reset_min_scale_frac=opt.sky_densify_risk_opacity_reset_min_scale_frac,
                            sky_risk_opacity_reset_max_frac=opt.sky_densify_risk_opacity_reset_max_frac,
                            sky_risk_opacity_reset_max_points=opt.sky_densify_risk_opacity_reset_max_points,
                            sky_risk_edge_aware_reset=opt.sky_densify_risk_edge_aware_reset,
                            sky_risk_edge_aware_reset_min_far_risk=opt.sky_densify_risk_edge_aware_reset_min_far_risk,
                            sky_risk_edge_aware_reset_min_observations=opt.sky_densify_risk_edge_aware_reset_min_observations,
                            sky_risk_edge_aware_reset_target=opt.sky_densify_risk_edge_aware_reset_target,
                            sky_risk_edge_aware_reset_min_opacity=opt.sky_densify_risk_edge_aware_reset_min_opacity,
                            sky_risk_edge_aware_reset_min_scale_frac=opt.sky_densify_risk_edge_aware_reset_min_scale_frac,
                            sky_risk_edge_aware_reset_max_frac=opt.sky_densify_risk_edge_aware_reset_max_frac,
                            sky_risk_edge_aware_reset_max_points=opt.sky_densify_risk_edge_aware_reset_max_points,
                            structure_support_enabled=opt.sky_densify_risk_structure_support,
                            structure_support_threshold=opt.sky_densify_risk_structure_support_threshold,
                            structure_support_strength=opt.sky_densify_risk_structure_support_strength,
                            structure_support_min_observations=opt.d15_category_support_min_observations if opt.d15_category_relief else opt.sky_densify_risk_structure_support_min_observations,
                            structure_support_mode=opt.d15_category_support_mode if opt.d15_category_relief else opt.sky_densify_risk_structure_support_mode,
                            structure_support_reset_source=opt.sky_densify_risk_structure_support_reset_source,
                            structure_support_reset_veto=opt.sky_densify_risk_structure_support_reset_veto,
                            structure_support_densify_relief=opt.sky_densify_risk_structure_support_densify_relief,
                            structure_support_inherit_children=opt.d15_category_support_inherit_children if opt.d15_category_relief else opt.sky_densify_risk_structure_support_inherit_children,
                            structure_support_inherit_decay=opt.d15_category_support_inherit_decay if opt.d15_category_relief else opt.sky_densify_risk_structure_support_inherit_decay,
                            structure_support_inherit_denom_cap=opt.d15_category_support_inherit_denom_cap if opt.d15_category_relief else opt.sky_densify_risk_structure_support_inherit_denom_cap,
                            structure_support_inherit_scope=opt.d15_category_support_inherit_scope if opt.d15_category_relief else opt.sky_densify_risk_structure_support_inherit_scope,
                            structure_support_relief_floor=opt.sky_densify_risk_structure_support_relief_floor,
                            structure_support_relief_require_threshold=opt.sky_densify_risk_structure_support_relief_require_threshold,
                            category_support_thresholds=d15_thresholds if opt.d15_category_relief else None,
                            category_support_strengths=d15_strengths if opt.d15_category_relief else None,
                            category_support_relief_floors=d15_floors if opt.d15_category_relief else None,
                            category_support_require_thresholds=d15_requires if opt.d15_category_relief else None,
                            d25_boundary_lifecycle=opt.d25_boundary_lifecycle and iteration >= opt.d25_boundary_start_iter,
                            d25_boundary_min_observations=opt.d25_boundary_min_observations,
                            d25_boundary_clone_threshold=opt.d25_boundary_clone_threshold,
                            d25_boundary_split_threshold=opt.d25_boundary_split_threshold,
                            d25_boundary_support_threshold=opt.d25_boundary_support_threshold,
                            d25_boundary_support_strength=opt.d25_boundary_support_strength,
                            d25_boundary_opacity_reset=opt.d25_boundary_opacity_reset,
                            d25_boundary_reset_start_iter=opt.d25_boundary_reset_start_iter,
                            d25_boundary_reset_interval=opt.d25_boundary_reset_interval,
                            d25_boundary_reset_threshold=opt.d25_boundary_reset_threshold,
                            d25_boundary_reset_min_opacity=opt.d25_boundary_reset_min_opacity,
                            d25_boundary_reset_target=opt.d25_boundary_reset_target,
                            d25_boundary_reset_min_scale_frac=opt.d25_boundary_reset_min_scale_frac,
                            d25_boundary_reset_max_frac=opt.d25_boundary_reset_max_frac,
                            d25_boundary_reset_max_points=opt.d25_boundary_reset_max_points,
                            d25_boundary_reset_support_veto=opt.d25_boundary_reset_support_veto,
                            skip_boundary_reset=(iteration % opt.opacity_reset_interval == 0 or (dataset.white_background and iteration == opt.densify_from_iter)),
                        )
                        densify_stats_for_log = {key: value.detach() for key, value in densify_stats.items()}
                    except RuntimeError as error:
                        if handle_training_exception(opt, scene, gabors, iteration, error):
                            progress_bar.close()
                            return
                        raise
                    after_densify_points = len(gabors.get_xyz)
                    if transfer:
                        track_scale.reindex(gabors.track_ids)
                    growth_stop_reason = point_growth_stop_reason(opt, before_densify_points, after_densify_points)
                    if growth_stop_reason is not None:
                        print("\n[ITER {}] Safe stop: {}".format(iteration, growth_stop_reason))
                        if opt.save_on_safe_stop:
                            save_safe_stop_state(scene, gabors, iteration)
                        progress_bar.close()
                        return

                if iteration % opt.opacity_reset_interval == 0 or (dataset.white_background and iteration == opt.densify_from_iter):
                    try:
                        gabors.reset_opacity()
                    except RuntimeError as error:
                        if handle_training_exception(opt, scene, gabors, iteration, error):
                            progress_bar.close()
                            return
                        raise

            # Optimizer step
            if iteration < opt.iterations:
                try:
                    if xyz_impulse and iteration >= opt.densify_until_iter:
                        limit_xyz_innovation(gabors, xyz_impulse, iteration - 1)
                    gabors.optimizer.step()
                    if hasattr(frequency_probe, "record_adam"):
                        frequency_probe.record_adam(gabors)
                    if transfer and track_scale.mapping is not None:
                        track_scale.apply_registered(gabors, track_position, iteration)
                    else:
                        if track_position is not None:
                            track_position.apply(gabors.get_xyz)
                        if track_scale is not None:
                            track_scale.apply(gabors._scaling, iteration)
                    gabors.optimizer.zero_grad(set_to_none = True)
                except RuntimeError as error:
                    if handle_training_exception(opt, scene, gabors, iteration, error):
                        progress_bar.close()
                        return
                    raise

            if (iteration in checkpoint_iterations):
                print("\n[ITER {}] Saving Checkpoint".format(iteration))
                torch.save((gabors.capture(), iteration), scene.model_path + "/chkpnt" + str(iteration) + ".pth")

            if hasattr(frequency_probe, "save_progress"):
                frequency_probe.save_progress(iteration, gabors, viewpoint_stack)
            if frequency_probe is not None and frequency_probe.after_step(iteration, gabors):
                progress_bar.close()
                return

        with torch.no_grad():        
            if network_gui.conn == None:
                network_gui.try_connect(dataset.render_items)
            while network_gui.conn != None:
                try:
                    net_image_bytes = None
                    custom_cam, do_training, keep_alive, scaling_modifer, render_mode = network_gui.receive()
                    if custom_cam != None:
                        render_pkg = render(custom_cam, gabors, pipe, background, scaling_modifer, gabor_frequency_mask=gabor_frequency_mask)
                        net_image = render_net_image(render_pkg, dataset.render_items, render_mode, custom_cam)
                        net_image_bytes = memoryview((torch.clamp(net_image, min=0, max=1.0) * 255).byte().permute(1, 2, 0).contiguous().cpu().numpy())
                    metrics_dict = {
                        "#": gabors.get_opacity.shape[0],
                        "loss": ema_loss_for_log
                        # Add more metrics as needed
                    }
                    # Send the data
                    network_gui.send(net_image_bytes, dataset.source_path, metrics_dict)
                    if do_training and ((iteration < int(opt.iterations)) or not keep_alive):
                        break
                except Exception as e:
                    # raise e
                    network_gui.conn = None

    progress_bar.close()
    if opt.render_test_after_training:
        render_test_set_after_training(
            scene,
            gabors,
            pipe,
            background,
            dataset.model_path,
            opt.iterations,
            opt.render_test_limit,
        )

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

@torch.no_grad()
def training_report(tb_writer, iteration, Ll1, loss, l1_loss, elapsed, testing_iterations, scene : Scene, renderFunc, renderArgs, sup_loss=None):
    if tb_writer:
        tb_writer.add_scalar('train_loss_patches/reg_loss', Ll1.item(), iteration)
        tb_writer.add_scalar('train_loss_patches/total_loss', loss.item(), iteration)
        if sup_loss is not None:
            tb_writer.add_scalar('train_loss_patches/sup_loss', sup_loss.item(), iteration)
        tb_writer.add_scalar('iter_time', elapsed, iteration)
        tb_writer.add_scalar('total_points', scene.gabors.get_xyz.shape[0], iteration)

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
                    pipe, background, scaling_modifier, override_color, gabor_frequency_mask = renderArgs[:5]
                    opt = renderArgs[5] if len(renderArgs) > 5 else None
                    gabor_confidence_weight = renderArgs[6] if len(renderArgs) > 6 else 0.0
                    gabor_confidence_map = None
                    if opt is not None and opt.gabor_confidence_regularizer and gabor_confidence_weight > 0 and viewpoint.loss_weight_map is not None:
                        gabor_confidence_map = build_gabor_confidence_map(
                            viewpoint.loss_weight_map,
                            opt.gabor_confidence_subject_threshold,
                            opt.gabor_confidence_erode_pixels,
                            opt.gabor_confidence_exclusion_pixels,
                            opt.gabor_confidence_mode,
                            opt.gabor_confidence_soft_width,
                            opt.gabor_confidence_soft_floor,
                            opt.gabor_confidence_soft_dilate_pixels,
                            structure_image=viewpoint.original_image.to("cuda"),
                            structure_gate=opt.gabor_confidence_structure_gate,
                            structure_weight=opt.gabor_confidence_structure_weight,
                            structure_threshold=opt.gabor_confidence_structure_threshold,
                            structure_width=opt.gabor_confidence_structure_width,
                            structure_floor=opt.gabor_confidence_structure_floor,
                            structure_dilate_pixels=opt.gabor_confidence_structure_dilate_pixels,
                            asym_boundary=opt.gabor_confidence_asym_boundary,
                            inside_band_weight=opt.gabor_confidence_inside_band_weight,
                            outside_band_weight=opt.gabor_confidence_outside_band_weight,
                            shell_inner_pixels=opt.gabor_confidence_shell_inner_pixels,
                            shell_outer_pixels=opt.gabor_confidence_shell_outer_pixels,
                            shell_strength=opt.gabor_confidence_shell_strength,
                            shell_floor=opt.gabor_confidence_shell_floor,
                            shell_blur_pixels=opt.gabor_confidence_shell_blur_pixels,
                        )
                    render_pkg = renderFunc(
                        viewpoint,
                        scene.gabors,
                        pipe,
                        background,
                        scaling_modifier,
                        override_color,
                        gabor_frequency_mask,
                        gabor_confidence_map=None,
                        gabor_confidence_weight=gabor_confidence_weight,
                        gabor_confidence_high_band_floor=opt.gabor_confidence_high_band_floor if opt is not None else 0.0,
                        gabor_frequency_min_bands=opt.gabor_frequency_min_bands if opt is not None else 1,
                        gabor_confidence_band_gate=opt.gabor_confidence_band_gate if opt is not None else False,
                        gabor_confidence_band_alpha_start=opt.gabor_confidence_band_alpha_start if opt is not None else 0.75,
                        gabor_confidence_band_alpha_end=opt.gabor_confidence_band_alpha_end if opt is not None else 1.75,
                        gabor_freq_band_decoupling=opt.gabor_freq_band_decoupling if opt is not None else False,
                        gabor_progressive_bands=opt.gabor_progressive_bands if opt is not None else None,
                        gabor_structure_bands=opt.gabor_structure_bands if opt is not None else None,
                    )
                    image = torch.clamp(render_pkg["render"], 0.0, 1.0)
                    gt_image = torch.clamp(viewpoint.original_image.to("cuda"), 0.0, 1.0)
                    if tb_writer and (idx < 5):
                        from utils.general_utils import colormap
                        depth = render_pkg["surf_depth"]
                        norm = depth.max()
                        depth = depth / norm
                        depth = colormap(depth.cpu().numpy()[0], cmap='turbo')
                        tb_writer.add_images(config['name'] + "_view_{}/depth".format(viewpoint.image_name), depth[None], global_step=iteration)
                        tb_writer.add_images(config['name'] + "_view_{}/render".format(viewpoint.image_name), image[None], global_step=iteration)

                        try:
                            rend_alpha = render_pkg['rend_alpha']
                            rend_normal = render_pkg["rend_normal"] * 0.5 + 0.5
                            surf_normal = render_pkg["surf_normal"] * 0.5 + 0.5
                            tb_writer.add_images(config['name'] + "_view_{}/rend_normal".format(viewpoint.image_name), rend_normal[None], global_step=iteration)
                            tb_writer.add_images(config['name'] + "_view_{}/surf_normal".format(viewpoint.image_name), surf_normal[None], global_step=iteration)
                            tb_writer.add_images(config['name'] + "_view_{}/rend_alpha".format(viewpoint.image_name), rend_alpha[None], global_step=iteration)

                            rend_dist = render_pkg["rend_dist"]
                            rend_dist = colormap(rend_dist.cpu().numpy()[0])
                            tb_writer.add_images(config['name'] + "_view_{}/rend_dist".format(viewpoint.image_name), rend_dist[None], global_step=iteration)
                        except:
                            pass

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

        torch.cuda.empty_cache()

if __name__ == "__main__":
    # Set up command line argument parser
    parser = ArgumentParser(description="Training script parameters")
    lp = ModelParams(parser)
    op = OptimizationParams(parser)
    pp = PipelineParams(parser)
    parser.add_argument('--ip', type=str, default="127.0.0.1")
    parser.add_argument('--port', type=int, default=6009)
    parser.add_argument('--detect_anomaly', action='store_true', default=False)
    parser.add_argument("--test_iterations", nargs="+", type=int, default=[7_000, 30_000])
    parser.add_argument("--save_iterations", nargs="+", type=int, default=[7_000, 30_000])
    parser.add_argument("--quiet", action="store_true")
    parser.add_argument("--checkpoint_iterations", nargs="+", type=int, default=[])
    parser.add_argument("--start_checkpoint", type=str, default = None)
    from arguments import training_resolution
    parser.set_defaults(resolution=None)
    args = parser.parse_args(sys.argv[1:])
    args.resolution = training_resolution(args.resolution, args.start_checkpoint, lp._resolution)
    dataset_args = lp.extract(args)
    opt_args = op.extract(args)
    pipe_args = pp.extract(args)
    validate_total_loss_regularizer_configuration(opt_args)
    validate_w06_subject_densify_configuration(dataset_args, opt_args)
    validate_d25_configuration(dataset_args, opt_args)
    args.save_iterations.append(args.iterations)

    print("Optimizing " + args.model_path)

    if args.lambda_d19_boundary_point_pull > 0 and not args.d19_skip_sign_validation:
        sign_stats = validate_boundary_row_shift_sign_convention(
            max_shift_pixels=args.d18_boundary_max_shift_pixels,
            shift_temperature=args.d18_boundary_shift_temperature,
        )
        print("D19 boundary sign validation passed: " + ", ".join(
            f"{key}={value.item():.3f}" for key, value in sign_stats.items()
        ))

    # Initialize system state (RNG)
    safe_state(args.quiet)

    # Start GUI server, configure and run training
    network_gui.init(args.ip, args.port)
    torch.autograd.set_detect_anomaly(args.detect_anomaly)
    training(dataset_args, opt_args, pipe_args, args.test_iterations, args.save_iterations, args.checkpoint_iterations, args.start_checkpoint)

    # All done
    print("\nTraining complete.")
