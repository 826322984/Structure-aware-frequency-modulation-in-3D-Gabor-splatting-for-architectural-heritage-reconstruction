"""Penalize high-frequency energy in selected high-error regions."""

import torch
import torch.nn.functional as F
import numpy as np


def d22_higherr_region_hf_suppression(
    render_rgb,
    gt_rgb,
    viewspace_point_tensor,
    visibility_filter,
    gabor_model,
    camera,
    image_name,
    crop_specs,
    error_percentile=95,
    min_points=8,
    loss_mode="mean",
    frequency_threshold=0.9,
    targeting_mode="exact",
    debug=False
):
    """
    Penalize high-frequency components in regions of high residual error.

    Args:
        render_rgb: (3, H, W) rendered image tensor
        gt_rgb: (3, H, W) ground truth image tensor
        viewspace_point_tensor: (N, 3) viewspace point positions with grad
        visibility_filter: (N,) bool tensor
        gabor_model: GaborModel instance
        camera: Camera instance
        image_name: str, current image name (for crop matching)
        crop_specs: list of dict with keys: id, image, box_xyxy
        error_percentile: float, percentile threshold for high-error region
        min_points: int, minimum projected points to activate loss
        loss_mode: "mean" keeps the original D22 behavior; "hinge" only
            penalizes frequencies above frequency_threshold.
        frequency_threshold: hinge threshold used when loss_mode="hinge"
        targeting_mode: "exact" only applies crops whose image stem matches
            image_name; "global_bbox" applies each selected crop bbox to every
            image.
        debug: print per-crop skip/success reasons.

    Returns:
        loss: scalar tensor
        stats: dict with d22hf_*, d22crop_*, d22px_*, d22pts_*, d22eng_*
    """
    device = render_rgb.device
    dtype = render_rgb.dtype

    stats = {
        "d22hf": torch.zeros((), device=device, dtype=dtype),
        "d22crop": torch.zeros((), device=device, dtype=dtype),
        "d22px": torch.zeros((), device=device, dtype=dtype),
        "d22pts": torch.zeros((), device=device, dtype=dtype),
        "d22eng": torch.zeros((), device=device, dtype=dtype),
        "d22frac": torch.zeros((), device=device, dtype=dtype),
        "d22tail": torch.zeros((), device=device, dtype=dtype),
        "d22tailfrac": torch.zeros((), device=device, dtype=dtype),
        "d22cand": torch.zeros((), device=device, dtype=dtype),
        "d22croppts": torch.zeros((), device=device, dtype=dtype),
    }

    if len(crop_specs) == 0:
        return torch.zeros((), device=device, dtype=dtype), stats

    mae = torch.abs(render_rgb - gt_rgb).mean(dim=0)  # (H, W)

    loss_total = torch.zeros((), device=device, dtype=dtype)
    total_crops = 0
    total_pixels = 0
    total_points = 0
    total_energy = 0.0
    total_tail_points = 0
    total_candidate_crops = 0
    total_crop_points = 0

    if targeting_mode not in ("exact", "global_bbox"):
        raise ValueError(f"Unsupported D22 high-error HF targeting_mode: {targeting_mode}")

    visible_xyz = gabor_model.get_xyz[visibility_filter]
    visible_frequency = gabor_model.get_frequency_lengths[visibility_filter]

    # Use frequency magnitude as the local penalty.
    visible_highenergy = visible_frequency

    for crop_spec in crop_specs:
        # Check crop image matching
        crop_image = crop_spec.get("image", "")
        crop_id = crop_spec.get("id", "unknown")

        # Match image name (handle .png/.jpg extensions)
        image_stem = image_name.replace(".png", "").replace(".jpg", "")
        crop_stem = crop_image.replace(".png", "").replace(".jpg", "")

        if targeting_mode == "exact" and crop_stem != image_stem:
            continue  # Skip non-matching crops silently

        total_candidate_crops += 1
        if debug:
            print(f"[D22 DEBUG] image={image_name}, crop={crop_id}, matched=True, targeting_mode={targeting_mode}")

        box = crop_spec["box_xyxy"]
        x0, y0, x1, y1 = int(box[0]), int(box[1]), int(box[2]), int(box[3])

        H, W = mae.shape
        x0 = max(0, min(x0, W))
        x1 = max(0, min(x1, W))
        y0 = max(0, min(y0, H))
        y1 = max(0, min(y1, H))

        if x1 <= x0 or y1 <= y0:
            if debug:
                print(f"[D22 DEBUG] image={image_name}, crop={crop_id}, reason=invalid_box")
            continue

        crop_mae = mae[y0:y1, x0:x1]

        if crop_mae.numel() == 0:
            if debug:
                print(f"[D22 DEBUG] image={image_name}, crop={crop_id}, reason=empty_crop")
            continue

        error_threshold = torch.quantile(crop_mae.flatten(), error_percentile / 100.0)
        higherr_mask = (crop_mae > error_threshold)  # (crop_h, crop_w)

        higherr_pixels = higherr_mask.sum().item()
        if higherr_pixels == 0:
            if debug:
                print(f"[D22 DEBUG] image={image_name}, crop={crop_id}, reason=no_higherr_pixels, threshold={error_threshold:.4f}")
            continue


        projected_2d = _project_points_to_pixel(visible_xyz, camera)  # (N_vis, 2)

        in_crop_x = (projected_2d[:, 0] >= x0) & (projected_2d[:, 0] < x1)
        in_crop_y = (projected_2d[:, 1] >= y0) & (projected_2d[:, 1] < y1)
        in_crop_mask = in_crop_x & in_crop_y  # (N_vis,)

        crop_points_count = in_crop_mask.sum().item()

        total_crop_points += crop_points_count

        if crop_points_count < min_points:
            if debug:
                print(f"[D22 DEBUG] image={image_name}, crop={crop_id}, reason=insufficient_crop_points, count={crop_points_count}, min={min_points}")
            continue

        crop_projected_x = (projected_2d[in_crop_mask, 0] - x0).long()
        crop_projected_y = (projected_2d[in_crop_mask, 1] - y0).long()

        crop_h, crop_w = higherr_mask.shape
        crop_projected_x = torch.clamp(crop_projected_x, 0, crop_w - 1)
        crop_projected_y = torch.clamp(crop_projected_y, 0, crop_h - 1)

        in_higherr = higherr_mask[crop_projected_y, crop_projected_x]  # (N_crop,)
        higherr_points_count = in_higherr.sum().item()

        if higherr_points_count < min_points:
            if debug:
                print(f"[D22 DEBUG] image={image_name}, crop={crop_id}, reason=insufficient_higherr_points, count={higherr_points_count}, min={min_points}, higherr_pixels={higherr_pixels}")
            continue

        # SUCCESS: Matched!
        if debug:
            print(f"[D22 DEBUG] image={image_name}, crop={crop_id}, SUCCESS: higherr_pts={higherr_points_count}, higherr_px={higherr_pixels}")

        crop_highenergy = visible_highenergy[in_crop_mask]  # (N_crop,)
        higherr_highenergy = crop_highenergy[in_higherr]  # (N_higherr,)

        # Loss: original D22 penalizes the mean frequency of all selected
        # high-error points.  The selective hinge mode only pulls down the
        # extreme high-frequency tail and leaves already-moderate frequencies
        # untouched, avoiding the over-smoothing/global-metric regression seen
        # in D22_lambda01.
        if loss_mode == "mean":
            crop_loss = higherr_highenergy.mean()
            tail_points_count = higherr_points_count
        elif loss_mode == "hinge":
            higherr_excess = torch.relu(higherr_highenergy - frequency_threshold)
            tail_mask = higherr_excess > 0
            tail_points_count = tail_mask.sum().item()
            if tail_points_count < min_points:
                if debug:
                    print(f"[D22 DEBUG] image={image_name}, crop={crop_id}, reason=insufficient_hinge_tail_points, count={tail_points_count}, min={min_points}, threshold={frequency_threshold:.4f}")
                continue
            crop_loss = higherr_excess[tail_mask].mean()
        else:
            raise ValueError(f"Unsupported D22 high-error HF loss_mode: {loss_mode}")
        loss_total = loss_total + crop_loss

        # Stats
        total_crops += 1
        total_pixels += higherr_pixels
        total_points += higherr_points_count
        total_energy += higherr_highenergy.mean().item()
        total_tail_points += tail_points_count

    if total_crops > 0:
        loss_total = loss_total / total_crops
        stats["d22hf"] = loss_total.detach()
        stats["d22crop"] = torch.tensor(total_crops, device=device, dtype=dtype)
        stats["d22px"] = torch.tensor(total_pixels / max(total_crops, 1), device=device, dtype=dtype)
        stats["d22pts"] = torch.tensor(total_points / max(total_crops, 1), device=device, dtype=dtype)
        stats["d22eng"] = torch.tensor(total_energy / max(total_crops, 1), device=device, dtype=dtype)
        if total_pixels > 0:
            stats["d22frac"] = torch.tensor(total_points / max(total_pixels, 1), device=device, dtype=dtype)
        stats["d22tail"] = torch.tensor(total_tail_points / max(total_crops, 1), device=device, dtype=dtype)
        stats["d22tailfrac"] = torch.tensor(total_tail_points / max(total_points, 1), device=device, dtype=dtype)
    stats["d22cand"] = torch.tensor(total_candidate_crops, device=device, dtype=dtype)
    stats["d22croppts"] = torch.tensor(total_crop_points / max(total_candidate_crops, 1), device=device, dtype=dtype)

    return loss_total, stats


def _project_points_to_pixel(xyz, camera):
    """
    Project world points to pixel coordinates.

    Args:
        xyz: (N, 3) world space points
        camera: Camera instance with world_view_transform, full_proj_transform, image_width, image_height

    Returns:
        pixel_coords: (N, 2) tensor, (x, y) in pixel space
    """
    # xyz: (N, 3)
    ones = torch.ones((xyz.shape[0], 1), device=xyz.device, dtype=xyz.dtype)
    xyz_h = torch.cat([xyz, ones], dim=1)  # (N, 4)

    # Camera and renderer code use the row-vector
    # convention: points_h @ full_proj_transform.  Do not transpose here;
    # transposing projects points to incorrect pixel coordinates and can make
    # valid crop regions report zero projected points.
    full_proj = camera.full_proj_transform  # (4, 4)
    ndc_h = xyz_h @ full_proj  # (N, 4)

    ndc = ndc_h[:, :3] / (ndc_h[:, 3:4] + 1e-7)  # (N, 3)

    # NDC [-1, 1] -> pixel [0, W/H]
    pixel_x = (ndc[:, 0] + 1.0) * 0.5 * camera.image_width
    pixel_y = (ndc[:, 1] + 1.0) * 0.5 * camera.image_height

    pixel_coords = torch.stack([pixel_x, pixel_y], dim=1)  # (N, 2)

    return pixel_coords
