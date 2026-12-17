"""D23: sky/roof color-pollution suppression loss.

D22 showed that suppressing Gabor frequency tails alone does not remove the
visible sky pollution.  D23 directly targets crop-local color/brightness
failure modes in roof/sky regions: excessive green chroma, darkening, blue
channel deficit, and chroma mismatch relative to the ground truth.
"""

import torch


def d23_sky_pollution_loss(
    render_rgb,
    gt_rgb,
    image_name,
    crop_specs,
    targeting_mode="exact",
    green_margin=0.03,
    dark_margin=0.03,
    blue_margin=0.03,
    chroma_eps=0.05,
    green_weight=1.0,
    dark_weight=0.5,
    blue_weight=0.5,
    chroma_weight=0.25,
    min_pixels=16,
    debug=False,
):
    """Penalize sky color pollution inside selected crop regions.

    Args:
        render_rgb: rendered image tensor, shape (3, H, W), range [0, 1].
        gt_rgb: ground-truth image tensor, shape (3, H, W), range [0, 1].
        image_name: current camera image name.
        crop_specs: list of crop dicts with id/image/box_xyxy.
        targeting_mode: "exact" matches crop.image to image_name;
            "global_bbox" applies selected crop bboxes to every image.
        *_margin: dead-zone margins for pollution penalties.
        *_weight: component weights in the final crop loss.
        min_pixels: minimum pollution pixels required for chroma component.
        debug: print per-crop skip/success diagnostics.

    Returns:
        loss: scalar tensor.
        stats: dict of scalar tensors prefixed with d23*.
    """
    device = render_rgb.device
    dtype = render_rgb.dtype

    stats = {
        "d23loss": torch.zeros((), device=device, dtype=dtype),
        "d23crop": torch.zeros((), device=device, dtype=dtype),
        "d23px": torch.zeros((), device=device, dtype=dtype),
        "d23pollutefrac": torch.zeros((), device=device, dtype=dtype),
        "d23green": torch.zeros((), device=device, dtype=dtype),
        "d23dark": torch.zeros((), device=device, dtype=dtype),
        "d23blue": torch.zeros((), device=device, dtype=dtype),
        "d23chroma": torch.zeros((), device=device, dtype=dtype),
        "d23cand": torch.zeros((), device=device, dtype=dtype),
    }

    if not crop_specs:
        return torch.zeros((), device=device, dtype=dtype), stats
    if targeting_mode not in ("exact", "global_bbox"):
        raise ValueError(f"Unsupported D23 sky pollution targeting_mode: {targeting_mode}")

    image_stem = image_name.replace(".png", "").replace(".jpg", "")
    _, height, width = render_rgb.shape

    total_loss = torch.zeros((), device=device, dtype=dtype)
    total_crops = 0
    total_pixels = 0
    total_pollute_frac = 0.0
    total_green = 0.0
    total_dark = 0.0
    total_blue = 0.0
    total_chroma = 0.0
    total_candidates = 0

    for crop_spec in crop_specs:
        crop_id = crop_spec.get("id", "unknown")
        crop_image = crop_spec.get("image", "")
        crop_stem = crop_image.replace(".png", "").replace(".jpg", "")
        if targeting_mode == "exact" and crop_stem != image_stem:
            continue

        total_candidates += 1
        x0, y0, x1, y1 = [int(v) for v in crop_spec["box_xyxy"]]
        x0 = max(0, min(x0, width))
        x1 = max(0, min(x1, width))
        y0 = max(0, min(y0, height))
        y1 = max(0, min(y1, height))
        if x1 <= x0 or y1 <= y0:
            if debug:
                print(f"[D23 DEBUG] image={image_name}, crop={crop_id}, reason=invalid_box")
            continue

        render_crop = render_rgb[:, y0:y1, x0:x1]
        gt_crop = gt_rgb[:, y0:y1, x0:x1]
        num_pixels = render_crop.shape[1] * render_crop.shape[2]
        if num_pixels <= 0:
            continue

        r_r, r_g, r_b = render_crop[0], render_crop[1], render_crop[2]
        g_r, g_g, g_b = gt_crop[0], gt_crop[1], gt_crop[2]

        render_green_excess = torch.relu(r_g - torch.maximum(r_r, r_b) - float(green_margin))
        gt_green_excess = torch.relu(g_g - torch.maximum(g_r, g_b) - float(green_margin))
        green_penalty = torch.relu(render_green_excess - gt_green_excess)

        render_luma = 0.2126 * r_r + 0.7152 * r_g + 0.0722 * r_b
        gt_luma = 0.2126 * g_r + 0.7152 * g_g + 0.0722 * g_b
        dark_penalty = torch.relu(gt_luma - render_luma - float(dark_margin))

        blue_penalty = torch.relu(g_b - r_b - float(blue_margin))

        render_sum = render_crop.sum(dim=0, keepdim=True)
        gt_sum = gt_crop.sum(dim=0, keepdim=True)
        chroma_valid = (render_sum[0] > float(chroma_eps)) & (gt_sum[0] > float(chroma_eps))
        render_chroma = render_crop / render_sum.clamp_min(1e-6)
        gt_chroma = gt_crop / gt_sum.clamp_min(1e-6)
        chroma_abs = torch.abs(render_chroma - gt_chroma).mean(dim=0)

        pollution_mask = (green_penalty > 0) | (dark_penalty > 0) | (blue_penalty > 0)
        chroma_mask = pollution_mask & chroma_valid
        if chroma_mask.sum().item() >= int(min_pixels):
            chroma_loss = chroma_abs[chroma_mask].mean()
        else:
            chroma_loss = torch.zeros((), device=device, dtype=dtype)

        green_loss = green_penalty.mean()
        dark_loss = dark_penalty.mean()
        blue_loss = blue_penalty.mean()
        crop_loss = (
            float(green_weight) * green_loss
            + float(dark_weight) * dark_loss
            + float(blue_weight) * blue_loss
            + float(chroma_weight) * chroma_loss
        )

        if crop_loss.item() <= 0:
            if debug:
                print(f"[D23 DEBUG] image={image_name}, crop={crop_id}, reason=zero_loss")
            continue

        total_loss = total_loss + crop_loss
        total_crops += 1
        total_pixels += num_pixels
        total_pollute_frac += pollution_mask.to(dtype=dtype).mean().item()
        total_green += green_loss.item()
        total_dark += dark_loss.item()
        total_blue += blue_loss.item()
        total_chroma += chroma_loss.item()
        if debug:
            print(
                f"[D23 DEBUG] image={image_name}, crop={crop_id}, SUCCESS: "
                f"loss={crop_loss.item():.6f}, green={green_loss.item():.6f}, "
                f"dark={dark_loss.item():.6f}, blue={blue_loss.item():.6f}, "
                f"chroma={chroma_loss.item():.6f}"
            )

    stats["d23cand"] = torch.tensor(total_candidates, device=device, dtype=dtype)
    if total_crops > 0:
        total_loss = total_loss / total_crops
        stats["d23loss"] = total_loss.detach()
        stats["d23crop"] = torch.tensor(total_crops, device=device, dtype=dtype)
        stats["d23px"] = torch.tensor(total_pixels / max(total_crops, 1), device=device, dtype=dtype)
        stats["d23pollutefrac"] = torch.tensor(total_pollute_frac / total_crops, device=device, dtype=dtype)
        stats["d23green"] = torch.tensor(total_green / total_crops, device=device, dtype=dtype)
        stats["d23dark"] = torch.tensor(total_dark / total_crops, device=device, dtype=dtype)
        stats["d23blue"] = torch.tensor(total_blue / total_crops, device=device, dtype=dtype)
        stats["d23chroma"] = torch.tensor(total_chroma / total_crops, device=device, dtype=dtype)

    return total_loss, stats
