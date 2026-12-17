"""Bound large XYZ innovations without lowering Adam's estimate of their variance."""

import math

import torch


@torch.no_grad()
def limit_xyz_innovation(model, multiple, previous_steps):
    """Immediately before the standard dense Adam step, after topology is fixed.

    For unregistered rows only, bound ||g|| by multiple * historical RMS(||g||).
    One scalar per vector preserves the 3D direction. Adam should still see raw
    squared gradients, otherwise occasionally visible rows can self-suppress.
    Pre-add (1-beta2)/beta2 * (g^2 - clipped^2) to v so the ordinary Adam
    second moment recurrence exactly recovers its original value.
    """
    if not multiple or not previous_steps:
        return
    if not math.isfinite(multiple) or multiple < 0:
        raise ValueError("Expected a finite nonnegative RMS multiplier")
    xyz = model._xyz
    if xyz.grad is None:
        return
    group = next(g for g in model.optimizer.param_groups if g["name"] == "xyz")
    if group["weight_decay"] or group["amsgrad"] or not 0 < group["betas"][1] < 1:
        raise ValueError("Position innovation control requires standard Adam")
    state = model.optimizer.state.get(xyz)
    if not state:
        return
    beta = group["betas"][1]
    v = state["exp_avg_sq"]
    raw = xyz.grad
    history = v.sum(dim=1)
    cap2 = history * (multiple**2 / (1 - beta**previous_steps))
    norm2 = raw.square().sum(dim=1)
    scale2 = torch.where(
        (model.track_ids.reshape(-1) < 0) & (history > 0) & (norm2 > cap2),
        cap2 / norm2.clamp_min(torch.finfo(raw.dtype).tiny),
        1.0,
    ).unsqueeze(1)
    v.addcmul_(raw, raw * (1.0 - scale2), value=(1.0 - beta) / beta)
    raw.mul_(scale2.sqrt())
