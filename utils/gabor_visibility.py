"""Visibility supervision on existing registered depths, using native raster hits."""
import json
import math

from utils.gabor_reprojection import support
import numpy as np
import torch


class DepthVisibility:
    """Negative log probability of traversing the foreground and hitting the depth band.

    The two depth groups are formed by intersection depth, independent of the
    rasterizer's center sort. Depth and hit membership are held fixed. Optional
    tangent derivatives use the current row, including newly created points.
    Rays without a receiver yield no update.
    """

    def __init__(self, logits, seen_in_front=None, *, log_scales=None):
        self.logits = logits
        self.log_scales = log_scales
        self.conflict = None
        self.seen_in_front = seen_in_front
        self.terms = []
        self.count = []

    @torch.enable_grad()
    def add(self, rows, z, alpha, reference, discrepancy, *, local=None, plane=None, bounds=None):
        valid = (alpha > 0) & (reference > 0) & (discrepancy[:, None] <= .002)
        band = valid & support(z, reference, bounds)
        usable = band.any(1)
        front = valid & (z < .98 * reference)
        if self.seen_in_front is not None:
            self.seen_in_front.index_fill_(0, rows[front & usable[:, None]], True)
        ray, col = torch.where((front | band) & usable[:, None])
        a = alpha[ray, col].detach()
        opacity = self.logits[rows[ray, col], 0].sigmoid()
        # Recover the fixed Gaussian factor from the native hit. Saturated
        # contributions are constant over the locally clamped branch.
        adjusted = a * (opacity / opacity.detach().clamp_min(1.e-12))
        if self.log_scales is not None:
            # Changing the axis length rescales the normalized coordinate,
            # not the plane intersection. The screen floor has no scale slope.
            axes = self.log_scales[rows[ray, col]]
            coord = torch.where(plane[ray, col, None], local[ray, col], 0.).detach()
            dr2 = coord.square() * torch.expm1(-2. * (axes-axes.detach()))
            adjusted = adjusted * torch.exp(-.5 * dr2.sum(1))
        tau = -torch.log1p(-torch.where(a < .99, adjusted, a))
        if self.conflict is not None:
            # Preserve forward probability and all foreground penalties. On a
            # conflicting footprint, don't reward extra opacity or area when
            # a safe receiver exists or the measured band is already covered.
            in_band = band[ray, col]
            risk = self.conflict[rows[ray, col]]
            with torch.no_grad():
                thickness = tau.new_zeros(len(rows)).index_add_(0, ray, tau * in_band)
                safe = tau.new_zeros(len(rows)).index_add_(0, ray, tau * (in_band & ~risk))
                protected = (safe >= math.log(2.)) | (thickness >= -math.log(.2))
            tau = torch.where(in_band & risk & protected[ray], tau.detach(), tau)
        slot = ray * 2 + band[ray, col].long()
        depth = tau.new_zeros(len(rows)*2).index_add_(0, slot, tau).view(-1, 2)
        hit = -torch.expm1(-depth[:, 1])
        self.terms.append((depth[:, 0] - hit.clamp_min(1.e-8).log())[usable].sum())
        self.count.append(usable.sum())

    @torch.enable_grad()
    def loss(self):
        if not self.terms:
            return self.logits.sum() * 0.
        return torch.stack(self.terms).sum() / torch.stack(self.count).sum().clamp_min(1)


def initial_change(increase, decrease, up_views, down_views, seen_in_front):
    # One bounded step on the aggregated per-view derivatives. A direction
    # must be supported independently by at least two cameras.
    direction = (increase-decrease) / (increase+decrease).clamp_min(1.e-12)
    corroborated = torch.where(direction > 0, up_views, down_views) >= 2
    safe = (direction <= 0) | ~seen_in_front
    return torch.where(corroborated & safe, direction * math.log(2.), 0.)


def coverage_risk(before, after):
    from utils.gabor_surface_scale import GLOBAL_LOSS, VIEW_LOSS
    loss = (before - after).clamp_min(0.)
    # If the scene budget fails, address above-budget views first.
    return (loss > VIEW_LOSS) | ((loss.mean() > GLOBAL_LOSS) & (loss > GLOBAL_LOSS))


@torch.no_grad()
def _backoff(logits, base, proposal, cams, coverage, draw):
    """Use actual newly uncovered pixels to identify the opacity changes at risk."""
    from utils.gabor_track_scale import _ray_hits

    affected = torch.zeros_like(proposal, dtype=torch.bool)
    for i in coverage.nonzero().flatten().tolist():
        cam = cams[i]
        lost = draw(cam)['rend_alpha'][0] < .5
        logits.copy_(base)
        with torch.enable_grad():
            frame = draw(cam)
        lost &= frame['rend_alpha'][0] >= .5
        xy = lost.nonzero().flip(1)
        xy = xy[::max(1, math.ceil(len(xy) / 2048))]
        for _, rows, _, _, _, _, _, alpha in _ray_hits(frame, cam, xy, len(base)):
            affected.index_fill_(0, rows[alpha > 0], True)
        del frame
        logits.copy_(base + proposal)
    return affected & (proposal < 0)


@torch.no_grad()
def initialize_visibility(model, cameras, tracker):
    from types import SimpleNamespace
    from gabor_renderer import render
    from utils.gabor_surface_scale import _within_budget
    from utils.gabor_track_scale import _score

    pipe = SimpleNamespace(compute_cov3D_python=False, convert_SHs_python=False, depth_ratio=0.)
    bg = model.get_xyz.new_zeros(3)
    cams = sorted(cameras, key=lambda c: c.image_name)
    logits = model._opacity
    base = logits.detach().clone()
    increase, decrease = torch.zeros_like(base), torch.zeros_like(base)
    up_views = torch.zeros_like(base, dtype=torch.int32)
    down_views = torch.zeros_like(up_views)
    seen_in_front = torch.zeros_like(base, dtype=torch.bool)
    used = logits.new_zeros((), dtype=torch.long)
    for cam in cams:
        xy, ref = tracker.rays[cam.image_name]
        with torch.enable_grad():
            frame = render(cam, model, pipe, bg)
        evidence = DepthVisibility(logits, seen_in_front)
        _score(frame, cam, xy, ref, len(base), visibility=evidence, visibility_only=True)
        grad, = torch.autograd.grad(evidence.loss(), logits)
        increase += (-grad).clamp_min(0)
        decrease += grad.clamp_min(0)
        up_views += grad < 0
        down_views += grad > 0
        if evidence.count:
            used += torch.stack(evidence.count).sum()
        del frame, evidence
    proposal = initial_change(increase, decrease, up_views, down_views, seen_in_front)
    with np.load(tracker.out/'surface_scale.npz') as record:
        before = torch.as_tensor(record['original_coverage'], device=logits.device)
        scaled = torch.as_tensor(record['seed_coverage'], device=logits.device)
    def draw(cam):
        return render(cam, model, pipe, bg)

    attempts = []
    original = proposal.clone()
    for attempt in range(7):
        logits.copy_(base + proposal)
        after = torch.stack([(draw(c)['rend_alpha'] >= .5).float().mean() for c in cams])
        risk = coverage_risk(before, after)
        attempts.append(dict(at_risk=int(risk.sum()), max_loss=float((before-after).max()),
                             mean_loss=float((before-after).clamp_min(0).mean())))
        if _within_budget(before, after):
            break
        if attempt == 6:
            continue
        affected = _backoff(logits, base, proposal, cams, risk, draw)
        attempts[-1]['affected'] = int(affected.sum())
        proposal[affected] *= .5 if attempt < 5 else 0.
    else:
        logits.copy_(base)
        after = scaled
    assert torch.isfinite(logits).all()
    np.savez(tracker.out/'visibility.npz', logits=logits.cpu().numpy(),
             increase=increase.cpu().numpy(), decrease=decrease.cpu().numpy(),
             up_views=up_views.cpu().numpy(), down_views=down_views.cpu().numpy(),
             seen_in_front=seen_in_front.cpu().numpy(), proposal=original.cpu().numpy(),
             coverage=after.cpu().numpy())
    info = dict(rays=int(used), increased=int((logits>base).sum()), decreased=int((logits<base).sum()),
                attempts=attempts, coverage=float(after.mean()),
                max_view_loss=float((before-after).max()))
    (tracker.out/'visibility.json').write_text(json.dumps(info,indent=1))
    print('Visibility initialization', info, flush=True)
