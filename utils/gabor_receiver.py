"""Initial opacity fit for weak, multiview-supported measured surfaces."""
import json
import math
from types import SimpleNamespace

from utils.gabor_reprojection import support
import numpy as np
import torch


def shared_clone_logits(logits):
    """Two identical footprints preserve center transmittance, before clipping."""
    softplus = torch.nn.functional.softplus
    return logits - softplus(0.5 * softplus(logits))


def budget_clone_logits(logits, min_opacity):
    """Transfer the smallest viable opacity to a new point, keeping p+c <= a.

    For every footprint weight g, the combined alpha is a*g - p*c*g*g.
    Minimizing c (up to the culling floor) minimizes the center deficit.
    """
    floor = max(1. / 255., float(min_opacity))
    eps = torch.finfo(logits.dtype).eps
    child = torch.full_like(logits, min(floor + eps, 1. - eps)).logit()
    parent = (logits.sigmoid() - child.sigmoid()).clamp_min(eps).logit()
    eligible = (parent.sigmoid() >= floor) & (child.sigmoid() >= floor)
    return parent, child, eligible.flatten()


def receiver_step(opacity, row, ray, kernel, count, eligible, *, target=.8):
    """Fit a positive logit increment to the remaining optical thickness per ray."""
    o = opacity[row]
    a = kernel * o
    tau = opacity.new_zeros(count).index_add_(0, ray, -torch.log1p(-a))
    gap = (-math.log1p(-target)-tau).clamp_min(0.)
    slope = a * (1-o) / (1-a) * eligible[row]
    denom = opacity.new_zeros(count).index_add_(0, ray, slope).clamp_min(1.e-6)
    inc = (gap / denom).clamp_max(1.)
    # A row can also appear on well-covered rays. Average with these zero bids.
    weighted = torch.zeros_like(opacity).index_add_(0, row, slope * inc[ray])
    weight = torch.zeros_like(opacity).index_add_(0, row, slope)
    return weighted / weight.clamp_min(1.e-6)


@torch.no_grad()
def initialize_receivers(model, cameras, tracker):
    from gabor_renderer import render
    from utils.gabor_track_scale import _ray_hits

    cams = sorted(cameras, key=lambda c:c.image_name)
    pipe = SimpleNamespace(compute_cov3D_python=False, convert_SHs_python=False, depth_ratio=0.)
    bg = model.get_xyz.new_zeros(3)
    logits = model._opacity[:,0]
    start = logits.clone()
    op = start.sigmoid()
    seen = torch.zeros_like(op, dtype=torch.int32)
    conflict = torch.zeros_like(op, dtype=torch.bool)
    parts = []
    cursor = 0
    for cam in cams:
        xy, depth = tracker.rays[cam.image_name]
        with torch.enable_grad():
            frame = render(cam, model, pipe, bg)
        bounds = tracker.bounds.get(cam.image_name)
        supported = torch.zeros_like(conflict)
        for sl, rows, valid, local, r2, _, z, alpha in _ray_hits(frame, cam, xy, len(op)):
            ref = depth[sl, None]
            # Raising opacity can bring a previously subthreshold tail into view.
            kernel = (-.5 * local.square().sum(2).minimum(r2)).exp()
            front = valid & (z >= .2) & (z < .98*ref) & (kernel*.8 >= 1/255)
            conflict.index_fill_(0, rows[front], True)
            trans = (1-alpha).cumprod(1)
            mass = alpha * torch.cat((torch.ones_like(trans[:, :1]), trans[:, :-1]), 1) * (trans>=1.e-4)
            x,y = xy[sl].T
            ok = (mass.sum(1)-frame['rend_alpha'][0,y,x]).abs()<=.002
            band = support(z, ref, None if bounds is None else bounds[sl])
            i,j = torch.where((alpha>0) & band & ok[:,None])
            ids = rows[i,j]
            supported.index_fill_(0, ids, True)
            parts.append((ids, i+cursor+sl.start, kernel[i,j]))
        cursor += len(xy)
        seen += supported
        del frame
    if not parts:
        raise ValueError('No registered hits for receiver fit')
    row,ray,kernel = (torch.cat(x) for x in zip(*parts))
    eligible = (seen>=2) & ~conflict
    if getattr(tracker, 'guard', None) is not None:
        tracker.guard.seed(conflict)
    # No change to position, extent or orientation. Only raise opacity where
    # registered depth support is weak and the row does not cross other tracks.
    for _ in range(5):
        delta = receiver_step(logits.sigmoid(), row, ray, kernel, cursor, eligible)
        logits.add_(torch.minimum(delta, (math.log(4.)-logits).clamp_min(0)))
    groups = getattr(tracker, "shared_groups", None)
    if groups is not None:
        from utils.gabor_shared_support import joint_logits
        adjusted, ratio = joint_logits(start, logits, groups, row, ray, kernel, eligible)
        np.savez(tracker.out / "shared_proposal.npz", logits=logits.cpu().numpy(),
                 ratio=ratio.cpu().numpy())
        logits.copy_(adjusted)
    if not torch.isfinite(logits).all() or (logits[~eligible]!=start[~eligible]).any():
        raise RuntimeError('Invalid opacity update')
    info = dict(registered_rays=cursor, eligible=int(eligible.sum()), changed=int((logits>start).sum()),
                conflict=int(conflict.sum()), target=.8)
    np.savez(tracker.out/'receiver.npz', logits=model._opacity.cpu().numpy(),
             seen=seen.cpu().numpy(), conflict=conflict.cpu().numpy())
    (tracker.out/'receiver.json').write_text(json.dumps(info,indent=1))
    print('Receiver fit',info,flush=True)
