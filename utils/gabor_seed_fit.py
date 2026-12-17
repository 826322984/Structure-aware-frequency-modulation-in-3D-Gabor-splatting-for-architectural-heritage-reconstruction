"""Fit the extent of the original COLMAP seeds before the first image update."""
import json
import math
import numpy as np
import torch

from utils.gabor_surface_scale import _grid, _within_budget
from utils.gabor_track_scale import _ray_hits
from utils.gabor_reprojection import support


def collect(frame, cam, xy, z, grid, n, bounds=None):
    """Cache native intersections at fixed position/orientation, without RGB."""
    pixels = torch.cat((xy, grid.long()))
    ref = torch.cat((z, z.new_zeros(len(grid))))
    if bounds is not None:
        bounds = torch.cat((bounds, bounds.new_zeros(len(grid),2)))
    pieces = []
    for sl, rows, _, local, screen, _, depth, alpha in _ray_hits(frame, cam, pixels, n):
        tr = (1 - alpha).cumprod(1)
        mass = alpha * torch.cat((torch.ones_like(tr[:, :1]), tr[:, :-1]), 1) * (tr >= 1e-4)
        x, y = pixels[sl].T
        match = (mass.sum(1) - frame['rend_alpha'][0, y, x]).abs() <= .002
        target = ref[sl, None]
        front = depth < .98 * target
        band = (~front) & support(depth, target, None if bounds is None else bounds[sl]) & (alpha > 0)
        keep = (target == 0) | ((front | band) & band.any(1)[:, None])
        i, j = torch.where(keep & match[:, None] & (alpha > 0))
        slot = torch.where(target[i, 0] == 0, 2, band[i, j].long())
        # The screen branch does not depend on scale. Squared local offsets
        # are sufficient to re-evaluate either branch when shrinking the axes.
        sq = local[i, j].square()
        limit = screen[i, j]
        sq = torch.minimum(sq, limit[:, None] + 1.)
        pieces.append((rows[i, j].int(), ((i + sl.start)*3 + slot).int(), sq, limit))
    if pieces:
        return tuple(torch.cat(x) for x in zip(*pieces))


def depth_gradient(tau, cover_weight):
    """dL/d(optical thickness) for foreground, measured layer and grid samples."""
    grad = torch.zeros_like(tau)
    grad[:, 0] = 1.
    grad[:, 1] = -torch.expm1(tau[:, 1].clamp(.001, 30.)).reciprocal()
    # A margin over log(2) keeps small reprojection errors from opening holes.
    grad[:, 2] = -cover_weight * (.90 - tau[:, 2]).clamp_min(0.)
    return grad


def accumulate(delta, base, data, count, cover_weight, out, protected=None):
    """Exact derivative within a fixed set of hits and raster branches."""
    rows, slots, local2, screen = data
    opacity = (base + delta[:, 2]).sigmoid()[rows]
    scaled = local2 * (-2 * delta[:, :2]).exp()[rows]
    r2 = scaled.sum(1)
    a = opacity * (-.5 * torch.minimum(r2, screen)).exp()
    # Keep the cached tail differentiable even if shrinking below the cutoff.
    # All accepted proposals are checked with the real threshold in CUDA.
    optical = -torch.log1p(-a)
    tau = a.new_zeros(3*count).index_add_(0, slots, optical)
    grad = depth_gradient(tau.view(-1, 3), cover_weight).flatten()[slots]
    if protected is not None:
        from utils.gabor_shared_support import support_grad
        idx, penalty = support_grad(optical, protected)
        grad[idx] += penalty
    adj = grad * a / (1-a)
    footprint = torch.where(r2 < screen, adj, 0.)[:, None] * scaled
    out[:, :2].index_add_(0, rows, footprint)
    out[:, 2].index_add_(0, rows, adj * (1-opacity))


def batches(parts):
    data, count, hits = [], 0, 0
    for part, size in parts:
        if part is None:
            continue
        row, slot, sq, screen = part
        data.append((row, slot + 3*count, sq, screen))
        count += size
        hits += len(row)
        if hits >= 2000000:
            yield tuple(torch.cat(x) for x in zip(*data)), count
            data, count, hits = [], 0, 0
    if data:
        yield tuple(torch.cat(x) for x in zip(*data)), count


def grid_candidates(cache, base):
    """Each row pays for the measured foreground it would reintroduce."""
    conflict = torch.ones_like(base)
    support = torch.zeros_like(base)
    parts = []
    offset = 0
    for (row, slot, sq, screen), count in cache:
        group = slot % 3
        kernel = torch.exp(-.5 * torch.minimum(sq.sum(1), screen))
        conflict.index_add_(0, row, kernel * (group == 0))
        support.index_add_(0, row, kernel * (group == 1))
        on = group == 2
        parts.append((row[on], slot[on] // 3 + offset, sq[on], screen[on]))
        offset += count
    return tuple(torch.cat(x) for x in zip(*parts)), offset, conflict, support


def restore_grid(delta, base, grid, size, conflict, *, residual=False):
    """Increase opacity on existing footprints first, then relax only needed axes.

    Bids use the optical thickness recovered per unit of foreground cost.
    A primitive is charged once across all the deficit rays it can help.
    """
    row, ray, sq, screen = grid
    ray = ray.long()
    opacity = (base + delta[:, 2]).sigmoid()
    eligible = delta[:, 2] >= 0
    if residual:
        eligible = ~eligible
    ceiling = base.sigmoid() if residual else torch.full_like(base, .8)
    target = .74 if residual else .88
    raw = torch.exp(-.5 * torch.minimum(sq.sum(1), screen))
    for iteration in range(40):
        scaled = (sq * (-2 * delta[:, :2]).exp()[row]).sum(1)
        kernel = torch.exp(-.5 * torch.minimum(scaled, screen))
        alpha = opacity[row] * kernel
        tau = -torch.log1p(-torch.where(alpha >= 1/255, alpha, 0.))
        total = base.new_zeros(size).index_add_(0, ray, tau)
        need = (target - total[ray]).clamp_min(0)
        # A local opacity bid is capped, including for poorly sampled views.
        higher = torch.minimum(opacity + (.02 if residual else .08), ceiling)
        relaxed = (delta[:, :2] - math.log(.8)).clamp_max(0)
        expanded = torch.exp(-.5 * torch.minimum((sq * (-2*relaxed).exp()[row]).sum(1), screen))
        up = (higher[row]-opacity[row]) * kernel
        widen = (expanded-kernel) * opacity[row] * (delta[row, :2].amin(1)<0)
        # A strongly contracted point may have no derivative left at all.
        # Use the original hit to detect those genuine coverage dependencies.
        widen = torch.maximum(widen, (raw-kernel).clamp_min(0.) * .005)
        benefit = torch.where(eligible[row], torch.minimum(need, torch.maximum(up, widen)), 0.)
        value = torch.zeros_like(base).index_add_(0, row, benefit) / conflict
        score = value[row] * benefit
        best = base.new_zeros(size).scatter_reduce_(0, ray, score, 'amax')
        chosen = (score > 0) & (score == best[ray])
        raise_op = torch.zeros_like(base, dtype=torch.bool)
        relax = torch.zeros_like(raise_op)
        raise_op.index_fill_(0, row[chosen & (up >= widen)].long(), True)
        relax.index_fill_(0, row[chosen & (up < widen)].long(), True)
        opacity = torch.where(raise_op, higher, opacity)
        delta[:, :2] = torch.where(relax[:, None], relaxed, delta[:, :2])
    delta[:, 2] = torch.where(eligible, torch.logit(opacity) - base, delta[:, 2])


def release_surplus(delta, fitted, base, grid, size, conflict, camera_ids, n_views):
    """Take back redundant foreground support, in order of multiview cost.

    The grid is conservative about the optical threshold. The full rendered
    coverage check is authoritative. No camera or evaluation region is special.
    """
    from utils.gabor_surface_scale import GRID, VIEW_LOSS
    row, ray, sq, screen = grid
    def optical(change):
        r2 = (sq * (-2 * change[:, :2]).exp()[row]).sum(1).minimum(screen)
        a = (base + change[:, 2]).sigmoid()[row] * (-.5*r2).exp()
        return -torch.log1p(-torch.where(a >= 1/255, a, 0.))

    current = optical(delta)
    total = base.new_zeros(size).index_add_(0, ray, current).cpu().numpy()
    raw = base.new_zeros(size).index_add_(0, ray, optical(torch.zeros_like(delta))).cpu().numpy()
    changed = (fitted[:, 2]<0) & ((delta-fitted).amax(1)>1.e-5)
    select = changed[row]
    ids = row[select].cpu().numpy()
    order = ids.argsort(kind='stable')
    indices = ray[select].cpu().numpy()[order]
    offsets = np.r_[0, np.bincount(ids, minlength=len(base)).cumsum()]
    original = np.bincount(camera_ids[raw>=math.log(2.)],minlength=n_views)
    threshold = -math.log(.46)
    covered = np.bincount(camera_ids[total>=threshold],minlength=n_views)
    limit = original - int(np.prod(GRID)*VIEW_LOSS/2)
    limit = np.minimum(limit, covered)
    # Try full rollback and then intermediate changes on the same trajectory.
    fractions = (1., .75, .5, .25)
    losses = [(current - optical(torch.lerp(delta, fitted, t)))[select].cpu().numpy()[order]
              for t in fractions]
    restored = np.zeros(len(base),dtype=np.float32)
    for i in np.argsort(-conflict.cpu().numpy()):
        sl = slice(offsets[i],offsets[i+1])
        if sl.start == sl.stop:
            continue
        pix = indices[sl]
        prev = total[pix]
        for frac, cost in zip(fractions, losses):
            new = prev - cost[sl]
            if np.any((prev>=.05) & (new<.05)):
                continue
            crossed = (prev>=threshold) & (new<threshold)
            lost = np.bincount(camera_ids[pix[crossed]],minlength=n_views)
            if np.all(covered-lost>=limit):
                covered -= lost
                total[pix] = new
                restored[i] = frac
                break
    delta.lerp_(fitted, torch.as_tensor(restored,device=base.device)[:,None])
    return restored


def refine_native(delta, target, cost, check):
    """Try groups in descending order of measured conflict, keeping accepted changes."""
    remaining = (target[:, 2] < 0) & ((delta-target).amax(1)>1.e-5)
    ids = torch.where(remaining)[0]
    ids = ids[cost[ids].argsort(descending=True)]
    queue = [ids] if len(ids) else []
    accepted = 0
    while queue:
        group = queue.pop()
        previous = delta[group]
        delta[group] = target[group]
        if check(delta):
            accepted += len(group)
            continue
        delta[group] = previous
        if len(group)>1:
            high, low = group.chunk(2)
            queue.extend([low,high])
    return accepted


def seed_ceiling(conflict, support):
    safe = (conflict == 1.) & (support >= 2.)
    return torch.where(safe, torch.full_like(support, math.log(2.)), torch.zeros_like(support))


@torch.no_grad()
def initialize_seed_fit(model, cameras, tracker, *, bounded=False):
    from types import SimpleNamespace
    from gabor_renderer import render
    pipe = SimpleNamespace(compute_cov3D_python=False, convert_SHs_python=False, depth_ratio=0.)
    bg = model.get_xyz.new_zeros(3)
    cams = sorted(cameras, key=lambda c: c.image_name)
    logits = model._opacity[:, 0]
    base = logits.clone()
    original = model._scaling.clone()
    rng = np.random.default_rng(0)
    before, zeros, sizes = [], [], []
    groups = getattr(tracker, "shared_groups", None)
    verified = []

    def draw(cam):
        return render(cam, model, pipe, bg)

    def samples():
        for cam in cams:
            xy, ref = tracker.rays[cam.image_name]
            grid = _grid(xy.device, cam.image_width, cam.image_height, rng)
            with torch.enable_grad():
                frame = draw(cam)
            alpha = frame['rend_alpha']
            before.append((alpha >= .5).float().mean())
            zeros.append((alpha == 0).float().mean())
            sizes.append(len(xy)+len(grid))
            bounds = tracker.bounds.get(cam.image_name)
            part = collect(frame, cam, xy, ref, grid, len(base), bounds)
            if groups is not None and part is not None:
                narrow = (bounds[:, 1] - bounds[:, 0]) < .039999 * ref
                verified.append(torch.cat((narrow, narrow.new_zeros(len(grid)))))
            yield part, len(xy)+len(grid)
            del frame

    cache = list(batches(samples()))
    protected = [None] * len(cache)
    if groups is not None and cache:
        from utils.gabor_shared_support import optical_targets
        masks = torch.cat(verified).split([n for _, n in cache])
        protected = [optical_targets(data, base, groups, mask)
                     for (data, _), mask in zip(cache, masks)]
        print("Verified ray and feature groups", sum(len(t[2]) for t in protected))
    before = torch.stack(before)
    zeros = torch.stack(zeros)
    print('Seed fit native hits', sum(len(d[0]) for d, n in cache), flush=True)
    delta = base.new_zeros(len(base), 3)
    m, v = torch.zeros_like(delta), torch.zeros_like(delta)
    history = []
    # The fixed-ray conflict score uses native kernels, independent of delta.
    # Keep scale gradients consistent with the opacity available at allocation.
    if bounded:
        grid, count, conflict, support = grid_candidates(cache, base)
        ceiling = seed_ceiling(conflict, support)
    # Optimizer state is local to initialization and independent of training Adam.
    for step in range(1, 81):
        grad = .01 * delta
        for (data, n), targets in zip(cache, protected):
            accumulate(delta, base, data, n, 8., grad, targets)
        m.lerp_(grad, .1)
        v.lerp_(grad.square(), .01)
        rate = .095 * math.sqrt(1-.99**step) / (1-.9**step)
        delta.addcdiv_(m, v.sqrt().add_(1.e-6), value=-rate)
        delta[:, :2].clamp_(-math.log(64.), 0.)
        delta[:, 2].clamp_(-3., math.log(36.))
        if bounded:
            delta[:, 2].copy_(torch.minimum(delta[:, 2], ceiling))
    if not bounded:
        grid, count, conflict, support = grid_candidates(cache, base)
    del cache, protected
    if not torch.isfinite(delta).all():
        raise ValueError('Non-finite joint seed proposal')
    # Start with bounded support for measured layers without foreground hits.
    unconstrained = delta.clone()
    delta[:, 2].copy_(torch.minimum(delta[:, 2], seed_ceiling(conflict, support)))
    restore_grid(delta, base, grid, count, conflict)
    # Only after exhausting non-conflicting coverage. Never exceed original
    # opacity or original tangent extent on any conflicted seed.
    restore_grid(delta, base, grid, count, conflict, residual=True)
    allocation = delta.clone()
    # A positive opacity fitted at a small footprint is not evidence that
    # the same point can safely return to its full size at high opacity.
    target = unconstrained.clone()
    coupled = (conflict-1. > support) & (target[:, 2]>=0) & (target[:, :2].amin(1)<0)
    target[coupled, 2] = -1.e-4
    restored = release_surplus(delta, target, base, grid, count, conflict,
                               np.repeat(np.arange(len(cams)), sizes), len(cams))
    del grid
    from utils.gabor_surface_scale import VIEW_LOSS
    order = list(range(len(cams)))
    checks = []

    def verify(proposal, early=True):
        model._scaling.copy_(original + proposal[:, :2])
        logits.copy_(base + proposal[:, 2])
        after, empty = torch.empty_like(before), torch.empty_like(zeros)
        for j,i in enumerate(order):
            alpha = draw(cams[i])['rend_alpha']
            after[i] = (alpha >= .5).float().mean()
            empty[i] = (alpha == 0).float().mean()
            if early and (j < 12 or j % 24 == 23):
                ids = order[:j+1]
                bad = (before[ids]-after[ids]>VIEW_LOSS) | (empty[ids]>zeros[ids])
                if bad.any():
                    k = ids[int(bad.int().argmax())]
                    order.remove(k)
                    order.insert(0, k)
                    checks.append(dict(rejected_at=k, examined=j+1))
                    return False
        loss = (before-after).clamp_min(0)
        order[:] = loss.argsort(descending=True).tolist()
        ok = _within_budget(before, after) and bool((empty<=zeros).all())
        checks.append(dict(mean_loss=float(loss.mean()), max_loss=float(loss.max()),
                           coverage=float(after.mean()), zero=float(empty.max()), accepted=ok))
        if ok:
            history.append(checks[-1])
            final_coverage.copy_(after)
        return ok

    final_coverage = torch.empty_like(before)
    if not verify(delta, False):
        delta.copy_(allocation)
    if not history and not verify(delta, False):
        np.savez(tracker.out/'rejected_fit.npz', original_coverage=before.cpu().numpy(),
                 proposal=delta.cpu().numpy(), checks=json.dumps(checks),
                 unconstrained=unconstrained.cpu().numpy(), conflict=conflict.cpu().numpy())
        model._scaling.copy_(original)
        logits.copy_(base)
        raise RuntimeError('Could not preserve initial coverage')
    print('Grid fit', history[-1], flush=True)
    accepted = refine_native(delta, target, conflict, verify)
    if not verify(delta, False):
        raise RuntimeError('Non-reproducible native coverage')
    print('Native refinement', accepted, len(checks), history[-1], flush=True)
    (tracker.out/'seed_checks.json').write_text(json.dumps(checks, indent=1))
    tracker.previous.copy_(model._scaling)
    tracker.recovery_target = model._scaling.clone()
    tracker.below_seed = torch.zeros_like(tracker.rejections)
    np.savez(tracker.out/'seed_fit.npz', original_coverage=before.cpu().numpy(),
             coverage=final_coverage.cpu().numpy(), logits=model._opacity.cpu().numpy(),
             scaling=model._scaling.cpu().numpy(), proposal=delta.cpu().numpy(),
             allocation=allocation.cpu().numpy(), restored=restored, support=support.cpu().numpy(),
             unconstrained=unconstrained.cpu().numpy(), conflict=conflict.cpu().numpy())
    (tracker.out/'seed_fit.json').write_text(json.dumps(history, indent=1))
