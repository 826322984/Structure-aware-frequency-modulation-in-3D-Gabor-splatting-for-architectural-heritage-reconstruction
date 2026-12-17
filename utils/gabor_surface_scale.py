"""Optional one-time, scale-only intervention for sparse COLMAP Gabor initialization."""

import json
import struct
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from scipy.spatial import cKDTree

from utils.gabor_frequency import tangent_basis

# The grid screens proposals, full-resolution measurements are kept separate.
GRID = (48, 32)
GLOBAL_LOSS = 0.003
VIEW_LOSS = 0.015


def _tracks(path, xyz):
    # Use point IDs, never assume an arbitrary input PLY is in reconstruction order.
    record = struct.Struct("<QdddBBBdQ")
    with path.open("rb") as src:
        (n,) = struct.unpack("<Q", src.read(8))
        if len(xyz) != n:
            raise ValueError("Surface-scale initialization needs the matching COLMAP sparse cloud")
        coords = np.empty((n, 3), dtype=np.float32)
        ids = np.empty(n, dtype=np.int64)
        error = np.empty(n)
        for i in range(n):
            row = record.unpack(src.read(record.size))
            ids[i], coords[i], error[i] = row[0], row[1:4], row[-2]
            src.seek(8 * row[-1], 1)
    if not np.array_equal(coords, xyz) or len(np.unique(ids)) != n:
        raise ValueError("COLMAP point IDs or ordering do not match the initialized cloud")
    return ids, error


def _ratios(floor):
    """Per-axis alternatives down to the local scale. Last option bounds all losses."""
    one = torch.ones_like(floor)
    mid = torch.sqrt(floor)
    return torch.stack(
        [
            torch.stack(pair, -1)
            for pair in [(mid, one), (one, mid), (mid, mid), (floor, one), (one, floor), (floor, floor)]
        ],
        1,
    )


def _rays(T, uv, opacity, factors):
    # T columns map unit tangent offsets and the center into pixel homogeneous coordinates.
    u, v, w = T.unbind(1)
    p = torch.cross(
        uv[None, :, 0:1] * w[:, None] - u[:, None], uv[None, :, 1:2] * w[:, None] - v[:, None], dim=-1
    )
    valid = p[:, :, 2].abs() > 1.0e-12
    s = p[:, :, :2] / torch.where(valid, p[:, :, 2], 1.0)[:, :, None]
    depth = (s * w[:, None, :2]).sum(2) + w[:, 2:3]
    # The plane intersection is independent of axis length. Screen-filter support
    # at the center must not be credited as a gain from shrinking a footprint.
    center = T[:, :2, 2] / T[:, 2:3, 2].clamp_min(1.0e-8)
    screen = 2 * (uv[None] - center[:, None]).square().sum(2)
    valid &= depth >= 0.2

    def optical(r2):
        a = opacity[:, None] * torch.exp(-0.5 * torch.minimum(r2, screen))
        return -torch.log1p(-torch.where(valid & (a >= 1 / 255), a, 0.0))

    squares = s.square()
    old = optical(squares.sum(2))
    loss = []
    for inv in factors.square().reciprocal().unbind(1):
        new = optical((squares * inv[:, None]).sum(2))
        loss.append((old - new).clamp_min(0.0))
    return depth, torch.stack(loss, 2)


def _choose(gain, candidates, margins, grid_size, *, prioritize_conflict=False, retained_area=None):
    """Keep the measured depth benefit and enforce joint coverage budgets on the grid."""
    chosen = np.full(len(gain), -1, dtype=int)
    nviews = len(margins)
    capacity = np.concatenate(margins)
    camera = np.repeat(np.arange(nviews), [len(c) for c in margins])
    spent = np.zeros_like(capacity)
    counts = np.zeros(nviews, dtype=int)
    options = []
    for i in range(len(gain)):
        where, delta = candidates[i]
        # Distribute potential lost pixels among the competing shrink proposals.
        if prioritize_conflict:
            # Rank by total measured benefit. The joint per-camera and scene
            # limits below still apply, including overlap between proposals.
            price = np.zeros(gain.shape[1])
        else:
            price = (delta / np.maximum(capacity[where, None], 0.01)).clip(0, 1).sum(0)
        for opt in np.flatnonzero(gain[i] > 0):
            options.append((gain[i, opt] / (1 + price[opt]), i, opt))
    # For the same point and gain prefer the least contraction. In particular a
    # screen cutoff can make a two-axis proposal tie a single-axis proposal.
    def rank(option):
        score, i, opt = option
        return score, i, retained_area[i, opt], opt

    for _, i, opt in sorted(options, reverse=True, key=rank if retained_area is not None else None):
        if chosen[i] >= 0:
            continue
        where, delta = candidates[i]
        crossed = (spent[where] <= capacity[where]) & (spent[where] + delta[:, opt] > capacity[where])
        changed = np.bincount(camera[where[crossed]], minlength=nviews)
        if (counts + changed).max() > VIEW_LOSS * grid_size:
            continue
        if counts.sum() + changed.sum() > GLOBAL_LOSS * nviews * grid_size:
            continue
        spent[where] += delta[:, opt]
        counts += changed
        chosen[i] = opt
    return chosen, counts


def _grid(device, w, h, rng):
    gx, gy = GRID
    cells = np.indices((gy, gx))[::-1].reshape(2, -1).T
    uv = np.floor((cells + rng.random(cells.shape)) * [w / gx, h / gy])
    return torch.as_tensor(uv, device=device, dtype=torch.float32)


def _references(im, intr, rows, xyz, nobs, errors, camera, rng):
    from scene.colmap_loader import qvec2rotmat

    ok = im.point3D_ids >= 0
    ids = im.point3D_ids[ok]
    uv = im.xys[ok]
    if intr.model == "PINHOLE":
        f = intr.params
    elif intr.model == "SIMPLE_PINHOLE":
        f = intr.params[[0, 0, 1, 2]]
    else:
        raise ValueError("Undistorted pinhole cameras required")
    P = xyz[rows] @ qvec2rotmat(im.qvec).T + im.tvec
    residual = np.linalg.norm(P[:, :2] / P[:, 2:] * f[:2] + f[2:] - uv, axis=1)
    uv = np.rint(uv * [camera.image_width / intr.width, camera.image_height / intr.height] - 0.5)
    # Exclude one quarter of the IDs from scale fitting for a disjoint audit.
    good = (ids % 4 != 0) & (nobs[rows] >= 3) & (errors[rows] < 2) & (residual < 2) & (P[:, 2] > 0.2)
    good &= ((uv >= 0) & (uv < [camera.image_width, camera.image_height])).all(1)
    take = np.flatnonzero(good)
    if len(take) > 768:
        take = rng.choice(take, 768, replace=False)
    return uv[take], P[take, 2]


def _support_options(scale):
    # The last proposal must dominate all others for the joint coverage check.
    return scale.new_tensor([
        pair for f in (0.95, 0.85, 0.7, 0.5)
        for pair in ((f, 1.), (1., f), (f, f))
    ]).expand(len(scale), -1, -1)


def _filter_broad_changes(chosen, gain, whole_cost):
    """Reject unsafe joint proposals without reallocating their grid budget."""
    approved = np.flatnonzero(chosen >= 0)
    which = chosen[approved]
    keep = gain[approved, which] > whole_cost[approved, which]
    filtered = chosen.copy()
    filtered[approved[~keep]] = -1
    return filtered, approved


def _coverage_share(gain, cost):
    # Weight the proposed log contraction by measured benefit. Unknown or
    # unsupported improvement cannot authorize shrinkage.
    positive = gain.clamp_min(0)
    return positive / (positive + cost).clamp_min(torch.finfo(gain.dtype).eps)


def _candidate_transfer(local, screen, alpha, factors, weight):
    # A finite scale change can hit the screen-filter floor or the alpha cutoff.
    radius = (local[:, None] / factors).square().sum(-1).minimum(screen[:, None])
    ratio = torch.exp(-0.5 * (radius - local.square().sum(-1, keepdim=True)).clamp_min(0))
    ratio = torch.where(alpha[:, None] * ratio >= 1 / 255, ratio, 0.)
    return weight[:, None] * (1 - ratio)


def _sparse_grid(frame, cam, grid, lookup, ratios, margin, whole):
    """Accumulate per-ray optical losses only for actual tangent-plane hits."""
    from utils.gabor_track_scale import _ray_hits

    parts = []
    for sl, rows, _, local, screen, plane, _, alpha in _ray_hits(frame, cam, grid.long(), len(lookup)):
        ray, col = torch.where(plane & (alpha > 0))
        i = lookup[rows[ray, col]]
        a = alpha[ray, col]
        drop = _candidate_transfer(local[ray, col], screen[ray, col], a, ratios[i], a)
        # log((1 - new_alpha)/(1 - old_alpha)) is additive across layers.
        cost = torch.log1p(drop / (1 - a[:, None]))
        if whole is not None:
            whole.index_add_(0, i, cost / len(grid))
        parts.append((i, ray + sl.start, cost))
    if not parts:
        return None
    i, ray, cost = (torch.cat(values) for values in zip(*parts))
    maximum = torch.zeros_like(margin).index_add_(0, ray, cost[:, -1])
    risk = (margin >= 0) & (maximum > margin)
    keep = risk[ray] & (cost[:, -1] > 0)
    return (margin[risk].cpu().numpy(), i[keep].cpu().numpy(),
            (risk.long().cumsum(0)[ray[keep]] - 1).cpu().numpy(), cost[keep].cpu().numpy())


def _group_costs(parts, n, width):
    if not parts:
        return [(np.empty(0, dtype=int), np.empty((0, width)))] * n
    idx, cols, cost = (np.concatenate(v) for v in zip(*parts))
    order = idx.argsort(kind='stable')
    cols, cost = cols[order], cost[order]
    offsets = np.r_[0, np.bincount(idx, minlength=n).cumsum()]
    return [(cols[l:r], cost[l:r]) for l, r in zip(offsets[:-1], offsets[1:])]


def _within_budget(before, after):
    loss = (before - after).clamp_min(0)
    return bool((loss.mean() <= GLOBAL_LOSS) & (loss.max() <= VIEW_LOSS))


@torch.no_grad()
def initialize_surface_scales(model, cameras, source, output, *, track_rays=None, original_xyz=None, compare_density=False, blend=False, transfer=False, all_seeds=False):
    from gabor_renderer import render
    from scene.colmap_loader import read_extrinsics_binary, read_intrinsics_binary

    start = time.monotonic()
    supported = track_rays is not None
    if all_seeds and not (supported and transfer):
        raise ValueError("All seeds require registered depths and native compositing")
    refresh = original_xyz is not None
    if refresh and not supported:
        raise ValueError("Refresh requires the original registered rays")
    folder = Path(source) / "sparse/0"
    out = Path(output)
    xyz = (original_xyz if refresh else model.get_xyz).detach().cpu().numpy()
    if len(xyz) != len(model.get_xyz):
        raise ValueError("Support refresh requires unchanged point topology")
    ids, errors = _tracks(folder / "points3D.bin", xyz)
    images = {Path(i.name).stem: i for i in read_extrinsics_binary(str(folder / "images.bin")).values()}
    intr = read_intrinsics_binary(str(folder / "cameras.bin"))
    cams = sorted(cameras, key=lambda c: c.image_name)
    if not cams or len({c.image_name for c in cams}) != len(cams):
        raise ValueError("Expected distinct training cameras")
    rows = {}
    index = {k: j for j, k in enumerate(ids)}
    count = np.zeros(len(ids), dtype=np.int32)
    for c in cams:
        a = images[c.image_name].point3D_ids
        ix = np.array([index[k] for k in a[a >= 0]], dtype=np.int64)
        rows[c.image_name] = ix
        count[np.unique(ix)] += 1
    scale = model.get_scaling[:, 0].cpu().numpy()
    if len(xyz) < 9:
        return
    nn = cKDTree(xyz.astype(float)).query(xyz, k=9)[1][:, 1:]
    median = np.median(scale[nn], axis=1)
    # Track length describes center observations, not projected footprint safety.
    if all_seeds:
        sel = np.arange(len(xyz))
    elif supported:
        sel = np.flatnonzero(count == 2)
    else:
        sel = np.flatnonzero((count == 2) & (scale > 2 * median))
    if not len(sel):
        print("No oversized two-view initial primitives")
        return
    device = model.get_xyz.device
    floor = torch.tensor(median[sel] / scale[sel], device=device)
    ratios = _support_options(floor) if supported else _ratios(floor)
    basis = tangent_basis(model.get_scaling[sel], model.get_rotation[sel])
    center = model.get_xyz[sel]
    homogeneous = torch.zeros((len(sel), 4, 3), device=device)
    homogeneous[:, :3, :2] = basis
    homogeneous[:, :3, 2] = center
    homogeneous[:, 3, 2] = 1
    opacity = model.get_opacity[sel, 0]
    pipe = SimpleNamespace(convert_SHs_python=False, compute_cov3D_python=False, depth_ratio=0.0)
    bg = torch.zeros(3, device=device)
    benefit = torch.zeros_like(ratios[:, :, 0])
    support = torch.zeros_like(benefit)
    whole = torch.zeros_like(benefit)
    votes = torch.zeros_like(benefit)
    if transfer:
        from utils.gabor_track_scale import _score
        lookup = torch.full((len(xyz),), -1, device=device, dtype=torch.long)
        lookup[sel] = torch.arange(len(sel), device=device)
        hits = torch.zeros_like(benefit)

        def accumulate(rows, local, screen, alpha, weight):
            index = lookup[rows]
            chosen = (index >= 0) & (weight != 0)
            i = index[chosen]
            gain = _candidate_transfer(local[chosen], screen[chosen], alpha[chosen],
                                       ratios[i], weight[chosen])
            benefit.index_add_(0, i, gain.clamp_min(0.) / len(z))
            support.index_add_(0, i, (-gain).clamp_min(0.) / len(z))
            hits.index_add_(0, i, (gain > 0).float())
    margins = []
    entries = [] if all_seeds else [[] for _ in sel]
    cursor = 0
    rng = np.random.default_rng(0)
    original_coverage = []
    for c in cams:
        w, h = c.image_width, c.image_height
        # Read the exact native tile order from the saved forward buffers.
        with torch.set_grad_enabled(transfer):
            frame = render(c, model, pipe, bg)
        if supported and not refresh:
            original_coverage.append((frame["rend_alpha"] >= 0.5).float().mean())
        active = torch.where(frame["radii"][sel] > 0)[0]
        if not len(active):
            margins.append(np.empty(0, dtype="f"))
            continue
        if all_seeds:
            uv, z = track_rays[c.image_name]
            hits.zero_()
            _score(frame, c, uv, z, len(xyz), transfer=True, candidate=accumulate)
            votes += (hits >= 2)
            grid = _grid(device, w, h, rng)
            gx, gy = grid.long().T
            alpha = frame["rend_alpha"][0, gy, gx]
            margin = -torch.log1p(-alpha.clamp_max(0.999999)) - np.log(2.0)
            sparse = _sparse_grid(frame, c, grid, lookup, ratios, margin,
                                  whole if compare_density or blend else None)
            if sparse is None:
                margins.append(np.empty(0, dtype="f"))
            else:
                cap, indices, columns, costs = sparse
                margins.append(cap)
                entries.append((indices, columns + cursor, costs))
                cursor += len(cap)
            del frame
            continue
        proj = c.full_proj_transform
        pixel = proj.new_tensor([[w / 2, 0, 0], [0, h / 2, 0], [0, 0, 0], [(w - 1) / 2, (h - 1) / 2, 1]])
        T = (proj @ pixel).T @ homogeneous[active]
        if supported:
            uv, z = track_rays[c.image_name]
        else:
            im = images[c.image_name]
            uv, z = _references(im, intr[im.camera_id], rows[c.image_name], xyz, count, errors, c, rng)
        grid = _grid(device, w, h, rng)
        obs = torch.as_tensor(uv, device=device, dtype=torch.float32)
        depth, loss = _rays(T, grid if transfer else torch.cat((obs, grid)), opacity[active], ratios[active])
        if transfer:
            hits.zero_()
            _score(frame, c, uv, z, len(xyz), transfer=True, candidate=accumulate)
            votes += (hits >= 2)
        elif len(z):
            ref = torch.as_tensor(z, device=device, dtype=torch.float32)
            dz = depth[:, : len(z)] / ref
            # Multiple agreeing observations, with explicit credit for preserving
            # same-depth contributions. Unobserved rays supply no negative votes.
            front = dz < 0.98
            same = (dz >= 0.98) & (dz <= 1.02)
            drop = loss[:, : len(z)]
            benefit[active] += (drop * front[:, :, None]).mean(1)
            support[active] += (drop * same[:, :, None]).mean(1)
            votes[active] += ((drop > 0) & front[:, :, None]).sum(1) >= 2
        # Optical thickness adds along a ray. Only store samples at risk of
        # crossing alpha=.5, even under the strongest joint scale change.
        gx, gy = grid.long().T
        a = frame["rend_alpha"][0, gy, gx]
        margin = -torch.log1p(-a.clamp_max(0.999999)) - np.log(2.0)
        delta = loss if transfer else loss[:, len(z) :]
        if compare_density or blend:
            # Compare the same projected optical-thickness change per ray.
            # Give each view equal weight, even if it has few registered tracks.
            whole[active] += delta.mean(1)
        risk = (margin >= 0) & (margin < delta[:, :, -1].sum(0))
        margins.append(margin[risk].cpu().numpy())
        idx, ray = torch.where((delta[:, :, -1] > 0) & risk[None])
        if len(idx):
            cols = risk.long().cumsum(0)[ray] - 1 + cursor
            ii = active[idx].cpu().numpy()
            values = delta[idx, ray].cpu().numpy()
            col = cols.cpu().numpy()
            for part in np.split(np.arange(len(ii)), np.flatnonzero(np.diff(ii)) + 1):
                entries[ii[part[0]]].append((col[part], values[part]))
        cursor += len(margins[-1])
        del frame, loss, delta, depth
    options = _group_costs(entries, len(sel), ratios.shape[1]) if all_seeds else [
        (np.concatenate([x[0] for x in e]), np.concatenate([x[1] for x in e]))
        if e
        else (np.empty(0, dtype=int), np.empty((0, ratios.shape[1])))
        for e in entries
    ]
    gain = torch.where(votes >= 2, benefit - support, 0.0).cpu().numpy()
    chosen, counts = _choose(gain, options, margins, int(np.prod(GRID)), prioritize_conflict=supported,
                             retained_area=ratios.prod(2).cpu().numpy() if all_seeds else None)
    if compare_density:
        # Filter the budgeted proposals only. Reallocating their budget could
        # let unrelated axes contract in areas with no supporting observations.
        broad = whole.cpu().numpy()
        chosen, approved = _filter_broad_changes(chosen, gain, broad)
    rows = np.flatnonzero(chosen >= 0)
    factor = ratios[rows, chosen[rows]]
    assert torch.isfinite(factor).all() and (factor > 0).all() and (factor <= 1).all()
    target = None
    coverage = {}
    if compare_density:
        coverage["whole_cost"] = broad
        coverage["before_density"] = approved
    if refresh:
        # A new target is a proposal only. Do not replace Adam parameters.
        target = model._scaling.detach().clone()
        contraction = factor.log()
        if blend:
            net = (benefit-support)[rows, chosen[rows]]
            share = _coverage_share(net, whole[rows, chosen[rows]])
            contraction = contraction * share[:, None]
            coverage["whole_cost"] = whole.cpu().numpy()
            coverage["share"] = share.cpu().numpy()
        target[sel[rows]] += contraction
        coverage["live_scale"] = model.get_scaling[sel].cpu().numpy()
    elif supported:
        # Start halfway in log scale. Further movement to the tested target
        # requires live directional evidence from the optimizer's own frames.
        target = model._scaling.detach().clone()
        before = torch.stack(original_coverage)
        selected = sel[rows]
        base = target[selected]
        change = factor.log()
        fraction = 1.
        # Verify the joint change on the native full-resolution images. Never
        # commit a stronger follow-up target if the seed had to be backed off.
        for _ in range(5):
            model._scaling[selected] = base + (0.5 * fraction) * change
            after = torch.stack([(render(c, model, pipe, bg)["rend_alpha"] >= 0.5).float().mean()
                                 for c in cams])
            if not all_seeds or _within_budget(before, after):
                break
            fraction *= 0.5
        else:
            model._scaling[selected] = base
            fraction = 0.
            after = before
        target[selected] = base + fraction * change
        coverage = dict(
            original_coverage=before.cpu().numpy(),
            seed_coverage=after.cpu().numpy(),
            accepted_fraction=fraction,
        )
    else:
        model._scaling[sel[rows]] += factor.log()
    name = "support_refresh" if refresh else "surface_scale"
    np.savez_compressed(
        out / (name + ".npz"),
        row=sel,
        sfm_id=ids[sel],
        registered_views=count[sel],
        scale=scale[sel],
        median=median[sel],
        choice=chosen,
        ratios=ratios.cpu().numpy(),
        conflict=benefit.cpu().numpy(),
        preserved_cost=support.cpu().numpy(),
        views=votes.cpu().numpy(),
        grid_lost=counts,
        **coverage,
    )
    info = dict(
        candidates=len(sel),
        changed=len(rows),
        single_axis=int((factor == 1).any(1).sum()),
        cameras=len(cams),
        grid_loss=float(counts.mean() / np.prod(GRID)),
        seconds=time.monotonic() - start,
    )
    if compare_density:
        info["proposals_before_density"] = len(approved)
        info["grid_loss_before_density"] = info.pop("grid_loss")
    if all_seeds:
        info["non_two_view"] = int((count[sel[rows]] != 2).sum())
        if not refresh:
            info["accepted_fraction"] = fraction
            info["changed"] = len(rows) if fraction else 0
            info["max_view_loss"] = float((before - after).clamp_min(0).max())
    (out / (name + ".json")).write_text(json.dumps(info, indent=2))
    print(name, info, flush=True)
    return target
