"""Pre-densification scale updates using registered depths and native ray ordering."""

from collections import OrderedDict
import json
from pathlib import Path

from utils.gabor_reprojection import support
import numpy as np
import torch


def _fields(buffer, count, layout):
    # Frequency V2 CUDA GeometryState / ImageState. No allocation or mutation of CUDA buffers.
    offset = 0
    fields = {}
    for name, dtype, width in layout:
        offset = (offset + 127) // 128 * 128
        end = offset + count * width * torch.empty((), dtype=dtype).element_size()
        fields[name] = buffer[offset:end].view(dtype).view(count, width)
        offset = end
    return fields


def _native(frame, cam, n):
    ctx = frame["render"].grad_fn
    if not hasattr(ctx, "num_rendered") or len(ctx.saved_tensors) != 15:
        raise RuntimeError("Expected the original Frequency V2 rasterizer buffers")
    geom, binning, image = ctx.saved_tensors[-3:]
    f, i = torch.float32, torch.int32
    g = _fields(
        geom,
        n,
        [
            ("depth", f, 1),
            ("flags", torch.uint8, 3),
            ("radius", i, 1),
            ("xy", f, 2),
            ("packed", f, 12),
            ("freq", f, 4),
            ("phase", f, 4),
            ("T", f, 9),
            ("op", f, 4),
        ],
    )
    spans = _fields(
        image,
        cam.image_width * cam.image_height,
        [("alpha", f, 3), ("nc", i, 2), ("span", i, 2)],
    )["span"]
    return g, binning[: ctx.num_rendered * 4].view(i), spans


def _response(local, plane, depth, reference, mass, alpha):
    # d(alpha)/d(log scale_j) = alpha * local_j^2 on the tangent branch.
    # Weight this change by incoming transmittance. Unknown depths give no vote.
    active = plane & (mass > 0) & (alpha < 0.99) & (depth >= 0.2) & (reference > 0)
    front = active & (depth < 0.98 * reference)
    same = active & (depth >= 0.98 * reference) & (depth <= 1.02 * reference)
    signed = torch.where(front, mass, torch.where(same, -mass, 0.0))
    delta = torch.where(active[..., None], local, 0.0).square() * signed[..., None]
    return delta, front


def _transfer_weight(plane, depth, reference, mass, alpha, tr, discrepancy, bounds=None):
    """Change in registered-layer mass per unit *relative* opacity removed.

    Use only the visible suffix of the native ray. Do not assume that
    unrendered layers beyond early termination will receive any light.
    """
    same = support(depth, reference, bounds)
    band = torch.where(same, mass, 0.)
    suffix = band.flip(1).cumsum(1).flip(1) - band
    receiver = (suffix / tr.clamp_min(1e-4)).clamp(0., 1.)
    valid = (plane & (depth >= 0.2) & (reference > 0) & (mass > 0) &
             (alpha < 0.99) & (discrepancy[:, None] <= 0.002))
    # A decrease of our own alpha also removes our own band contribution.
    return torch.where(valid & ((depth < .98 * reference) | same),
                       mass * (receiver - same.float()), 0.)


def _ray_hits(frame, cam, xy, n):
    """Yield native tile hits in bounded chunks for depth and coverage tests."""
    if not len(xy):
        return
    g, ids, spans = _native(frame, cam, n)
    x, y = xy.T
    lo, hi = spans[(y // 16) * ((cam.image_width + 15) // 16) + x // 16].long().T
    width = int((hi - lo).max())
    if not width:
        return
    chunk = max(1, 524288 // width)
    for start in range(0, len(x), chunk):
        sl = slice(start, start + chunk)
        off = lo[sl, None] + torch.arange(width, device=x.device)
        ok = off < hi[sl, None]
        rows = ids[torch.where(ok, off, 0)].long()
        u, v, w = g["T"][rows].view(*rows.shape, 3, 3).unbind(2)
        p = torch.cross(x[sl, None, None] * w - u, y[sl, None, None] * w - v, dim=2)
        s = p[:, :, :2] / p[:, :, 2:]
        r3 = s.square().sum(-1)
        r2 = 2 * (g["xy"][rows] - xy[sl, None, :]).square().sum(-1)
        plane = r3 <= r2
        z = w[:, :, 2] + torch.where(plane, (s * w[:, :, :2]).sum(-1), 0.0)
        alpha = (g["op"][rows, 3] * torch.exp(-0.5 * torch.minimum(r3, r2))).clamp_max(
            0.99
        )
        alpha = torch.where(
            ok & (p[:, :, 2] != 0) & (z >= 0.2) & (alpha >= 1 / 255), alpha, 0.0
        )
        yield sl, rows, ok, s, r2, plane, z, alpha


def _score(frame, cam, xy, reference, n, audit=None, *, transfer=False, candidate=None,
           visibility=None, visibility_only=False, bounds=None):
    out = reference.new_zeros((n, 3))
    err = reference.new_zeros(())
    x, y = xy.T
    for sl, rows, ok, s, r2, plane, z, alpha in _ray_hits(frame, cam, xy, n):
        tr = (1 - alpha).cumprod(1)
        mass = (
            alpha
            * torch.cat([torch.ones_like(tr[:, :1]), tr[:, :-1]], 1)
            * (tr >= 0.0001)
        )
        discrepancy = (mass.sum(1) - frame["rend_alpha"][0, y[sl], x[sl]]).abs()
        err = torch.maximum(err, discrepancy.max())
        if audit is not None:
            audit(discrepancy, rows, ok)
        window = None if bounds is None else bounds[sl]
        if visibility is not None:
            visibility.add(rows, z, alpha, reference[sl, None], discrepancy, local=s, plane=plane, bounds=window)
            if visibility_only:
                continue
        if transfer:
            weight = _transfer_weight(plane, z, reference[sl, None], mass, alpha, tr, discrepancy, window)
            if candidate is not None:
                candidate(rows, s, r2, alpha, weight)
                continue
            front = weight > 0
            delta = torch.where(weight[..., None] != 0, s, 0.).square() * weight[..., None]
        else:
            delta, front = _response(s, plane, z, reference[sl, None], mass, alpha)
        out.index_add_(
            0,
            rows.flatten(),
            torch.cat((delta, front[..., None].float()), -1).reshape(-1, 3),
        )
    return out, err


class Votes:
    """One vote per distinct camera and tangent axis in the most recent window."""

    def __init__(self, shape, window=64):
        self.cache = OrderedDict()
        self.window = window
        self.total = torch.zeros_like(shape)
        self.count = torch.zeros_like(shape, dtype=torch.int32)

    def add(self, name, score):
        if name in self.cache or len(self.cache) >= self.window:
            prev = (
                self.cache.pop(name)
                if name in self.cache
                else self.cache.popitem(last=False)[1]
            )
            self.total -= prev[0]
            self.count -= prev[1]
        signed = score[:, :2].contiguous()
        vote = ((score[:, 2:] >= 2) & (signed > 0)).int()
        self.cache[name] = (signed, vote)
        self.total += signed
        self.count += vote
        return (self.count >= 2) & (self.total > 0)


class DirectionalVotes:
    """Require corroboration 2–10 degrees away, summing signed evidence within 10 degrees."""

    def __init__(self, xyz, centers, window=64):
        self.origin = xyz.detach().clone()
        self.centers = centers
        self.slots = OrderedDict()
        self.camera = xyz.new_zeros((window, 3))
        self.signed = xyz.new_zeros((len(xyz), window, 2))
        self.positive = torch.zeros_like(self.signed, dtype=torch.bool)
        self.global_steps = xyz.new_zeros((len(xyz), 2), dtype=torch.int32)
        self.local_steps = torch.zeros_like(self.global_steps)
        self.extra_steps = torch.zeros_like(self.global_steps)
        self.near = float(np.cos(np.deg2rad(2)))
        self.far = float(np.cos(np.deg2rad(10)))

    def add(self, name, score):
        if name in self.slots:
            slot = self.slots.pop(name)
        elif len(self.slots) == len(self.camera):
            slot = self.slots.popitem(last=False)[1]
        else:
            slot = len(self.slots)
        self.slots[name] = slot
        self.camera[slot] = self.centers[name]
        self.signed[:, slot] = score[:, :2]
        self.positive[:, slot] = (score[:, 2:] >= 2) & (score[:, :2] > 0)
        enough = self.positive.sum(1, dtype=torch.int32) >= 2
        # Counterfactual on this trajectory only. No second optimizer or render.
        global_mask = enough & (self.signed.sum(1) > 0)
        self.global_steps += global_mask
        anchors = (self.positive & enough[:, None]).nonzero()
        blocked = torch.zeros_like(self.local_steps)
        # Only candidate axes need an angular comparison. Avoid an N x 64 x 64 matrix.
        for batch in anchors.split(32768):
            row, view, axis = batch.unbind(1)
            delta = self.camera[None] - self.origin[row, None]
            unit = torch.nn.functional.normalize(delta, dim=-1)
            anchor = torch.nn.functional.normalize(
                self.camera[view] - self.origin[row], dim=-1
            )
            cosine = (unit * anchor[:, None]).sum(-1)
            nearby = cosine >= self.far
            pair = nearby & (cosine <= self.near) & self.positive[row, :, axis]
            net = (self.signed[row, :, axis] * nearby).sum(1)
            accept = pair.any(1) & (net > 0)
            blocked.view(-1).scatter_reduce_(
                0, row * 2 + axis, accept.int(), reduce="amax"
            )
        self.local_steps += blocked
        self.extra_steps += blocked.bool() & ~global_mask
        return blocked.bool()


def correct(previous, proposed, blocked, initial=None, recovery=0.0):
    cap = previous
    if recovery > 0:
        # The reference is the raw seed unless independent depth and coverage
        # checks authorized a smaller target. Preserve larger Adam contractions.
        cap = previous - (previous - initial).clamp(0.0, recovery)
    return torch.where(blocked & (proposed > cap), cap, proposed)


def _revisit_axes(initial, previous, limit, target, local_steps):
    return (
        (limit == initial)
        & (target < previous)
        & (local_steps > 0)
        & (target < initial)
    )


class ConflictGuard:
    """Keep corroborated evidence in original row order for one camera pass."""

    def __init__(self, scaling, views):
        self.horizon = views
        self.axes = torch.zeros_like(scaling, dtype=torch.int32)
        self.opacity = torch.zeros_like(self.axes[:, 0])

    def seed(self, conflict):
        # Potential foreground tails from the full initialization sweep only
        # gate depth rewards. They do not authorize reducing a footprint.
        self.opacity.masked_fill_(conflict, self.horizon)

    def advance(self, blocked):
        self.axes.sub_(1).clamp_min_(0).masked_fill_(blocked, self.horizon)
        self.opacity.sub_(1).clamp_min_(0).masked_fill_(blocked.any(1), self.horizon)
        return self.axes > 0

    def current(self, mapping):
        if mapping is None:
            return self.opacity > 0
        count, live, original = mapping
        active = torch.zeros(count, dtype=torch.bool, device=self.opacity.device)
        active[live] = self.opacity[original] > 0
        return active


class TrackScale:
    @torch.no_grad()
    def __init__(
        self,
        model,
        cameras,
        source,
        output,
        recovery=0.0,
        *,
        sample_limit=1024,
        directional=False,
        transfer=False,
        all_seeds=False,
        conflict_guard=False,
        reprojection_band=False,
        shared_support=False,
    ):
        from scene.colmap_loader import (
            read_extrinsics_binary,
            read_intrinsics_binary,
            qvec2rotmat,
        )

        self.out = Path(output)
        self.transfer = transfer
        self.all_seeds = all_seeds
        self.mapping = None
        with np.load(self.out / "position_observations.npz") as bank:
            obs = {k: bank[k] for k in bank.files}
        xyz = model.get_xyz.detach().cpu().numpy()
        device = model.get_xyz.device
        folder = Path(source) / "sparse/0"
        images = {
            Path(im.name).stem: im
            for im in read_extrinsics_binary(str(folder / "images.bin")).values()
        }
        intr = read_intrinsics_binary(str(folder / "cameras.bin"))
        views = {c.image_name: c for c in cameras}
        good = (~obs["audit"]) & (obs["error"] < 2)
        count = np.bincount(obs["row"][good], minlength=len(xyz))
        good &= count[obs["row"]] >= 3
        rng = np.random.default_rng(0)
        self.rays = {}
        self.bounds = {}
        self.shared_groups = None
        if shared_support:
            from utils.gabor_shared_support import training_groups
            self.shared_groups = training_groups(obs, good, images, len(xyz), device)
            np.save(self.out / "shared_groups.npy", self.shared_groups.cpu().numpy())
        if reprojection_band:
            from utils.gabor_reprojection import ReprojectionBands
            bands = ReprojectionBands(obs, good, images, intr, qvec2rotmat)
        for v, name in enumerate(obs["names"]):
            im = images[name]
            c = intr[im.camera_id]
            cam = views[name]
            sel = np.flatnonzero(good & (obs["view"] == v))
            if sample_limit is not None and len(sel) > sample_limit:
                sel = rng.choice(sel, sample_limit, replace=False)
            pos = obs["pos"][sel]
            xy = np.floor(
                im.xys[pos] * [cam.image_width / c.width, cam.image_height / c.height]
            ).astype(np.int64)
            z = xyz[obs["row"][sel]] @ qvec2rotmat(im.qvec)[2] + im.tvec[2]
            valid = z >= 0.2
            self.rays[name] = (
                torch.as_tensor(xy[valid], device=device),
                torch.as_tensor(z[valid], device=device, dtype=torch.float32),
            )
            if reprojection_band:
                native = (xy[valid]+.5)*[c.width/cam.image_width,c.height/cam.image_height]
                self.bounds[name] = bands.build(v, obs["row"][sel][valid], native, z[valid], device)
        if reprojection_band:
            bands.save(self.out, self.bounds)
        self.previous = model._scaling.detach().clone()
        self.guard = ConflictGuard(self.previous, len(views)) if conflict_guard else None
        self.initial = self.previous.clone()
        self.recovery_target = self.initial
        self.below_seed = None
        self.refresh = None
        self.recovery = recovery
        self.votes = (
            DirectionalVotes(
                model.get_xyz, {k: c.camera_center for k, c in views.items()}
            )
            if directional
            else Votes(self.previous)
        )
        self.rejections = torch.zeros_like(self.previous, dtype=torch.int32)
        self.removed = torch.zeros_like(self.previous)
        self.max_err = self.previous.new_zeros(())
        self.entries = []

    @torch.no_grad()
    def initialize_support(
        self, model, cameras, source, refresh=False, density=False, blend=False
    ):
        from utils.gabor_surface_scale import initialize_surface_scales

        self.compare_density = density
        self.blend = blend
        target = initialize_surface_scales(
            model, cameras, source, self.out, track_rays=self.rays, transfer=self.transfer,
            all_seeds=self.all_seeds,
        )
        if target is None:
            return
        self.previous.copy_(model._scaling)
        self.recovery_target = target
        self.below_seed = torch.zeros_like(self.rejections)
        if refresh:
            self.refresh = (model, cameras, source, set(self.rays))

    @torch.no_grad()
    def refresh_support(self, iteration):
        from utils.gabor_surface_scale import initialize_surface_scales

        model, cameras, source, _ = self.refresh
        target = initialize_surface_scales(
            model,
            cameras,
            source,
            self.out,
            track_rays=self.rays,
            original_xyz=self.votes.origin,
            compare_density=getattr(self, "compare_density", False),
            blend=getattr(self, "blend", False),
            transfer=getattr(self, "transfer", False),
            all_seeds=getattr(self, "all_seeds", False),
        )
        self.refresh = None
        if target is None:
            return
        # Only revisit axes with evidence but no initial reduction. A proposal
        # cannot act until the live directional votes confirm the conflict.
        revisit = _revisit_axes(
            self.initial,
            self.previous,
            self.recovery_target,
            target,
            self.votes.local_steps,
        )
        self.recovery_target = torch.where(revisit, target, self.recovery_target)
        np.savez(
            self.out / "support_bounds.npz",
            step=iteration,
            revisited=revisit.cpu().numpy(),
            relative_limit=(self.recovery_target - self.initial).exp().cpu().numpy(),
        )

    @torch.no_grad()
    def observe(self, cam, frame, visibility=None):
        if self.refresh is not None:
            self.refresh[-1].discard(cam.image_name)
        xy, depth = self.rays[cam.image_name]
        n = len(self.previous) if self.mapping is None else self.mapping[0]
        if self.guard is not None and visibility is not None:
            visibility.conflict = self.guard.current(self.mapping)
        score, err = _score(frame, cam, xy, depth, n, getattr(self, "audit", None),
                            transfer=self.transfer, visibility=visibility,
                            bounds=self.bounds.get(cam.image_name))
        if self.mapping is not None:
            _, live, original = self.mapping
            registered = score.new_zeros((len(self.previous), 3))
            registered[original] = score[live]
            score = registered
        self.max_err = torch.maximum(self.max_err, err)
        score = score / score.new_tensor([max(len(xy), 1), max(len(xy), 1), 1.0])
        self.blocked = self.votes.add(cam.image_name, score)
        if self.guard is not None:
            self.blocked = self.guard.advance(self.blocked)
        return score

    @torch.no_grad()
    def reindex(self, track_ids):
        # Only original points have a COLMAP track. Children still participate
        # in compositing, but cannot inherit a parent's constraints.
        live = torch.where(track_ids >= 0)[0]
        self.mapping = len(track_ids), live, track_ids[live]
        self.votes.slots.clear()
        self.votes.signed.zero_()
        self.votes.positive.zero_()
        self.refresh = None

    @torch.no_grad()
    def apply_registered(self, model, position, iteration):
        _, live, original = self.mapping
        xyz = position.origin.clone()
        xyz[original] = model.get_xyz[live]
        position.apply(xyz)
        model.get_xyz[live] = xyz[original]
        proposed = self.previous.clone()
        proposed[original] = model._scaling[live]
        self.apply(proposed, iteration)
        model._scaling[live] = proposed[original]

    @torch.no_grad()
    def apply(self, scaling, iteration):
        updated = correct(
            self.previous, scaling, self.blocked, self.recovery_target, self.recovery
        )
        if self.below_seed is not None:
            old = correct(
                self.previous, scaling, self.blocked, self.initial, self.recovery
            )
            self.below_seed += (updated < old).int()
        self.rejections += (updated < scaling).int()
        self.removed += scaling - updated
        scaling.copy_(updated)
        self.previous.copy_(updated)
        if self.refresh is not None and not self.refresh[-1]:
            self.refresh_support(iteration)
        if iteration in (1, 10, 20, 40, 60, 100, 200, 350, 500, 599, 600, 1000, 2000, 2999, 3000, 3101):
            r = self.rejections.cpu().numpy()
            self.entries.append(
                dict(
                    step=iteration,
                    affected=int((r > 0).any(1).sum()),
                    axis_steps=int(r.sum()),
                    max_alpha_error=float(self.max_err),
                    observations=sum(len(pair[0]) for pair in self.rays.values()),
                )
            )
            (self.out / "scale_updates.json").write_text(
                json.dumps(self.entries, indent=1, allow_nan=False)
            )
            extra = {}
            if self.guard is not None:
                extra.update(axis_guard=self.guard.axes.cpu().numpy(),
                             opacity_guard=self.guard.opacity.cpu().numpy())
            if self.below_seed is not None:
                extra["below_seed"] = self.below_seed.cpu().numpy()
            if isinstance(self.votes, DirectionalVotes):
                for key in ("global_steps", "local_steps", "extra_steps"):
                    extra[key] = getattr(self.votes, key).cpu().numpy()
            np.savez(
                self.out / f"scale_{iteration}.npz",
                rejections=r,
                removed_log_scale=self.removed.cpu().numpy(),
                **extra,
            )
