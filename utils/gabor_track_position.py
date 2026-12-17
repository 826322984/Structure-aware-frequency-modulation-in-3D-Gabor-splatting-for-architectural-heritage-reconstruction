"""Optional position updates consistent with the original registered feature tracks.

Use only before structural edits. Nothing here depends on colors, roof regions, or
evaluation cameras. The optimizer keeps its moments and its unconstrained gradients.
"""

import json
from pathlib import Path
import time

import numpy as np
import torch

from utils.gabor_surface_scale import _tracks


def partition(row, view, error, n):
    """Use one feature per camera. Reserve a view for tracks with >=4 usable views."""
    order = np.lexsort((error, view, row))
    a, b = row[order], view[order]
    keep = order[np.r_[True, (a[1:] != a[:-1]) | (b[1:] != b[:-1])]]
    idx = row[keep]
    count = np.bincount(idx, minlength=n)
    # A deterministic, varying view index avoids always reserving the last flight.
    start = np.cumsum(count) - count
    test = (count[idx] >= 4) & ((np.arange(len(keep)) - start[idx]) == idx % count[idx])
    return keep[(count[idx] >= 2) & ~test], keep[test]


class TrackPosition:
    """Each observation defines a convex cone ||u|| <= r*z in world space."""

    def __init__(self, xyz, row, matrix, offset):
        self.origin = xyz.detach().clone()
        self.row = row
        self.matrix = matrix
        self.offset = offset
        self.margin = offset[:, 2] - offset[:, :2].norm(dim=1)
        if not (self.margin > 0).all():
            raise ValueError(
                "Registered centers must start inside every observation cone"
            )
        self.index = torch.arange(len(row), device=row.device)

    def violations(self, delta):
        # Rows 0/1 contain projected residuals times depth. Row 2 is radius times depth.
        y = (self.matrix * delta[self.row, None, :]).sum(-1) + self.offset
        uv = y[:, :2]
        length = uv.norm(dim=1)
        return length - y[:, 2], uv / length.clamp_min(1.0e-15)[:, None]

    @torch.no_grad()
    def apply(self, xyz):
        if xyz.shape != self.origin.shape:
            raise ValueError("Point topology changed during COLMAP position correction")
        delta = xyz - self.origin
        n = len(xyz)
        changed = torch.zeros(n, dtype=torch.bool, device=xyz.device)
        for _ in range(2):
            gap, unit = self.violations(delta)
            # Project onto the supporting plane of the worst violated camera cone.
            # Keep tangential motion instead of truncating all three axes together.
            severity = gap / self.margin
            worst = xyz.new_zeros(n).scatter_reduce_(0, self.row, severity, "amax")
            ids = self.row.new_full((n,), len(self.row))
            ids.scatter_reduce_(
                0,
                self.row,
                torch.where(severity == worst[self.row], self.index, len(self.row)),
                "amin",
            )
            j = ids.clamp_max(len(self.row) - 1)
            active = worst > 0
            changed |= active
            m = self.matrix[j]
            normal = (unit[j, :, None] * m[:, :2]).sum(1) - m[:, 2]
            step = gap[j] / normal.square().sum(1).clamp_min(1.0e-20)
            delta = delta - torch.where(active[:, None], normal * step[:, None], 0.0)
        # All constraints are convex. Interpolating to the verified interior point
        # by the largest required fraction handles simultaneous camera conflicts.
        gap, _ = self.violations(delta)
        excess = xyz.new_zeros(n).scatter_reduce_(
            0, self.row, gap / self.margin, "amax"
        )
        candidate = self.origin + delta / (1 + excess[:, None])
        xyz.copy_(torch.where(changed[:, None], candidate, xyz))


@torch.no_grad()
def build_track_position(xyz, cameras, source, output):
    from scene.colmap_loader import (
        read_extrinsics_binary,
        read_intrinsics_binary,
        qvec2rotmat,
    )

    start = time.monotonic()
    folder = Path(source) / "sparse/0"
    original = xyz.detach().cpu().numpy()
    ids, _ = _tracks(folder / "points3D.bin", original)
    lookup = {k: i for i, k in enumerate(ids)}
    images = list(read_extrinsics_binary(str(folder / "images.bin")).values())
    names = {Path(im.name).stem: im for im in images}
    ordered = sorted(c.image_name for c in cameras)
    if len(names) != len(images) or not ordered or len(set(ordered)) != len(ordered):
        raise ValueError("Ambiguous COLMAP camera names")
    intrinsics = read_intrinsics_binary(str(folder / "cameras.bin"))
    observations = []
    for v, name in enumerate(ordered):
        im = names[name]
        c = intrinsics[im.camera_id]
        if c.model == "PINHOLE":
            f = c.params
        elif c.model == "SIMPLE_PINHOLE":
            f = c.params[[0, 0, 1, 2]]
        else:
            raise ValueError("Track correction requires undistorted pinhole cameras")
        R = qvec2rotmat(im.qvec)
        pos = np.flatnonzero(im.point3D_ids >= 0)
        rows = np.array([lookup[k] for k in im.point3D_ids[pos]], dtype=np.int64)
        p = original[rows] @ R.T + im.tvec
        uv = im.xys[pos]
        good = (p[:, 2] > 0) & (uv >= 0).all(1) & (uv < [c.width, c.height]).all(1)
        p, uv, rows, pos = (t[good] for t in (p, uv, rows, pos))
        residual = p[:, :2] / p[:, 2:] * f[:2] + f[2:] - uv
        error = np.linalg.norm(residual, axis=1)
        # A one-pixel variance allowance in each image's native coordinates.
        radius = np.sqrt(1 + error**2)
        mat = np.empty((len(rows), 3, 3))
        mat[:, :2] = R[:2] * f[:2, None] + (f[2:] - uv)[:, :, None] * R[2]
        mat[:, 2] = R[2] * radius[:, None]
        offset = np.column_stack((residual, radius)) * p[:, 2:]
        observations.append((rows, np.full_like(rows, v), pos, error, mat, offset))
    row, view, pos, error, mat, offset = (np.concatenate(x) for x in zip(*observations))
    if not len(row):
        raise ValueError("No valid registered observations")
    fit, audit = partition(row, view, error, len(xyz))
    if not len(fit):
        raise ValueError(
            "Position correction needs tracks with multiple training cameras"
        )
    obj = TrackPosition(
        xyz,
        torch.as_tensor(row[fit], device=xyz.device),
        torch.as_tensor(mat[fit], device=xyz.device, dtype=xyz.dtype),
        torch.as_tensor(offset[fit], device=xyz.device, dtype=xyz.dtype),
    )
    out = Path(output)
    sel = np.r_[fit, audit]
    np.savez(
        out / "position_observations.npz",
        row=row[sel],
        view=view[sel],
        pos=pos[sel],
        error=error[sel],
        audit=np.arange(len(sel)) >= len(fit),
        names=ordered,
    )
    config = dict(
        points=len(ids),
        protected=len(np.unique(row[fit])),
        fit=len(fit),
        audit=len(audit),
        allowance_px=1.0,
        seconds=time.monotonic() - start,
    )
    (out / "position_config.json").write_text(json.dumps(config, indent=2))
    print("Initial track constraints", config)
    return obj
