"""Positive depth support from native COLMAP tracks. No image regions or depth labels."""

import json
import numpy as np
import torch


def intervals(origin, change, radius=2.0):
    """Solve ||(origin + t * change).xy|| <= radius * depth for |t| <= .02.

    The projected point is expressed relative to a measured keypoint in
    homogeneous coordinates. t is the relative source depth change. Only use
    partners that agree at t=0 and stay in front throughout the search.
    """
    x, y = origin[:, :2], change[:, :2]
    z, d = origin[:, 2], change[:, 2]
    a = (y * y).sum(1) - (radius * d) ** 2
    b = (x * y).sum(1) - radius**2 * z * d
    c = (x * x).sum(1) - (radius * z) ** 2
    reliable = (z > 0.02 * abs(d)) & ((x * x).sum(1) <= (1.5 * z) ** 2)
    root = np.sqrt(np.maximum(b * b - a * c, 0))

    def extent(sign):
        # Rationalized positive root. A nonpositive denominator means
        # there is no crossing on this half of the positive-depth ray.
        denom = root + sign * b
        return np.clip(
            np.divide(-c, denom, out=np.full_like(c, 0.02), where=denom > 0), 0, 0.02
        )

    return np.column_stack((1 - extent(-1), 1 + extent(1))), reliable


def pick_pair(ray, direction, cos, valid, n):
    """Two high-parallax witnesses separated from source and each other."""
    limit = np.cos(np.deg2rad(3.0))
    score = np.where(valid & (cos <= limit) & (cos >= 0), cos, np.inf)

    def best(scores):
        minimum = np.full(n, np.inf)
        np.minimum.at(minimum, ray, scores)
        index = np.full(n, len(ray), dtype=np.int64)
        keep = np.flatnonzero(np.isfinite(scores) & (scores == minimum[ray]))
        np.minimum.at(index, ray[keep], keep)
        return index

    a = best(score)
    if not len(ray):
        return a, a
    dot = (direction * direction[a[ray].clip(max=len(ray) - 1)]).sum(1)
    b = best(np.where(dot <= limit, score, np.inf))
    return a, b


class ReprojectionBands:
    def __init__(self, obs, good, images, intr, rotation):
        # Only the existing training subset is indexed. Audit views are excluded.
        self.keys = np.flatnonzero(good)
        self.keys = self.keys[np.argsort(obs["row"][self.keys], kind="stable")]
        self.rows = obs["row"][self.keys]
        self.views = obs["view"][self.keys]
        self.points = np.empty((len(self.keys), 2))
        self.P = []
        self.centers = []
        for v, name in enumerate(obs["names"]):
            im = images[name]
            camera = intr[im.camera_id]
            fx, fy, cx, cy = (
                camera.params
                if camera.model == "PINHOLE"
                else camera.params[[0, 0, 1, 2]]
            )
            R = rotation(im.qvec)
            K = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]])
            self.P.append(K @ np.column_stack((R, im.tvec)))
            self.centers.append(-R.T @ im.tvec)
            hits = np.flatnonzero(self.views == v)
            self.points[hits] = im.xys[obs["pos"][self.keys[hits]]]
        self.P = np.array(self.P)
        self.centers = np.array(self.centers)
        self.stats = []

    def build(self, v, row, pixel, depth, device):
        n = len(row)
        # Pixel centers expressed in COLMAP's native (corner-origin) coordinates.
        center = self.centers[v]
        ray = (
            np.column_stack((pixel, np.ones(n))) @ np.linalg.inv(self.P[v, :, :3]).T
        ) * depth[:, None]
        start, end = [
            np.searchsorted(self.rows, row, side=s) for s in ("left", "right")
        ]
        idx = np.repeat(np.arange(n), end - start)
        j = np.arange(len(idx)) + np.repeat(
            start - np.r_[0, np.cumsum(end - start)][:n], end - start
        )
        other = self.views[j]
        P = self.P[other]
        change = np.einsum("nij,nj->ni", P[:, :, :3], ray[idx])
        base = change + P[:, :, :3] @ center + P[:, :, 3]
        base[:, :2] -= self.points[j] * base[:, 2:]
        change[:, :2] -= self.points[j] * change[:, 2:]
        bounds, valid = intervals(base, change)

        def unit(x):
            return x / np.linalg.norm(x, axis=1, keepdims=True).clip(min=1.0e-12)

        direction = unit(center + ray[idx] - self.centers[other])
        cos = (unit(ray)[idx] * direction).sum(1)
        first, second = pick_pair(idx, direction, cos, valid & (other != v), n)
        use = second < len(idx)
        a, b = bounds[first[use]], bounds[second[use]]
        limits = np.tile([0.98, 1.02], (n, 1))
        limits[use, 0] = np.maximum(a[:, 0], b[:, 0])
        limits[use, 1] = np.minimum(a[:, 1], b[:, 1])
        self.stats.append(
            (n, int(use.sum()), int((np.diff(limits, axis=1) < 0.039999).sum()))
        )
        return torch.as_tensor(
            limits * depth[:, None], device=device, dtype=torch.float32
        )

    def save(self, folder, all_bounds):
        n, paired, narrowed = np.sum(self.stats, axis=0).tolist()
        info = dict(rays=n, paired=paired, narrowed=narrowed, by_view=self.stats)
        (folder / "reprojection.json").write_text(json.dumps(info, indent=1))
        np.savez_compressed(
            folder / "reprojection.npz",
            **{str(i): b.cpu().numpy() for i, b in enumerate(all_bounds.values())},
        )
        print("Reprojection rays, paired, narrowed", n, paired, narrowed, flush=True)


def support(depth, reference, bounds=None):
    if bounds is None:
        return (depth >= 0.98 * reference) & (depth <= 1.02 * reference)
    return (depth >= bounds[:, :1]) & (depth <= bounds[:, 1:])
