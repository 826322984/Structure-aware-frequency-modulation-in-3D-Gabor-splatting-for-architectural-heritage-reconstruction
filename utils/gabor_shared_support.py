"""Joint initialization for original COLMAP rows sharing image evidence."""

from collections import Counter
from itertools import combinations
import math

import numpy as np
import torch


def feature_groups(row, view, xy, n):
    """Return disjoint groups. Count each feature location only once in a view.

    The caller passes fitting observations only. Avoid transitive chaining to
    unrelated tracks by requiring pairwise support throughout a group.
    """
    if len(row) == 0:
        return np.arange(n)
    _, inv, counts = np.unique(
        np.column_stack((view, xy)), axis=0, return_inverse=True, return_counts=True
    )
    inv = inv.reshape(-1)
    lengths = np.bincount(row, minlength=n)
    ix = np.flatnonzero(counts[inv] > 1)
    ix = ix[np.argsort(inv[ix])]
    votes = Counter()
    for hit in np.split(ix, np.where(np.diff(inv[ix]))[0] + 1):
        votes.update(combinations(sorted(set(row[hit])), 2))
    edges = {
        k: m for k, m in votes.items() if m >= 2 and 2 * m >= max(lengths[list(k)])
    }
    labels = np.arange(n)
    groups = {}
    for a, b in sorted(edges, key=lambda pair: (-edges[pair], pair)):
        left, right = sorted((labels[a], labels[b]))
        if left == right:
            continue
        x, y = groups.get(left, [left]), groups.get(right, [right])
        if all((min(i, j), max(i, j)) in edges for i in x for j in y):
            labels[y] = left
            groups[left] = x + y
            groups.pop(right, None)
    return labels


def training_groups(obs, good, images, n, device):
    idx = np.flatnonzero(good)
    rows = obs["row"][idx]
    views = obs["view"][idx]
    xy = np.empty((len(idx), 2))
    for j, name in enumerate(obs["names"]):
        take = np.where(views == j)[0]
        xy[take] = images[name].xys[obs["pos"][idx[take]]]
    labels = feature_groups(rows, views, xy, n)
    return torch.as_tensor(labels, dtype=torch.long, device=device)


def optical_targets(data, base, groups, verified):
    """Allocate up to 50% raw alpha to measured groups on each verified ray."""
    rows, slots, local, screen = data
    rays = slots.long() // 3
    idx = torch.where((slots % 3 == 1) & verified[rays])[0]
    r = rays[idx]
    row = rows[idx].long()
    key = r * len(base) + groups[row]
    unique, inv = torch.unique(key, return_inverse=True)
    k = (-0.5 * local[idx].sum(1).minimum(screen[idx])).exp()
    raw = -torch.log1p(-base[row].sigmoid() * k)
    per_group = base.new_zeros(len(unique)).index_add_(0, inv, raw)
    total = base.new_zeros(len(verified)).index_add_(0, r, raw)
    share = (math.log(2.0) / total[unique // len(base)].clamp_min(1.0e-8)).clamp_max(1)
    return idx, inv, per_group * share


def support_grad(tau, targets):
    # Derivative of the one-sided generalized KL penalty for lost optical depth.
    idx, inv, floor = targets
    current = tau.new_zeros(len(floor)).index_add_(0, inv, tau[idx])
    return idx, (1 - floor / current.clamp_min(1.0e-6)).clamp_max(0)[inv]


def joint_logits(start, proposal, groups, row, ray, kernel, eligible):
    """Apply one optical gain budget across overlapping, supported footprints.

    A distinct ray costs nothing extra. On a shared ray, allow at most the
    strongest individual gain, discounted by the fraction of original thickness
    belonging to eligible members. Scale all increments in the group together
    after the last iteration so another member cannot bid the lost gain back.
    """
    n = len(start)
    members = torch.bincount(groups, minlength=n)[groups] > 1
    use = members[row]
    row, ray, kernel = row[use], ray[use], kernel[use]
    ids = groups[row]
    keys, inv = torch.unique(ray.long() * n + ids, return_inverse=True)
    old = start.sigmoid()
    new = proposal.sigmoid()
    before = -torch.log1p(-old[row] * kernel)
    gain = (-torch.log1p(-new[row] * kernel) - before).clamp_min(0)

    def total(x):
        return x.new_zeros(len(keys)).index_add_(0, inv, x)

    best = gain.new_zeros(len(keys)).scatter_reduce_(0, inv, gain, "amax")
    allowed = best * total(before * eligible[row]) / total(before).clamp_min(1.0e-8)
    requested = start.new_zeros(n).index_add_(0, ids, gain)
    budget = start.new_zeros(n).index_add_(0, keys % n, allowed)
    ratio = torch.where(
        requested > 0, (budget / requested.clamp_min(1.0e-12)).clamp_max(1), 1.0
    )
    scale = ratio[groups]
    # Optical thickness is convex in opacity, so this interpolation stays
    # within the summed budget on the measured hits.
    candidate = torch.lerp(old, new, scale).logit()
    change = eligible & (scale < 1) & (proposal > start)
    return torch.where(
        change, candidate.maximum(start).minimum(proposal), proposal
    ), scale
