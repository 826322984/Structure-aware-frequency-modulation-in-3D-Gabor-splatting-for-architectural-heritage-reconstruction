"""Conservative assessment of proposed growth at independently measured pixels."""

import numpy as np


def decide(hits, n):
    # Preserve existing parameters where support is insufficient or mixed.
    agree = np.zeros(n, np.int64)
    harm = np.zeros_like(agree)
    for h in hits:
        r = h["row"]
        if h["max_px"] <= 2 and min(h["gain_a"], h["gain_b"]) > 1.0e-5:
            agree[r] += 1
        if h["min_px"] > 2 and max(h["gain_a"], h["gain_b"]) < -1.0e-5:
            harm[r] += 1
    return dict(
        agree=agree,
        harm=harm,
        approved=(agree >= 2) & (harm == 0),
        rejected=(harm >= 2) & (agree == 0),
    )


def bounds(ray, center, partners, tol=2.0):
    """Exact source-depth interval that reprojects inside every partner disc."""
    low, high = 0.2, np.inf
    for p, z in partners:
        a = p[:, :3] @ ray
        b = p[:, :3] @ center + p[:, 3]
        ref = a * z + b
        if ref[2] <= 0:
            return np.inf, -np.inf
        k = np.linalg.norm(a[:2] - a[2] * ref[:2] / ref[2])
        # k |d-z| <= tol (a_z d + b_z), where target-camera depth is positive.
        for factor, limit in (
            (-k - tol * a[2], tol * b[2] - k * z),
            (k - tol * a[2], tol * b[2] + k * z),
            (-a[2], b[2]),
        ):
            if factor < 0:
                low = max(low, limit / factor)
            elif factor > 0:
                high = min(high, limit / factor)
            elif limit < 0:
                return np.inf, -np.inf
    return low, high


def select_axes(gain, count, allowed, conflict=None):
    # Require evidence at two measured locations and nonnegative net change
    # in each source camera on both native backgrounds. Index zero is baseline.
    valid = (
        (gain.min(axis=(0, 3)) >= -1.0e-5) & (count.sum(axis=0) >= 2) & allowed[None, :]
    )
    if conflict is not None:
        valid &= ~conflict
    objective = gain.min(axis=3).sum(axis=0)
    scores = np.where(valid, objective, -np.inf)
    scores[0] = 0.0
    return scores.argmax(0)


def supported_axes(gain, count, observed, allowed):
    """Require direct support in every view with measured growth of this proposal."""
    supported = (~observed[:, None, :]) | (count >= 2)
    return select_axes(gain, count, allowed, conflict=~supported.all(0))
