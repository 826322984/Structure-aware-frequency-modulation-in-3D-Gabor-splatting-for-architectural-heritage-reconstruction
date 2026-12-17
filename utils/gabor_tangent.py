"""Check whether a plane intersects multiview depth intervals, with or without its seed."""

from itertools import product
import numpy as np
from scipy.optimize import linprog
from scipy.spatial.transform import Rotation


def fit_plane(center, origins, directions, limits, *, translate=False):
    """Return (unit normal, offset w.r.t. center) or None for incompatible intervals.

    All positive-depth rays from one camera must meet a finite plane from
    the same side. Enumerate camera sides up to a global sign. A positive
    lower bound on the oriented dot product fixes scale and rejects grazing
    rays. Minimize the largest absolute normal component in the feasible cone.
    """
    c = np.asarray(center, float)
    o = np.asarray(origins, float)
    d = np.asarray(directions, float)
    b = np.asarray(limits, float)
    if (
        c.shape != (3,)
        or o.ndim != 2
        or o.shape[1] != 3
        or d.shape != o.shape
        or b.shape != (len(o), 2)
        or not len(o)
    ):
        raise ValueError(
            "Expected one center and matching nonempty sets of 3D rays and bounds"
        )
    if (
        not all(np.isfinite(q).all() for q in (c, o, d, b))
        or (b[:, 0] <= 0).any()
        or (b[:, 1] < b[:, 0]).any()
    ):
        raise ValueError("Expected finite rays and positive ordered bounds")
    cams, idx = np.unique(o, axis=0, return_inverse=True)
    if len(cams) > 2:
        raise ValueError("This diagnostic uses at most two source cameras")
    n = len(o)
    a = np.column_stack((o - c + d * b[:, 0, None], np.ones(n)))
    z = np.column_stack((o - c + d * b[:, 1, None], np.ones(n)))
    slope = np.column_stack((d, np.zeros(n)))
    norm = np.column_stack((np.r_[np.eye(3), -np.eye(3)], np.zeros(6), -np.ones(6)))
    rhs = np.r_[np.zeros(2 * n), -np.ones(n), np.zeros(6)]
    bounds = [(None, None)] * 3 + [(None, None) if translate else (0, 0), (0, None)]
    best = None
    for side in product([1.0, -1.0], repeat=len(cams) - 1):
        sign = np.array((1.0,) + side)[idx, None]
        mat = np.vstack((a * sign, -z * sign, -slope * sign))
        A = np.vstack((np.column_stack((mat, np.zeros(len(mat)))), norm))
        result = linprog(
            [0, 0, 0, 0, 1],
            A_ub=A,
            b_ub=rhs,
            bounds=bounds,
            method="highs",
            options={"primal_feasibility_tolerance": 1.0e-9},
        )
        if result.status == 2:
            continue
        if not result.success:
            raise ArithmeticError(result.message)
        plane = result.x[:4] / np.linalg.norm(result.x[:3])
        depth = intersect(c, o, d, plane)
        if (
            not np.isfinite(depth).all()
            or np.max(np.maximum(b[:, 0] - depth, depth - b[:, 1])) > 1.0e-6
        ):
            raise ArithmeticError("Unstable plane solution")
        if best is None or result.fun < best[0]:
            best = (result.fun, plane)
    return None if best is None else best[1]


def intersect(center, origins, directions, plane):
    normal = plane[:3]
    den = directions @ normal
    return np.divide(
        (center - origins) @ normal - plane[3],
        den,
        out=np.full(len(den), np.inf),
        where=abs(den) > 1.0e-12,
    )


def tilt(quat, normal):
    """Smallest rotation taking the local Z axis to an unoriented normal (wxyz)."""
    old = Rotation.from_quat(np.roll(quat, -1))
    a = old.as_matrix()[:, 2]
    b = np.asarray(normal) / np.linalg.norm(normal)
    if b @ a < 0:
        b = -b
    q = Rotation.from_quat(np.r_[np.cross(a, b), 1 + a @ b]) * old
    result = np.roll(q.as_quat(), 1)
    return result * np.linalg.norm(quat) * np.sign(result @ quat)


def center_region(center, projections, observed, radius, sides=16):
    """Vertices allowed by tangent polygons in every registration image.

    radius=2 is a relaxation of the two-pixel discs. Reducing it by
    cos(pi/sides) gives an inscribed polygon and constructive witnesses.
    """
    from scipy.spatial import HalfspaceIntersection

    p = np.asarray(projections, float)
    pixels = np.asarray(observed, float)
    t = np.arange(sides) * 2 * np.pi / sides
    u = np.column_stack((np.cos(t), np.sin(t)))
    e = p[:, :2] - pixels[:, :, None] * p[:, 2:3]
    planes = np.vstack(((u @ e - radius * p[:, 2:3]).reshape(-1, 4), -p[:, 2]))
    planes[:, 3] += planes[:, :3] @ center
    planes /= np.linalg.norm(planes[:, :3], axis=1, keepdims=True)
    if np.max(planes[:, 3]) >= -1.0e-9:
        return None
    region = HalfspaceIntersection(planes, np.zeros(3))
    if not np.isfinite(region.intersections).all():
        return None
    # A positive depth ray from infinity would make vertex checks incomplete.
    recession = linprog(
        -(p[0, 2, :3]),
        A_ub=planes[:, :3],
        b_ub=np.zeros(len(planes)),
        bounds=[(-1, 1)] * 3,
        method="highs",
    )
    if not recession.success or recession.fun < -1.0e-9:
        return None
    return center + region.intersections


def witness(center, vertices, origins, directions, limits):
    """Find a segment from center to a vertex crossing a feasible plane.

    For each fixed set of camera sides, feasible planes form a convex cone.
    If no plane goes through center, all have the same sign at center.
    Therefore checking opposite signs at vertices is sufficient.
    """
    a = origins - center + directions * limits[:, 0, None]
    b = origins - center + directions * limits[:, 1, None]
    cams, idx = np.unique(origins, axis=0, return_inverse=True)
    n = len(a)
    for side in product([1.0, -1.0], repeat=len(cams) - 1):
        sign = np.array((1.0,) + side)[idx, None]
        A = np.vstack(
            (
                np.c_[a, np.ones(n)] * sign,
                -np.c_[b, np.ones(n)] * sign,
                -np.c_[directions, np.zeros(n)] * sign,
            )
        )
        h = np.r_[np.zeros(2 * n), -np.ones(n)]

        def solve(M, y):
            res = linprog(
                np.zeros(4),
                A_ub=M,
                b_ub=y,
                bounds=[(None, None)] * 4,
                method="highs",
                options={"primal_feasibility_tolerance": 1.0e-9},
            )
            if res.status == 2:
                return None
            if not res.success:
                raise ArithmeticError(res.message)
            return res.x

        start = solve(A, h)
        if start is None:
            continue
        s = 1 if start[3] > 0 else -1
        vertices = vertices[np.argsort((vertices - center) @ start[:3] * s)]
        for v in vertices:
            x = solve(
                np.vstack((A, s * np.r_[v - center, 1.0], [0.0, 0.0, 0.0, -s])),
                np.r_[h, 0.0, 0.0],
            )
            if x is None:
                continue
            if abs(x[3]) < 1.0e-12:
                return center
            t = -x[3] / ((v - center) @ x[:3])
            if not -1.0e-6 <= t <= 1 + 1.0e-6:
                raise ArithmeticError("Invalid witness fraction")
            pt = center + np.clip(t, 0, 1) * (v - center)
            z = intersect(pt, origins, directions, np.r_[x[:3], 0.0])
            if not np.all((z >= limits[:, 0] - 1.0e-6) & (z <= limits[:, 1] + 1.0e-6)):
                raise ArithmeticError("Invalid interval")
            return pt
    return None


def estimate(center, origins, directions, limits, *, translate):
    """Fit at interval midpoints, with a fixed mean incidence for stable scale."""
    mid = limits.mean(1)
    delta = origins - center + directions * mid[:, None]
    design = np.c_[delta, np.ones(len(mid))] if translate else delta
    axis = directions.mean(0)
    pivot = np.argmax(abs(axis))
    constant = np.zeros(design.shape[1])
    constant[pivot] = 1 / axis[pivot]
    basis = np.delete(np.eye(len(constant)), pivot, axis=1)
    basis[pivot] = -axis @ basis[:3] / axis[pivot]
    design = design / np.diff(limits, axis=1).clip(1.0e-7)
    sol, _, rank, _ = np.linalg.lstsq(design @ basis, -design @ constant, rcond=1.0e-7)
    if rank != len(sol):
        return None
    plane = constant + basis @ sol
    if not translate:
        plane = np.r_[plane, 0.0]
    return plane / np.linalg.norm(plane[:3])


def spatial_folds(xy, view):
    """Split each source along its longer image extent, keeping tied pixels together."""
    side = np.zeros(len(view), bool)
    for v in np.unique(view):
        sel = view == v
        p = xy[sel]
        x = p[:, np.ptp(p, axis=0).argmax()]
        side[sel] = x > np.median(x)
    return side


def inside(center, origins, directions, limits, plane):
    if plane is None:
        return np.zeros(len(directions), bool)
    z = intersect(center, origins, directions, plane)
    return (z >= limits[:, 0]) & (z <= limits[:, 1])


def position_on_plane(center, plane, projections, pixels, tol=2.0):
    """Solve only on the fitted plane. Reject a center that breaks its own tracks."""
    from scipy.optimize import least_squares

    normal = plane[:3]
    base = center - normal * plane[3]
    basis = np.linalg.svd(normal.reshape(1, 3))[2][1:]
    p = np.asarray(projections)

    def loss(uv):
        h = p @ np.r_[base + uv @ basis, 1.0]
        return (h[:, :2] / h[:, 2:] - pixels).ravel()

    if len(p) < 2:
        return None
    sol = least_squares(loss, np.zeros(2), method="lm")
    point = base + sol.x @ basis
    if (
        not sol.success
        or (p @ np.r_[point, 1.0])[:, 2].min() <= 0
        or np.max(np.linalg.norm(loss(sol.x).reshape(-1, 2), axis=1)) > tol
    ):
        return None
    return point


def track_shift(before, after, projections):
    """Worst center displacement in registered cameras, without reading feature measurements."""
    if not len(projections):
        return np.inf
    h = projections @ np.stack((np.r_[before, 1.0], np.r_[after, 1.0]), axis=1)
    if (h[:, 2] <= 0).any() or not np.isfinite(h).all():
        return np.inf
    uv = h[:, :2] / h[:, 2:3]
    return float(np.linalg.norm(uv[:, :, 1] - uv[:, :, 0], axis=1).max())
