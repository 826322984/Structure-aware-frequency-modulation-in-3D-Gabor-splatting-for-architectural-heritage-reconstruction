import unittest
import numpy as np
from utils.gabor_footprint import bounds, decide, select_axes


class FootprintTest(unittest.TestCase):
    def test_interval_matches_projection(self):
        rng = np.random.default_rng(8)
        for _ in range(50):
            ray = rng.normal(size=3)
            ray[2] = 1.0
            center = rng.normal(size=3) * 0.2
            partners = []
            good = np.ones(601, bool)
            z = np.linspace(1.5, 3.0, 601)
            for ref in (2.01, 2.02):
                p = np.diag([950.0, 980.0, 1.0]) @ np.column_stack(
                    (np.eye(3), rng.normal(size=3) * 0.2)
                )

                def uv(depth):
                    pts = center + ray * depth[:, None]
                    q = pts @ p[:, :3].T + p[:, 3]
                    return q[:, :2] / q[:, 2:]

                good &= np.linalg.norm(uv(z) - uv(np.array([ref])), axis=1) <= 2
                partners.append((p, ref))
            lo, hi = bounds(ray, center, partners)
            np.testing.assert_array_equal((z >= lo) & (z <= hi), good)

    def test_mixed_unknown_and_confident(self):
        def hit(row, px, effect):
            return dict(row=row, min_px=px, max_px=px, gain_a=effect, gain_b=effect)

        s = decide(
            [hit(0, 1, 0.3), hit(1, 1, 0.3), hit(2, 6, -0.1)] * 2 + [hit(1, 4, -0.2)], 4
        )
        self.assertEqual(s["approved"].tolist(), [True, False, False, False])
        self.assertEqual(s["rejected"].tolist(), [False, False, True, False])

    def test_no_cross_view_compensation(self):
        gain = np.zeros((2, 3, 2, 2))
        gain[0, 2] = 0.4
        gain[1, 2] = -0.01
        gain[:, 1] = 0.01
        count = np.ones((2, 3, 2))
        self.assertEqual(
            select_axes(gain, count, np.array([True, False])).tolist(), [1, 0]
        )
        count[0, 1] = 0
        self.assertEqual(
            select_axes(gain, count, np.array([True, False])).tolist(), [0, 0]
        )

    def test_require_direct_camera_support(self):
        from utils.gabor_footprint import supported_axes

        gain = np.zeros((2, 2, 3, 2))
        gain[0, 1] = 0.1
        count = np.zeros((2, 2, 3), int)
        count[0, 1] = 3
        count[1, 1, 1] = 2
        seen = np.array([[1, 1, 1], [1, 1, 0]], bool)
        ids = supported_axes(gain, count, seen, np.ones(3, bool))
        self.assertEqual(ids.tolist(), [0, 1, 1])
