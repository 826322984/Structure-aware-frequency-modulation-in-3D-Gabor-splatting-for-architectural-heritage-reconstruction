import unittest
import numpy as np
from scipy.spatial.transform import Rotation
from utils.gabor_tangent import (
    fit_plane,
    inside,
    tilt,
    estimate,
    position_on_plane,
    witness,
    center_region,
    spatial_folds,
)


class TangentTest(unittest.TestCase):
    def setUp(self):
        self.cam = np.zeros((6, 3))
        self.d = np.array([[i, j, 1.0] for i in (-0.2, 0, 0.2) for j in (-0.2, 0.2)])
        self.b = np.tile([1.999, 2.001], (6, 1))
        self.center = np.array([0.0, 0.0, 2.0])
        self.P = np.array(
            [
                [[1000, 0, 0, 0], [0, 1000, 0, 0], [0, 0, 1, 0]],
                [[1000, 0, 0, -500], [0, 1000, 0, 0], [0, 0, 1, 0]],
            ],
            float,
        )
        self.obs = np.array([[0.0, 0.0], [-250.0, 0.0]])

    def test_direction_and_offset(self):
        args = (self.cam, self.d, self.b)
        for shift in (0.0, 0.1):
            c = self.center + [0.0, 0.0, shift]
            for move in (False, True):
                p = fit_plane(c, *args, translate=move)
                self.assertEqual(p is None, not move and shift != 0)
                if p is not None:
                    self.assertTrue(inside(c, *args, p).all())
                ls = estimate(c, *args, translate=move)
                self.assertEqual(inside(c, *args, ls).all(), move or shift == 0)

    def test_opposite_views_and_contradiction(self):
        cam = np.vstack((self.cam, self.cam + [0.0, 0.0, 4.0]))
        d = np.vstack((self.d, -self.d))
        b = np.vstack((self.b, self.b))
        self.assertIsNotNone(fit_plane(self.center, cam, d, b))
        b[6, 0:2] += 1.0
        self.assertIsNone(fit_plane(self.center, cam, d, b, translate=True))

    def test_reprojection_witness(self):
        for shift in (0.005, 0.2):
            c = self.center + [0.0, 0.0, shift]
            obs = self.obs.copy()
            obs[1, 0] = -500 / c[2]
            poly = center_region(c, self.P, obs, 2.0)
            point = witness(c, poly, self.cam, self.d, self.b)
            self.assertEqual(point is not None, shift < 0.01)
            plane = estimate(c, self.cam, self.d, self.b, translate=True)
            pos = position_on_plane(c, plane, self.P, obs)
            self.assertEqual(pos is not None, shift < 0.01)
            if point is not None:
                self.assertLess(abs(point[2] - 2), 0.00101)

    def test_normal_alignment_preserves_quaternion_norm(self):
        q = np.array([-0.1, 0.3, -0.1, 0.1])
        n = np.array([1.0, 0.0, 0.0])
        m = tilt(q, n)
        self.assertAlmostEqual(np.linalg.norm(m), np.linalg.norm(q))
        self.assertAlmostEqual(
            abs(Rotation.from_quat(np.roll(m, -1)).as_matrix()[:, 2] @ n), 1.0
        )

    def test_spatial_split(self):
        xy = np.array([[1, 2], [2, 2], [3, 2], [4, 2], [5, 6], [5, 6], [5, 9], [5, 10]])
        a = spatial_folds(xy, np.repeat([3, 6], 4))
        np.testing.assert_array_equal(a, [0, 0, 1, 1, 0, 0, 1, 1])

    def test_invalid_bounds(self):
        with self.assertRaises(ValueError):
            fit_plane(self.center, self.cam, self.d, self.b[:, ::-1])

    def test_track_shift(self):
        from utils.gabor_tangent import track_shift

        self.assertAlmostEqual(
            track_shift(self.center, self.center + [0.002, 0.0, 0.0], self.P), 1.0
        )
        self.assertTrue(np.isinf(track_shift(self.center, -self.center, self.P)))
