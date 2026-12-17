import unittest
import numpy as np
import torch
from utils.gabor_reprojection import intervals, pick_pair, support, ReprojectionBands
from utils.gabor_visibility import DepthVisibility
from utils.gabor_track_scale import _transfer_weight


class ReprojectionTests(unittest.TestCase):
    def test_exact_limits(self):
        # Principal ray, off-center measurement, no parallax and bad correspondence.
        a = np.array(
            [[0.0, 0.0, 2.0], [1.0, 0.0, 2.0], [0.0, 0.0, 2.0], [4.0, 0.0, 2.0]]
        )
        b = np.array(
            [[800.0, 0.0, 2.0], [800.0, 0.0, 2.0], [0.0, 0.0, 1.0], [800.0, 0.0, 2.0]]
        )
        limits, valid = intervals(a, b)
        self.assertEqual(valid.tolist(), [True, True, True, False])
        for t in limits[:2].T - 1:
            p = a[:2] + t[:, None] * b[:2]
            np.testing.assert_allclose(abs(p[:, 0] / p[:, 2]), 2.0)
        np.testing.assert_allclose(limits[2], [0.98, 1.02])

    def test_two_distinct_witnesses(self):
        angles = np.deg2rad([0, 30, 31, 0, 20, 40])
        d = np.stack((np.sin(angles), np.zeros(6), np.cos(angles)), 1)
        a, b = pick_pair(np.repeat([0, 1], 3), d, d[:, 2], np.ones(6, bool), 2)
        self.assertEqual(a.tolist(), [2, 5])
        self.assertEqual(b.tolist(), [6, 4])

    def test_empty_and_reordered_tracks(self):
        obj = ReprojectionBands.__new__(ReprojectionBands)
        obj.rows = np.array([0, 0, 0, 2, 2, 2])
        obj.views = np.tile(np.arange(3), 2)
        obj.centers = np.array([[0.0, 0, 0], [1.0, 0, 0], [-1.0, 0, 0]])
        obj.P = np.array(
            [
                np.diag([1000, 1000, 1]) @ np.column_stack((np.eye(3), -c))
                for c in obj.centers
            ]
        )
        obj.points = np.array(
            [
                [0.0, 0.0],
                [-500.0, 0.0],
                [500.0, 0.0],
                [0.0, 0.0],
                [-250.0, 0.0],
                [250.0, 0.0],
            ]
        )
        obj.stats = []
        limits = obj.build(
            0, np.array([2, 0]), np.zeros((2, 2)), np.array([4.0, 2.0]), "cpu"
        )
        np.testing.assert_allclose(
            limits.numpy(),
            [[4 * 250 / 252, 4 * 250 / 248], [2 * 500 / 502, 2 * 500 / 498]],
            rtol=1.0e-6,
        )
        self.assertEqual(
            obj.build(0, np.array([], int), np.empty((0, 2)), np.empty(0), "cpu").shape,
            (0, 2),
        )

    def test_unresolved_depth_is_neutral(self):
        z = torch.tensor([[1.90, 1.98, 2.0, 2.02]])
        ref = torch.tensor([[2.0]])
        bounds = torch.tensor([[1.99, 2.01]])
        self.assertEqual(
            support(z, ref, bounds).tolist(), [[False, False, True, False]]
        )
        a = torch.full_like(z, 0.2)
        vis = DepthVisibility(torch.nn.Parameter(torch.zeros((4, 1))))
        vis.add(torch.arange(4)[None], z, a, ref, torch.zeros(1), bounds=bounds)
        vis.loss().backward()
        self.assertEqual(vis.logits.grad[:, 0].sign().tolist(), [1, 0, -1, 0])
        tr = (1 - a).cumprod(1)
        weight = _transfer_weight(
            z > 0, z, ref, tr * a / (1 - a), a, tr, torch.zeros(1), bounds
        )
        self.assertEqual(weight.sign().tolist(), [[1, 0, -1, 0]])
