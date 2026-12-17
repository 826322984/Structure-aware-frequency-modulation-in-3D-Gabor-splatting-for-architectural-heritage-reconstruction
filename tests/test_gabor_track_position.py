import argparse
import unittest

import numpy as np
import torch

from arguments import OptimizationParams
from utils.gabor_track_position import TrackPosition, partition


class TestTrackPosition(unittest.TestCase):
    def test_opt_in(self):
        parser = argparse.ArgumentParser()
        opt = OptimizationParams(parser)
        self.assertFalse(opt.extract(parser.parse_args([])).gabor_track_position)
        self.assertTrue(
            opt.extract(
                parser.parse_args(["--gabor_track_position"])
            ).gabor_track_position
        )

    def test_unique_cameras_and_audit(self):
        row = np.array([1, 0, 0, 0, 1, 1, 1, 2, 3, 3])
        view = np.array([0, 0, 1, 0, 1, 2, 3, 2, 3, 3])
        error = np.arange(len(row), dtype=float)
        fit, test = partition(row, view, error, 4)
        np.testing.assert_array_equal(fit, [1, 2, 0, 5, 6])
        np.testing.assert_array_equal(test, [4])

    @staticmethod
    def constraint():
        # Two pinhole projections of point zero with different optical axes.
        m = torch.tensor(
            [
                [[100.0, 0, 0], [0, 100, 0], [0, 0, 1]],
                [[0.0, 0, 50], [0, 50, 0], [1, 0, 0]],
            ]
        )
        return TrackPosition(
            torch.zeros(2, 3),
            torch.tensor([0, 0]),
            m,
            torch.tensor([[0.0, 0.0, 2], [0.0, 0.0, 3]]),
        )

    def test_valid_and_unsupported_untouched(self):
        guard = self.constraint()
        xyz = torch.tensor([[0.01, 0, 0.01], [100.0, -10.0, 3]])
        original = xyz.clone()
        guard.apply(xyz)
        self.assertTrue(torch.equal(xyz, original))

    def test_project_normal_keep_tangent(self):
        guard = self.constraint()
        xyz = torch.tensor([[0.04, 0, 0.01], [0.0, 0.0, 0.0]])
        guard.apply(xyz)
        self.assertLessEqual(guard.violations(xyz)[0].max().item(), 1.0e-6)
        self.assertGreater(xyz[0, 2].item(), 0.00999)
        self.assertGreater(xyz[0, 0].item(), 0.019)
        self.assertLess(xyz[0, 0].item(), 0.021)

    def test_multiple_conflicting_views_and_moments(self):
        guard = self.constraint()
        xyz = torch.nn.Parameter(torch.zeros(2, 3))
        adam = torch.optim.Adam([xyz], lr=0.4)
        for _ in range(6):
            xyz.grad = torch.ones_like(xyz)
            adam.step()
            before = {k: v.clone() for k, v in adam.state[xyz].items()}
            guard.apply(xyz)
            self.assertLess(guard.violations(xyz)[0].max().item(), 1.0e-5)
            for k, t in before.items():
                self.assertTrue(torch.equal(t, adam.state[xyz][k]))
        self.assertLess(xyz[1, 0].item(), -2.0)

    def test_invalid_constraints_and_changed_topology(self):
        with self.assertRaises(ValueError):
            self.constraint().apply(torch.zeros(3, 3))
        with self.assertRaises(ValueError):
            TrackPosition(
                torch.zeros(1, 3),
                torch.tensor([0]),
                torch.eye(3)[None],
                torch.zeros(1, 3),
            )
