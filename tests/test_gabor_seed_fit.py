import argparse
import unittest

import numpy as np
import torch

from arguments import OptimizationParams
from utils.gabor_seed_fit import accumulate, batches, grid_candidates, restore_grid, release_surplus, refine_native


class SeedFitTests(unittest.TestCase):
    def test_opt_in(self):
        parser = argparse.ArgumentParser()
        args = OptimizationParams(parser)
        self.assertFalse(args.extract(parser.parse_args([])).gabor_seed_fit)
        self.assertTrue(args.extract(parser.parse_args(['--gabor_seed_fit'])).gabor_seed_fit)

    def test_derivative_with_overlap_and_screen_floor(self):
        base = torch.tensor([-2., -1., -.2], dtype=torch.float64)
        delta = torch.tensor([[-.1, -.2, .1], [-.1, 0., .2], [0., 0., -.1]], dtype=base.dtype)
        row = torch.tensor([0, 1, 2, 1, 2], dtype=torch.int32)
        slot = torch.tensor([0, 1, 1, 5, 5], dtype=torch.int32)
        sq = torch.tensor([[1., 2.], [.5, 1.], [.5, .2], [1., .1], [.4, 1.]], dtype=base.dtype)
        screen = torch.tensor([10., 10., .1, 10., .1], dtype=base.dtype)
        actual = torch.zeros_like(delta)
        accumulate(delta, base, (row, slot, sq, screen), 2, 8., actual)
        delta.requires_grad_(True)
        a = (base + delta[:, 2]).sigmoid()[row]
        r = (sq * (-2 * delta[row, :2]).exp()).sum(1).minimum(screen)
        t = -torch.log1p(-a * (-.5*r).exp())
        loss = t[0] - torch.log(1 - (-t[1:3].sum()).exp()) + 4*(.9-t[3:].sum()).relu()**2
        loss.backward()
        torch.testing.assert_close(actual, delta.grad)
        self.assertEqual(float(actual[2,:2].abs().max()), 0.)

    def test_grid_repair_prefers_lower_conflict(self):
        base = torch.full((3,), -2.)
        delta = torch.zeros(3, 3)
        data = (torch.tensor([0, 1, 0, 1], dtype=torch.int32),
                torch.tensor([0, 1, 5, 5], dtype=torch.int32),
                torch.zeros(4, 2), torch.full((4,), 20.))
        cache = list(batches([(data, 2), (None, 10), (data, 2)]))
        grid, size, conflict, support = grid_candidates(cache, base)
        self.assertEqual(support.tolist(), [0., 2., 0.])
        self.assertEqual(grid[1].tolist(), [1, 1, 3, 3])
        self.assertEqual(size, 4)
        self.assertEqual(conflict.tolist(), [3., 1., 1.])
        restore_grid(delta, base, grid, size, conflict)
        self.assertGreater(delta[1,2], 0)
        torch.testing.assert_close(delta[[0,2]], torch.zeros(2, 3))
        self.assertTrue((delta[:,:2] <= 0).all())

    def test_no_reversal_even_for_unique_contributor(self):
        base = torch.full((2,), -2.)
        delta = torch.tensor([[-1., -.5, -.9], [0., 0., 0.]])
        expected = delta.clone()
        data = (torch.tensor([0], dtype=torch.int32), torch.tensor([0],dtype=torch.int32),
                torch.tensor([[.4,.1]]), torch.tensor([10.]))
        restore_grid(delta, base, data, 1, torch.ones(2))
        torch.testing.assert_close(delta, expected)
        restore_grid(delta, base, data, 1, torch.ones(2), residual=True)
        self.assertTrue((delta[0] >= expected[0]).all())
        self.assertTrue((delta[0] <= 0).all())
        torch.testing.assert_close(delta[1], expected[1])

    def test_release_surplus_accounts_for_overlapping_seeds(self):
        # Both points cover the same samples. Only one can be fully contracted.
        base = torch.full((2,), 1.)
        delta = torch.zeros(2, 3)
        fitted = torch.tensor([[-1., -1., -3.],[-1., -1., -3.]])
        data = (torch.arange(2).repeat(32), torch.arange(32).repeat_interleave(2),
                torch.zeros(64, 2), torch.full((64,), 20.))
        release_surplus(delta, fitted, base, data, 32, torch.tensor([5., 3.]),
                        np.zeros(32, dtype=int), 1)
        torch.testing.assert_close(delta[0], fitted[0])
        self.assertGreater(delta[1,2], fitted[1,2])

    def test_native_groups_retain_only_verified_subset(self):
        delta = torch.zeros(3, 3)
        fitted = -torch.ones_like(delta)
        def accept(x):
            return x[1, 0] == 0 and (x[:, 0] < 0).sum() <= 1
        n = refine_native(delta, fitted, torch.tensor([1., 5., 2.]), accept)
        self.assertEqual(n, 1)
        torch.testing.assert_close(delta[2], fitted[2])
        self.assertFalse(delta[:2].any())

    def test_satisfied_grid_preserves_fit(self):
        base = torch.full((3,), 1.)
        delta = torch.zeros(3, 3)
        delta[1, 0] = -.3
        data = (torch.tensor([0,1], dtype=torch.int32), torch.tensor([1,1],dtype=torch.int32),
                torch.tensor([[0.,0.],[.3,.3]]), torch.tensor([10.,10.]))
        old = delta.clone()
        restore_grid(delta, base, data, 2, torch.ones(3))
        torch.testing.assert_close(delta, old)
