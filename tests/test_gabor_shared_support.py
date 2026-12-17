import unittest
from argparse import ArgumentParser
from types import SimpleNamespace
import numpy as np
import torch
from arguments import OptimizationParams
from utils.gabor_shared_support import (
    feature_groups,
    training_groups,
    optical_targets,
    joint_logits,
)
from utils.gabor_seed_fit import accumulate


class SharedTests(unittest.TestCase):
    def test_off(self):
        p = ArgumentParser()
        op = OptimizationParams(p)
        self.assertFalse(op.extract(p.parse_args([])).gabor_shared_support)
        self.assertTrue(
            op.extract(p.parse_args(["--gabor_shared_support"])).gabor_shared_support
        )

    def test_groups(self):
        # A and B share 2 views, B and C share 2 others. A and C do not.
        row = np.array([0, 0, 1, 1, 1, 1, 2, 2])
        view = np.array([0, 1, 0, 1, 2, 3, 2, 3])
        xy = np.zeros((8, 2))
        for k in [np.arange(8), np.arange(7, -1, -1)]:
            np.testing.assert_array_equal(
                feature_groups(row[k], view[k], xy[k], 4), [0, 0, 2, 3]
            )

    def test_no_held_out(self):
        obs = dict(
            row=np.array([0, 0, 1, 1]),
            view=np.array([0, 1, 0, 1]),
            pos=np.array([0, 0, 1, 1]),
            names=["a", "b"],
        )
        im = {j: SimpleNamespace(xys=np.zeros((2, 2))) for j in obs["names"]}
        self.assertEqual(
            training_groups(obs, np.array([1, 1, 1, 0], bool), im, 2, "cpu").tolist(),
            [0, 1],
        )

    def test_optical_derivative(self):
        row = torch.tensor([0, 1, 2, 2], dtype=torch.int32)
        slot = torch.tensor([1, 1, 1, 4], dtype=torch.int32)
        xy = torch.tensor(
            [[0.3, 0.2], [0.4, 0.2], [0.6, 0.1], [0.5, 0.1]], dtype=torch.float64
        )
        screen = torch.full((4,), 8.0, dtype=torch.float64)
        data = (row, slot, xy, screen)
        x = torch.full((3, 3), -0.4, dtype=torch.float64, requires_grad=True)
        base = torch.full((3,), -2.0, dtype=torch.float64)
        groups = torch.tensor([0, 0, 2])
        targets = optical_targets(data, base, groups, torch.tensor([True, False]))
        self.assertEqual(targets[0].tolist(), [0, 1, 2])
        self.assertEqual(len(targets[2]), 2)
        actual = torch.zeros_like(x)
        with torch.no_grad():
            accumulate(x, base, data, 2, 8.0, actual, targets)
        a = (base + x[:, 2]).sigmoid()[row] * (
            -0.5 * (xy * (-2 * x[:, :2]).exp()[row]).sum(1)
        ).exp()
        t = -torch.log1p(-a)
        y = torch.stack([t[:2].sum(), t[2]])
        floor = targets[2]
        loss = -torch.log(1 - (-torch.stack([t[:3].sum(), t[3]])).exp()).sum()
        loss = loss + (y - floor + floor * torch.log(floor / y)).sum()
        loss.backward()
        torch.testing.assert_close(x.grad, actual)

    def test_no_overlap(self):
        start = torch.zeros(3)
        updated = torch.ones(3)
        r = torch.arange(3)
        value, _ = joint_logits(
            start, updated, torch.tensor([0, 0, 2]), r, r, torch.ones(3), r >= 0
        )
        torch.testing.assert_close(value, updated)
        value, _ = joint_logits(start, updated, r, r, r, torch.ones(3), r >= 0)
        torch.testing.assert_close(value, updated)

    def test_shared_budget(self):
        start = torch.full((2,), 0.1).logit()
        ids = torch.arange(2)
        group = torch.zeros(2, dtype=torch.long)
        for p in [[0.6, 0.6], [0.6, 0.1]]:
            proposal = torch.tensor(p).logit()
            adj, ratio = joint_logits(
                start,
                proposal,
                group,
                ids,
                group + 107,
                torch.ones(2),
                proposal > start,
            )
            self.assertTrue(torch.all(adj >= start))
            self.assertTrue(torch.all(adj <= proposal))
            torch.testing.assert_close(ratio, torch.full_like(ratio, 0.5))
            self.assertLess(float(adj.sigmoid().max()), 0.6)
            tau = lambda x: -torch.log1p(-x.sigmoid())
            self.assertLessEqual(
                float((tau(adj) - tau(start)).sum()),
                float((tau(proposal) - tau(start)).sum() * 0.5) + 1.0e-6,
            )

    def test_ceiling_matches_original_post_fit_rule(self):
        from utils.gabor_seed_fit import seed_ceiling
        import math

        p = ArgumentParser()
        op = OptimizationParams(p)
        self.assertFalse(op.extract(p.parse_args([])).gabor_bounded_seed_fit)
        conflict = torch.tensor([1.0, 1.0, 1.001, 1.0, 2.0])
        support = torch.tensor([1.999, 2.0, 4.0, 5.0, 3.0])
        original = torch.tensor([1.0, 3.0, 2.0, -1.0, -3.0])
        old = original.clamp_max(math.log(2.0))
        unsafe = (conflict != 1) | (support < 2)
        old[unsafe] = old[unsafe].clamp_max(0.0)
        projected = original.minimum(seed_ceiling(conflict, support))
        torch.testing.assert_close(projected, old, rtol=0.0, atol=0.0)
