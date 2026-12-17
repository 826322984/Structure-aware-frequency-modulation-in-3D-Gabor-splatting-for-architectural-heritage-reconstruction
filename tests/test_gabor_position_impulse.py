import argparse
import unittest
from types import SimpleNamespace

import torch
from arguments import OptimizationParams
from utils.gabor_position_impulse import limit_xyz_innovation


class PositionImpulse(unittest.TestCase):
    def setUp(self):
        self.p = torch.nn.Parameter(torch.zeros(5, 3, dtype=torch.float64))
        self.opt = torch.optim.Adam(
            [dict(name="xyz", params=[self.p])], lr=0.01, eps=1e-15
        )
        self.model = SimpleNamespace(
            _xyz=self.p,
            optimizer=self.opt,
            track_ids=torch.tensor([17, -1, -1, -1, -1]),
        )
        self.p.grad = torch.tensor(
            [[1.0, 0.0, 0.0]] * 4 + [[0.0, 0.0, 0.0]], dtype=self.p.dtype
        )
        self.opt.step()
        self.raw = torch.tensor(
            [
                [6.0, 8.0, 0.0],
                [6.0, 8.0, 0.0],
                [0.1, 0.2, 0.1],
                [0.0, 0.0, 0.0],
                [6.0, 8.0, 0.0],
            ],
            dtype=self.p.dtype,
        )
        self.p.grad = self.raw.clone()

    def test_default_off_and_zero_steps(self):
        p = argparse.ArgumentParser()
        OptimizationParams(p)
        self.assertEqual(p.parse_args([]).gabor_xyz_impulse_rms, 0.0)
        limit_xyz_innovation(self.model, 0.0, 1)
        limit_xyz_innovation(self.model, 3.0, 0)
        self.assertTrue(torch.equal(self.raw, self.p.grad))

    def test_conserve_second_moment_and_xyz_direction(self):
        state = self.opt.state[self.p]
        v = state["exp_avg_sq"].clone()
        m = state["exp_avg"].clone()
        xyz = self.p.detach().clone()
        g = self.raw.clone()
        g[1] *= 0.3
        limit_xyz_innovation(self.model, 3.0, 1)
        torch.testing.assert_close(g, self.p.grad)
        self.opt.step()
        v = 0.999 * v + 0.001 * self.raw.square()
        m = 0.9 * m + 0.1 * g
        torch.testing.assert_close(state["exp_avg_sq"], v)
        torch.testing.assert_close(state["exp_avg"], m)
        expected = xyz - 0.01 * m / (1 - 0.9**2) / ((v / (1 - 0.999**2)).sqrt() + 1e-15)
        torch.testing.assert_close(self.p, expected)

    def test_resuming_preserves_state(self):
        import copy

        limit_xyz_innovation(self.model, 3.0, 1)
        self.opt.step()
        p = torch.nn.Parameter(self.p.detach().clone())
        opt = torch.optim.Adam([dict(name="xyz", params=[p])], lr=0.01)
        opt.load_state_dict(copy.deepcopy(self.opt.state_dict()))
        other = SimpleNamespace(_xyz=p, optimizer=opt, track_ids=self.model.track_ids)
        for model in (self.model, other):
            model._xyz.grad = 3 * self.raw
            limit_xyz_innovation(model, 3.0, 2)
            model.optimizer.step()
        self.assertTrue(torch.equal(p, self.p))

    def test_invalid(self):
        for value in [-1, float("inf"), float("nan")]:
            with self.assertRaises(ValueError):
                limit_xyz_innovation(self.model, value, 1)
