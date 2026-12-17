import argparse
import math
import unittest
from unittest.mock import patch
from types import SimpleNamespace

import torch

from arguments import OptimizationParams
from utils.gabor_visibility import DepthVisibility, initial_change, coverage_risk, _backoff


class TestVisibility(unittest.TestCase):
    def test_off_by_default(self):
        parser = argparse.ArgumentParser()
        params = OptimizationParams(parser)
        self.assertEqual(params.extract(parser.parse_args([])).gabor_visibility_weight, 0.)

    def test_group_probability_across_chunks(self):
        logits = torch.nn.Parameter(torch.tensor([[-1.], [-2.], [0.], [.5]]))
        seen = torch.zeros_like(logits, dtype=torch.bool)
        visibility = DepthVisibility(logits, seen)
        rows = torch.tensor([[0, 1, 2, 3], [2, 3, 0, 1]])
        z = torch.tensor([[1., 2., 2., 4.], [2., 4., 1., 2.]])
        kernel = torch.tensor([[.7, .4, .1, .6], [.4, .2, .5, .9]])
        a = logits[:, 0].sigmoid()[rows] * kernel
        with torch.no_grad():
            for i in range(2):
                visibility.add(rows[i:i+1], z[i:i+1], a[i:i+1], torch.tensor([[2.]]), torch.zeros(1))
            loss = visibility.loss()
        expected = -torch.log((1-a[0, 0]) * (1-(1-a[0, 1])*(1-a[0, 2])))
        expected -= torch.log((1-a[1, 2]) * (1-(1-a[1, 0])*(1-a[1, 3])))
        expected = expected / 2
        torch.testing.assert_close(loss, expected)
        torch.testing.assert_close(torch.autograd.grad(loss, logits)[0],
                                   torch.autograd.grad(expected, logits)[0])
        self.assertEqual(seen.flatten().tolist(), [True, False, False, False])

    def test_missing_receiver_bad_replay_and_clamp(self):
        logits = torch.nn.Parameter(torch.zeros(2, 1))
        vis = DepthVisibility(logits)
        vis.add(torch.tensor([[0, 1]] * 4), torch.tensor([[1., 3.], [1., 2.], [1., 2.], [1., 2.]]),
                torch.tensor([[.2, .4], [.2, .4], [.2, .4], [.99, .99]]),
                torch.tensor([[2.], [2.], [0.], [2.]]), torch.tensor([0., .003, 0., 0.]))
        self.assertEqual(int(vis.count[0]), 1)
        vis.loss().backward()
        self.assertFalse(logits.grad.any())

    def test_empty(self):
        logits = torch.nn.Parameter(torch.zeros(2, 1))
        for add in (False, True):
            vis = DepthVisibility(logits)
            if add:
                vis.add(torch.tensor([[0, 1]]), torch.ones(1, 2), torch.zeros(1, 2),
                        torch.ones(1, 1), torch.zeros(1))
            vis.loss().backward()
            self.assertFalse(logits.grad.any())

    def test_multiview_and_conflict(self):
        move = initial_change(torch.tensor([2., 2., 2., 0., 0.]), torch.tensor([0., 0., 0., 1., 2.]),
                              torch.tensor([1, 2, 2, 0, 0]), torch.tensor([0, 0, 0, 2, 1]),
                              torch.tensor([False, False, True, True, True]))
        torch.testing.assert_close(move, torch.tensor([0., 1., 0., -1., 0.]) * math.log(2.))

    def test_selective_backoff(self):
        before = torch.ones(8)
        self.assertEqual(coverage_risk(before, before - torch.tensor([.016] + [0.] * 7)).sum(), 1)
        self.assertTrue(coverage_risk(before, before - .005).all())
        base = torch.zeros(3, 1)
        move = torch.tensor([[-.5], [-.5], [.1]])
        logits = move.clone()
        def draw(cam):
            return {'rend_alpha': torch.tensor([[[.51 if logits[0] == 0 else .45, .6]]])}

        def hits(frame, cam, xy, n):
            self.assertEqual(xy.tolist(), [[0, 0]])
            yield None, torch.tensor([[0, 1, 2]]), None, None, None, None, None, torch.tensor([[.1, 0., .1]])

        with patch('utils.gabor_track_scale._ray_hits', hits):
            affected = _backoff(logits, base, move, [SimpleNamespace()], torch.tensor([True]), draw)
        self.assertEqual(affected.flatten().tolist(), [True, False, False])
        torch.testing.assert_close(logits, move)
