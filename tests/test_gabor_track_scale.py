import argparse
import unittest

import torch
from arguments import OptimizationParams
from utils.gabor_track_scale import DirectionalVotes, Votes, correct, _response


class TestDirection(unittest.TestCase):
    def setUp(self):
        self.centers = {
            k: torch.tensor([x, 0.0, 1.0])
            for k, x in enumerate([0.0, 0.01, 0.09, 1.0, 0.05])
        }
        self.v = DirectionalVotes(torch.zeros(1, 3), self.centers, window=3)
        self.score = torch.tensor([[1.0, -1.0, 2.0]])
        self.support = torch.tensor([[-3.0, -3.0, 0.0]])

    def test_near_duplicate_and_distant_views(self):
        for k in (0, 0, 1, 3):
            self.assertFalse(self.v.add(k, self.score).any())

    def test_distant_support_and_same_direction_support(self):
        self.v.add(0, self.score)
        self.v.add(3, self.support)
        self.assertEqual(self.v.add(2, self.score).tolist(), [[True, False]])
        self.assertEqual(self.v.extra_steps.tolist(), [[1, 0]])
        self.assertFalse(self.v.add(4, self.support).any())

    def test_nearby_support_veto(self):
        self.v.add(0, self.score)
        self.v.add(2, self.score)
        self.assertFalse(self.v.add(4, self.support).any())

    def test_expiry_and_replacement(self):
        self.v.add(0, self.score)
        self.v.add(2, self.score)
        self.assertFalse(self.v.add(2, self.support).any())
        self.v.add(2, self.score)
        self.assertTrue(self.v.add(3, self.support).any())
        self.assertFalse(self.v.add(1, torch.zeros_like(self.score)).any())

    def test_direction_is_relative_to_each_point(self):
        v = DirectionalVotes(
            torch.tensor([[0.0, 0.0, 0.0], [0.0, 0.0, -10.0]]), self.centers
        )
        v.add(0, self.score.repeat(2, 1))
        self.assertEqual(
            v.add(2, self.score.repeat(2, 1))[:, 0].tolist(), [True, False]
        )


class TestTrackScale(unittest.TestCase):
    def test_opt_in(self):
        parser = argparse.ArgumentParser()
        p = OptimizationParams(parser)
        self.assertFalse(p.extract(parser.parse_args([])).gabor_track_direction)
        self.assertFalse(p.extract(parser.parse_args([])).gabor_track_all_rays)
        self.assertTrue(
            p.extract(parser.parse_args(["--gabor_track_all_rays"])).gabor_track_all_rays
        )
        self.assertFalse(p.extract(parser.parse_args([])).gabor_track_scale)
        self.assertTrue(
            p.extract(parser.parse_args(["--gabor_track_scale"])).gabor_track_scale
        )

    def test_distinct_views_required_and_expire(self):
        votes = Votes(torch.zeros(1, 2), window=2)
        score = torch.tensor([[1.0, -2.0, 2.0]])
        self.assertFalse(votes.add("a", score).any())
        self.assertFalse(votes.add("a", score).any())
        self.assertEqual(votes.add("b", score).tolist(), [[True, False]])
        self.assertFalse(votes.add("c", torch.zeros_like(score)).any())

    def test_surface_evidence_offsets_front(self):
        votes = Votes(torch.zeros(1, 2))
        votes.add(1, torch.tensor([[1.0, 1.0, 2.0]]))
        votes.add(2, torch.tensor([[1.0, 1.0, 2.0]]))
        self.assertEqual(
            votes.add(3, torch.tensor([[-3.0, -1.0, 0.0]])).tolist(), [[False, True]]
        )

    def test_plane_response_and_non_voting_cases(self):
        s = torch.ones(8, 2)
        s[0, 0] = 2
        s[-1] = float("nan")
        z = torch.tensor([8.0, 10.0, 11.0, 8.0, 8.0, 8.0, 0.1, 0.0])
        plane = torch.ones(8, dtype=torch.bool)
        plane[3] = False
        mass = torch.ones(8) * 0.125
        mass[4] = 0
        alpha = torch.ones(8) * 0.25
        alpha[5] = 0.99
        grad, mask = _response(s, plane, z, torch.full_like(z, 10.0), mass, alpha)
        self.assertEqual(mask.tolist(), [True] + [False] * 7)
        self.assertEqual(grad[:2].tolist(), [[0.5, 0.125], [-0.125, -0.125]])
        self.assertTrue(torch.equal(grad[2:], torch.zeros_like(grad[2:])))

    def test_keep_shrink_and_unblocked_growth(self):
        a = torch.tensor([[-3.0, -4.0], [-1.0, -2.0]])
        b = a + torch.tensor([[0.1, -0.2], [0.3, 0.4]])
        result = correct(a, b, torch.tensor([[True, True], [False, True]]))
        self.assertTrue(torch.equal(result, torch.tensor([[-3.0, -4.2], [-0.7, -2.0]])))

    def test_recover_only_previous_growth(self):
        seed = torch.zeros(2, 2)
        prev = torch.tensor([[0.1, 0.002], [-0.01, 0.1]])
        proposed = prev + 0.003
        result = correct(
            prev, proposed, torch.tensor([[True, True], [True, False]]), seed, 0.005
        )
        torch.testing.assert_close(result, torch.tensor([[0.095, 0.0], [-0.01, 0.103]]))
        # A larger contraction from Adam must survive the correction.
        result = correct(
            prev, prev - 0.02, torch.ones_like(prev, dtype=torch.bool), seed, 0.005
        )
        self.assertTrue(torch.equal(result, prev - 0.02))

    def test_full_and_sampled_decisions_share_one_adam_proposal(self):
        seed = torch.tensor([[-2.0, -3.0]])
        prev = seed + torch.tensor([[0.2, 0.15]])
        proposal = prev + 0.002
        flags = torch.tensor([[[False, False]], [[False, True]]])
        choice = correct(prev, proposal, flags, seed, 0.005)
        torch.testing.assert_close(choice[0], proposal)
        torch.testing.assert_close(choice[1, 0, 1], prev[0, 1] - 0.005)
        torch.testing.assert_close(choice[1, 0, 0], proposal[0, 0])

    def test_initial_oversize_is_not_repaired_by_growth_recovery(self):
        seed = torch.tensor([[-2.0, -3.0]])
        prev = seed - torch.tensor([[0.0, 0.1]])
        blocked = torch.ones_like(seed, dtype=torch.bool)
        torch.testing.assert_close(
            correct(prev, prev + 0.002, blocked, seed, 0.005), prev
        )
