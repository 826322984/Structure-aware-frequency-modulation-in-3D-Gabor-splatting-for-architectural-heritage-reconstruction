import argparse
import unittest
from types import SimpleNamespace
from unittest.mock import patch
from pathlib import Path
import tempfile

import numpy as np
import torch

from arguments import OptimizationParams
from utils.gabor_surface_scale import (
    _choose,
    _filter_broad_changes,
    _support_options,
    _coverage_share,
)
from utils.gabor_track_scale import TrackScale, _revisit_axes, correct


class TestTrackSupport(unittest.TestCase):
    def test_default_off(self):
        parser = argparse.ArgumentParser()
        opt = OptimizationParams(parser).extract(parser.parse_args([]))
        self.assertFalse(opt.gabor_track_support)
        self.assertFalse(opt.gabor_track_support_refresh)
        self.assertFalse(opt.gabor_track_support_density)
        self.assertFalse(opt.gabor_track_support_blend)

    def test_fractional_budget_never_exceeds_proposal(self):
        gain = torch.tensor([-1.0, 0.0, 1.0, 1.0, 1.0])
        cost = torch.tensor([0.0, 0.0, 0.0, 1.0, 3.0])
        share = _coverage_share(gain, cost)
        torch.testing.assert_close(share, torch.tensor([0.0, 0.0, 1.0, 0.5, 0.25]))
        ratio = torch.exp(share * np.log(0.5))
        self.assertTrue(((ratio >= 0.5) & (ratio <= 1.0)).all())

    def test_full_frame_cost_filters_only_budgeted_proposals(self):
        chosen = np.array([-1, 1, 0, 0])
        gain = np.array([[3.0, 3.0], [4.0, 1.0], [1.0, 0.0], [2.0, 0.0]])
        cost = np.array([[0.0, 0.0], [0.0, 2.0], [1.0, 0.0], [1.0, 0.0]])
        filtered, before = _filter_broad_changes(chosen, gain, cost)
        np.testing.assert_array_equal(before, [1, 2, 3])
        np.testing.assert_array_equal(filtered, [-1, -1, -1, 0])
        np.testing.assert_array_equal(chosen, [-1, 1, 0, 0])

    def test_joint_minimum_dominates_axis_choices(self):
        options = _support_options(torch.ones(2))
        self.assertTrue((options >= options[:, -1:]).all())
        self.assertTrue((options <= 1).all())
        self.assertTrue((options > 0).all())
        self.assertTrue((options[..., 0] != options[..., 1]).any())

    def test_budget_applies_to_high_conflict_and_shared_rays(self):
        costs = [(np.array([0]), np.array([[0.06]])) for _ in range(2)]
        choices, counts = _choose(
            np.array([[2.0], [3.0]]),
            costs,
            [np.array([0.1])],
            100,
            prioritize_conflict=True,
        )
        np.testing.assert_array_equal(choices, [-1, 0])
        self.assertEqual(counts[0], 0)

    def test_revisit_only_missed_axes_with_live_history(self):
        initial = torch.zeros(2, 2)
        target = torch.full_like(initial, -0.5)
        previous = torch.tensor([[-0.1, -0.7], [-0.2, -0.1]])
        limits = torch.tensor([[0.0, 0.0], [-0.3, 0.0]])
        steps = torch.tensor([[10, 10], [10, 0]])
        eligible = _revisit_axes(initial, previous, limits, target, steps)
        self.assertEqual(eligible.tolist(), [[True, False], [False, False]])

    def test_recovery_below_seed_needs_conflict_and_respects_limit(self):
        previous = torch.tensor([[-0.3, -0.3]])
        limit = torch.tensor([[-0.302, -0.6]])
        proposal = previous + 0.001
        blocked = torch.tensor([[True, False]])
        torch.testing.assert_close(
            correct(previous, proposal, blocked, limit, 0.005),
            torch.tensor([[-0.302, -0.299]]),
        )
        torch.testing.assert_close(
            correct(previous, previous - 0.1, blocked, limit, 0.005), previous - 0.1
        )

    def test_refresh_is_one_time_and_never_overwrites_parameters(self):
        tracker = TrackScale.__new__(TrackScale)
        tracker.rays = {}
        tracker.initial = torch.zeros(1, 2)
        tracker.previous = tracker.initial.clone()
        tracker.recovery_target = tracker.initial.clone()
        tracker.votes = SimpleNamespace(origin=None, local_steps=torch.tensor([[1, 0]]))
        model = SimpleNamespace(_scaling=tracker.previous.clone())
        tracker.refresh = (model, [], "", set())
        with tempfile.TemporaryDirectory() as folder, patch(
            "utils.gabor_surface_scale.initialize_surface_scales",
            return_value=torch.full((1, 2), -0.5),
        ):
            tracker.out = Path(folder)
            tracker.refresh_support(3)
            self.assertIsNone(tracker.refresh)
            torch.testing.assert_close(model._scaling, tracker.initial)
            torch.testing.assert_close(
                tracker.recovery_target, torch.tensor([[-0.5, 0.0]])
            )
