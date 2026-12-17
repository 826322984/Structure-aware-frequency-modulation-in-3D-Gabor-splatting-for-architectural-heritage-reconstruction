import unittest

import torch

from utils.d25_lifecycle import boundary_lifecycle_masks, observed_mean, update_history


class D25BoundaryHistoryTests(unittest.TestCase):
    def test_zero_risk_observation_increments_denominator(self):
        accum = torch.zeros((3, 1))
        denom = torch.zeros((3, 1))
        values = torch.tensor([[0.0], [0.7], [0.0]])
        observed = torch.tensor([True, True, False])

        next_accum, next_denom = update_history(accum, denom, values, observed)

        self.assertTrue(torch.equal(next_accum, torch.tensor([[0.0], [0.7], [0.0]])))
        self.assertTrue(torch.equal(next_denom, torch.tensor([[1.0], [1.0], [0.0]])))

    def test_min_observations_gate_before_veto(self):
        risk_mean, support_mean, observed, blocked, relieved = boundary_lifecycle_masks(
            torch.tensor([[0.9], [1.6]]),
            torch.tensor([[1.0], [2.0]]),
            torch.tensor([[0.0], [0.0]]),
            torch.tensor([[1.0], [2.0]]),
            min_observations=2,
            risk_threshold=0.5,
            support_threshold=0.2,
            support_strength=1.0,
        )

        self.assertFalse(observed[0].item())
        self.assertFalse(blocked[0].item())
        self.assertTrue(observed[1].item())
        self.assertTrue(blocked[1].item())
        self.assertFalse(relieved[1].item())
        self.assertAlmostEqual(risk_mean[1].item(), 0.8)
        self.assertAlmostEqual(support_mean[1].item(), 0.0)

    def test_support_relief_requires_effective_risk_below_threshold(self):
        _, _, _, blocked, relieved = boundary_lifecycle_masks(
            torch.tensor([[1.6], [1.6]]),
            torch.tensor([[2.0], [2.0]]),
            torch.tensor([[1.2], [0.4]]),
            torch.tensor([[2.0], [2.0]]),
            min_observations=2,
            risk_threshold=0.5,
            support_threshold=0.2,
            support_strength=1.0,
        )

        self.assertFalse(blocked[0].item())
        self.assertTrue(relieved[0].item())
        self.assertTrue(blocked[1].item())
        self.assertFalse(relieved[1].item())

    def test_prune_and_append_alignment_semantics(self):
        accum = torch.tensor([[0.1], [0.9], [0.3]])
        denom = torch.tensor([[1.0], [2.0], [1.0]])
        keep = torch.tensor([True, False, True])
        pruned_accum = accum[keep]
        pruned_denom = denom[keep]
        appended_accum = torch.cat([pruned_accum, torch.zeros((2, 1))], dim=0)
        appended_denom = torch.cat([pruned_denom, torch.zeros((2, 1))], dim=0)

        mean, observed = observed_mean(appended_accum, appended_denom, min_observations=1)

        self.assertTrue(torch.equal(appended_accum[:, 0], torch.tensor([0.1, 0.3, 0.0, 0.0])))
        self.assertTrue(torch.equal(observed[:, 0], torch.tensor([True, True, False, False])))
        self.assertTrue(torch.equal(mean[:, 0], torch.tensor([0.1, 0.3, 0.0, 0.0])))


if __name__ == "__main__":
    unittest.main()
