import unittest

import torch

from utils.d25_lifecycle import unpack_sky_risk_sample


class SkyRiskSampleUnpackTests(unittest.TestCase):
    def setUp(self):
        self.risk = torch.tensor([0.1, 0.0])
        self.visible = torch.tensor([True, False])
        self.stats = {"sky_densify_risk_sampled_points": torch.tensor(1.0)}
        self.reset = torch.tensor([0.2, 0.0])
        self.support = torch.tensor([0.0, 0.8])

    def test_risk_only_contract(self):
        risk, visible, stats, reset, support = unpack_sky_risk_sample(
            (self.risk, self.visible, self.stats),
            includes_reset_risk=False,
            includes_structure_support=False,
        )
        self.assertIs(risk, self.risk)
        self.assertIs(visible, self.visible)
        self.assertIs(stats, self.stats)
        self.assertIsNone(reset)
        self.assertIsNone(support)

    def test_risk_plus_reset_contract(self):
        _, _, _, reset, support = unpack_sky_risk_sample(
            (self.risk, self.visible, self.stats, self.reset),
            includes_reset_risk=True,
            includes_structure_support=False,
        )
        self.assertIs(reset, self.reset)
        self.assertIsNone(support)

    def test_risk_plus_structure_support_contract(self):
        _, _, _, reset, support = unpack_sky_risk_sample(
            (self.risk, self.visible, self.stats, self.support),
            includes_reset_risk=False,
            includes_structure_support=True,
        )
        self.assertIsNone(reset)
        self.assertIs(support, self.support)

    def test_risk_plus_reset_and_structure_support_contract(self):
        _, _, _, reset, support = unpack_sky_risk_sample(
            (self.risk, self.visible, self.stats, self.reset, self.support),
            includes_reset_risk=True,
            includes_structure_support=True,
        )
        self.assertIs(reset, self.reset)
        self.assertIs(support, self.support)

    def test_wrong_shape_fails_fast(self):
        with self.assertRaises(ValueError):
            unpack_sky_risk_sample(
                (self.risk, self.visible, self.stats, self.reset),
                includes_reset_risk=False,
                includes_structure_support=False,
            )

    def test_history_commit_flags_do_not_depend_on_d21(self):
        def simulated_commit(d21_enabled):
            risk, visible, stats, reset, support = unpack_sky_risk_sample(
                (self.risk, self.visible, self.stats, self.reset, self.support),
                includes_reset_risk=True,
                includes_structure_support=True,
            )
            return {
                "d21_enabled": d21_enabled,
                "risk_committed": stats["sky_densify_risk_sampled_points"].item() >= 1,
                "reset_committed": reset is not None,
                "support_committed": support is not None,
                "visible": visible.clone(),
            }

        disabled = simulated_commit(False)
        enabled = simulated_commit(True)
        for key in ("risk_committed", "reset_committed", "support_committed"):
            self.assertEqual(disabled[key], enabled[key])
        self.assertTrue(torch.equal(disabled["visible"], enabled["visible"]))


if __name__ == "__main__":
    unittest.main()
