import unittest
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]
GABOR_MODEL = REPO_ROOT / "scene" / "gabor_model.py"


class CheckpointPlyCompatibilityStaticTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.source = GABOR_MODEL.read_text(encoding="utf-8")

    def test_d25_checkpoint_schema_is_appended_as_dict(self):
        self.assertIn('"schema": "gabor_d25_boundary_history_v1"', self.source)
        self.assertIn('"boundary_risk_accum": self.boundary_risk_accum', self.source)
        self.assertIn('"boundary_support_denom": self.boundary_support_denom', self.source)

    def test_empty_hybrid_tail_compat_and_nonempty_tail_fail_fast(self):
        self.assertIn("Ignoring empty archived Hybrid checkpoint state", self.source)
        self.assertIn("unsupported non-empty Hybrid", self.source)
        self.assertIn("raise ValueError", self.source)

    def test_ply_rest2_uses_own_prefix_and_metadata(self):
        self.assertIn("f_rest2 = self._features_rest2", self.source)
        self.assertIn('p.name.startswith("f_rest2_")', self.source)
        self.assertIn("active_sh_degree=", self.source)
        self.assertIn("gabor_schema=gabor_ply_v2", self.source)
        self.assertIn("Legacy file has no active_sh_degree metadata", self.source)

    def test_pure_gabor_default_does_not_reenable_hybrid_state(self):
        self.assertNotIn("_point_type", self.source)
        self.assertNotIn("_gaussian_features_dc", self.source)
        self.assertNotIn("_gaussian_features_rest", self.source)


if __name__ == "__main__":
    unittest.main()
