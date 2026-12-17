import argparse
import struct
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from arguments import OptimizationParams
from utils.gabor_surface_scale import _choose, _ratios, _rays, _references, _tracks


class TestSurfaceScale(unittest.TestCase):
    def test_default_disabled(self):
        parser = argparse.ArgumentParser()
        opt = OptimizationParams(parser)
        self.assertFalse(opt.extract(parser.parse_args([])).gabor_surface_scale)
        self.assertTrue(opt.extract(parser.parse_args(["--gabor_surface_scale"])).gabor_surface_scale)

    def test_tracks_require_same_coordinates_in_same_order(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "points3D.bin"
            with path.open("wb") as stream:
                stream.write(struct.pack("<Q", 2))
                for i in (1, 2):
                    stream.write(struct.pack("<QdddBBBdQii", 17 * i, i, 0.0, 1.0, 0, 0, 0, 0.5, 1, 1, 7))
            xyz = np.array([[1.0, 0.0, 1.0], [2.0, 0.0, 1.0]])
            np.testing.assert_array_equal(_tracks(path, xyz)[0], [17, 34])
            with self.assertRaises(ValueError):
                _tracks(path, xyz[::-1])

    def test_independent_axes_and_degenerate_projection(self):
        plane = torch.diag(torch.tensor([20.0, 20.0, 2.0]))
        m = torch.stack([plane, torch.zeros_like(plane)])
        uv = torch.tensor([[0.0, 0.0], [10.0, 0.0], [0.0, 10.0]])
        z, d = _rays(m, uv, torch.full((2,), 0.1), _ratios(torch.full((2,), 0.25)))
        self.assertTrue(torch.isfinite(d).all())
        self.assertTrue((z[0] == 2.0).all())
        self.assertFalse(d[1].any())
        self.assertFalse(d[0, 0].any())
        self.assertGreater(float(d[0, 1, 0]), 0.0)
        self.assertEqual(float(d[0, 1, 1]), 0.0)
        self.assertEqual(float(d[0, 2, 0]), 0.0)
        self.assertTrue((d <= d[:, :, -1:]).all())

    def test_overlapping_proposals_share_one_grid_budget(self):
        # At 100 samples no crossing is allowed. Two individually safe
        # proposals on the same ray would together exhaust its margin.
        costs = [(np.array([0]), np.array([[0.06]])) for _ in range(2)]
        choices, counts = _choose(np.array([[2.0], [1.0]]), costs, [np.array([0.1])], 100)
        np.testing.assert_array_equal(choices, [0, -1])
        self.assertEqual(counts[0], 0)

    def test_no_positive_gain_keeps_seed(self):
        empty = (np.empty(0, dtype=int), np.empty((0, 2)))
        choices, _ = _choose(np.array([[-2.0, 0.0], [1.0, 2.0]]), [empty, empty], [np.array([])], 100)
        np.testing.assert_array_equal(choices, [-1, 1])

    def test_filter_observations_before_scoring(self):
        ids = np.array([4, 5, 6, 7, 9])
        xyz = np.array([[0, 0, 1], [0, 0, 1], [0, 0, 1], [1, 0, 1], [0, 0, 1]], float)
        im = SimpleNamespace(
            qvec=[1, 0, 0, 0],
            tvec=np.zeros(3),
            point3D_ids=ids,
            xys=np.array([[5, 5], [5, 5], [5, 5], [15, 5], [9, 5]], float),
        )
        cam = SimpleNamespace(image_width=10, image_height=10)
        intr = SimpleNamespace(width=10, height=10, model="PINHOLE", params=np.array([10, 10, 5, 5]))
        uv, z = _references(
            im,
            intr,
            np.arange(5),
            xyz,
            np.array([4, 3, 2, 5, 3]),
            np.zeros(5),
            cam,
            np.random.default_rng(1),
        )
        self.assertEqual(len(uv), 1)
        self.assertEqual(z[0], 1.0)


if __name__ == "__main__":
    unittest.main()
