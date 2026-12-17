import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import torch

from scene.gabor_model import GaborModel
from train import validate_w06_subject_densify_configuration
from utils.loss_utils import sample_subject_prior_for_gabors


class W06B1SubjectDensificationTests(unittest.TestCase):
    def test_subject_sampler_normalizes_authored_map_floor_and_ceiling(self):
        gabors = SimpleNamespace(
            get_xyz=torch.tensor([
                [-1.0, -1.0, 0.0],
                [0.0, -1.0, 0.0],
                [1.0, -1.0, 0.0],
            ])
        )
        camera = SimpleNamespace(full_proj_transform=torch.eye(4))
        raw_subject_map = torch.tensor([
            [0.12, 0.56, 1.00],
            [0.12, 0.56, 1.00],
        ])

        sampled, visible, stats = sample_subject_prior_for_gabors(
            gabors,
            camera,
            torch.tensor([True, True, True]),
            raw_subject_map,
            min_pixels=1,
            map_floor=0.12,
            map_ceiling=1.0,
        )

        self.assertTrue(torch.equal(visible, torch.tensor([True, True, True])))
        self.assertTrue(torch.allclose(sampled, torch.tensor([0.0, 0.5, 1.0]), atol=1e-6))
        self.assertEqual(stats["w06_subject_sampled_points"].item(), 2.0)

    def test_gradient_weights_scale_only_the_accumulated_numerator(self):
        model = GaborModel(0)
        model.xyz_gradient_accum = torch.zeros((3, 1))
        model.denom = torch.zeros((3, 1))
        viewspace_points = torch.zeros((3, 3), requires_grad=True)
        viewspace_points.grad = torch.tensor([
            [3.0, 4.0, 0.0],
            [0.0, 3.0, 4.0],
            [6.0, 8.0, 0.0],
        ])
        selected = torch.tensor([True, True, False])

        model.add_densification_stats(
            viewspace_points,
            selected,
            gradient_weights=torch.tensor([0.25, 2.0, 0.5]),
        )

        self.assertTrue(torch.allclose(model.xyz_gradient_accum[:, 0], torch.tensor([1.25, 10.0, 0.0])))
        self.assertTrue(torch.equal(model.denom[:, 0], torch.tensor([1.0, 1.0, 0.0])))

    def test_w06_preflight_requires_valid_map_mode_weights_and_caps(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            maps_dir = root / "maps"
            maps_dir.mkdir()
            dataset = SimpleNamespace(source_path=str(root), weight_maps="maps", weight_map_scale=1.0)
            opt = SimpleNamespace(
                w06_subject_densify=True,
                w06_subject_densify_mode="gradient_scale",
                w06_subject_densify_map_floor=0.12,
                w06_subject_densify_map_ceiling=1.0,
                w06_subject_densify_background_weight=0.25,
                w06_subject_densify_subject_weight=2.0,
                w06_subject_densify_min_pixels=64,
                w06_subject_densify_min_points=16,
                w06_subject_densify_start_iter=500,
                w06_subject_densify_warmup_iters=1000,
                w06_subject_densify_warmup_schedule="linear",
                densification_interval=100,
                densify_from_iter=500,
                densify_until_iter=7000,
                safe_stop=True,
                save_on_safe_stop=True,
                max_points=100000,
                max_gpu_mem_gb=8.0,
                max_total_points=100000,
                max_new_points_per_densify=1000,
                max_point_growth_per_densify=1000,
                max_point_growth_ratio_per_densify=0.0,
            )
            camera = SimpleNamespace(
                image_name="view_000",
                loss_weight_map=torch.tensor([[0.12, 1.0]]),
            )

            validate_w06_subject_densify_configuration(dataset, opt, [camera])

            opt.w06_subject_densify_subject_weight = 2.1
            with self.assertRaisesRegex(ValueError, "subject weight"):
                validate_w06_subject_densify_configuration(dataset, opt, [camera])

            opt.w06_subject_densify_subject_weight = 2.0
            opt.w06_subject_densify_mode = "unsupported"
            with self.assertRaisesRegex(ValueError, "gradient_scale"):
                validate_w06_subject_densify_configuration(dataset, opt, [camera])

            opt.w06_subject_densify_mode = "gradient_scale"
            opt.max_new_points_per_densify = 0
            with self.assertRaisesRegex(ValueError, "max_new_points_per_densify"):
                validate_w06_subject_densify_configuration(dataset, opt, [camera])


if __name__ == "__main__":
    unittest.main()
