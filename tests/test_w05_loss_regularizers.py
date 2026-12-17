import math
import unittest
from argparse import ArgumentParser
from types import SimpleNamespace

import torch

from arguments import OptimizationParams
from train import (
    apply_dist_structure_protection,
    build_dist_structure_protect_map,
    build_regularizer_mask,
    reduce_regularizer_map,
    scheduled_weight,
    validate_total_loss_regularizer_configuration,
)


class W05LossRegularizerTests(unittest.TestCase):
    def test_default_arguments_preserve_original_regularizer_boundaries(self):
        parser = ArgumentParser()
        opt = OptimizationParams(parser)
        args = opt.extract(parser.parse_args([]))

        self.assertEqual(args.dist_start_iter, 3001)
        self.assertEqual(args.dist_warmup_iters, 0)
        self.assertEqual(args.dist_warmup_schedule, "linear")
        self.assertEqual(args.dist_mask_mode, "none")
        self.assertEqual(args.dist_mask_floor, 0.0)
        self.assertEqual(args.dist_mask_threshold, 0.0)
        self.assertFalse(args.dist_structure_protect)
        self.assertEqual(args.dist_structure_source, "gt_edge_hf")
        self.assertEqual(args.dist_structure_edge_percentile, 75.0)
        self.assertEqual(args.dist_structure_hf_percentile, 75.0)
        self.assertEqual(args.dist_structure_protect_strength, 0.5)
        self.assertEqual(args.dist_structure_soft_width, 0.15)
        self.assertEqual(args.dist_structure_blur_pixels, 9)
        self.assertEqual(args.normal_start_iter, 7001)
        self.assertEqual(args.normal_warmup_iters, 0)
        self.assertEqual(args.normal_warmup_schedule, "linear")
        self.assertEqual(args.normal_mask_mode, "none")
        self.assertEqual(args.normal_mask_floor, 0.0)
        self.assertEqual(args.normal_mask_threshold, 0.0)
        self.assertEqual(args.regularizer_mask_min_pixels, 16)

        self.assertEqual(scheduled_weight(10.0, 3000, args.dist_start_iter, args.dist_warmup_iters), 0.0)
        self.assertEqual(scheduled_weight(10.0, 3001, args.dist_start_iter, args.dist_warmup_iters), 10.0)
        self.assertEqual(scheduled_weight(0.05, 7000, args.normal_start_iter, args.normal_warmup_iters), 0.0)
        self.assertEqual(scheduled_weight(0.05, 7001, args.normal_start_iter, args.normal_warmup_iters), 0.05)

    def test_scheduled_weight_supports_linear_cosine_and_hard_warmup(self):
        self.assertAlmostEqual(scheduled_weight(8.0, 10, 10, 4, "linear"), 2.0)
        self.assertAlmostEqual(scheduled_weight(8.0, 13, 10, 4, "linear"), 8.0)
        self.assertAlmostEqual(scheduled_weight(8.0, 10, 10, 4, "cosine"), 0.0)
        self.assertAlmostEqual(scheduled_weight(8.0, 12, 10, 4, "cosine"), 4.0)
        self.assertAlmostEqual(scheduled_weight(8.0, 14, 10, 4, "cosine"), 8.0)
        self.assertEqual(scheduled_weight(8.0, 13, 10, 4, "hard"), 0.0)
        self.assertEqual(scheduled_weight(8.0, 14, 10, 4, "hard"), 8.0)

    def test_reduce_regularizer_map_uses_unscaled_masked_mean(self):
        value_map = torch.tensor([[[1.0, 3.0], [5.0, 7.0]]])
        mask = torch.tensor([[[1.0, 1.0], [0.0, 0.0]]])

        raw, stats = reduce_regularizer_map(value_map, mask, min_pixels=2)

        self.assertTrue(torch.allclose(raw, torch.tensor(2.0)))
        self.assertEqual(stats["mask_valid"].item(), 1.0)
        self.assertEqual(stats["mask_pixels"].item(), 2.0)
        self.assertEqual(stats["mask_mean"].item(), 0.5)

    def test_reduce_regularizer_map_skips_too_small_masks(self):
        value_map = torch.tensor([[[1.0, 3.0], [5.0, 7.0]]])
        mask = torch.tensor([[[1.0, 0.0], [0.0, 0.0]]])

        raw, stats = reduce_regularizer_map(value_map, mask, min_pixels=2)

        self.assertEqual(raw.item(), 0.0)
        self.assertEqual(stats["mask_valid"].item(), 0.0)
        self.assertEqual(stats["mask_pixels"].item(), 1.0)

    def test_build_regularizer_mask_combines_alpha_confidence_and_floor(self):
        value_map = torch.zeros((1, 2, 2))
        render_pkg = {"rend_alpha": torch.tensor([[[1.0, 0.5], [0.0, 1.0]]])}
        confidence = torch.tensor([[0.5, 1.0], [1.0, 0.0]])

        mask = build_regularizer_mask("alpha_confidence", value_map, render_pkg, confidence, floor=0.25)

        expected_without_floor = torch.tensor([[[0.5, 0.5], [0.0, 0.0]]])
        expected = 0.25 + 0.75 * expected_without_floor
        self.assertTrue(torch.allclose(mask, expected))

    def test_build_regularizer_mask_threshold_zeroes_unreliable_pixels(self):
        value_map = torch.zeros((1, 2, 2))
        render_pkg = {"rend_alpha": torch.tensor([[[1.0, 0.5], [0.0, 1.0]]])}
        confidence = torch.tensor([[0.5, 1.0], [1.0, 0.0]])

        mask = build_regularizer_mask(
            "alpha_confidence",
            value_map,
            render_pkg,
            confidence,
            floor=0.25,
            threshold=0.1,
        )

        expected = torch.tensor([[[0.625, 0.625], [0.0, 0.0]]])
        self.assertTrue(torch.allclose(mask, expected))

    def test_dist_structure_protection_downweights_high_structure_pixels(self):
        gt = torch.zeros((3, 5, 5))
        gt[:, 2:, :] = 1.0
        value_map = torch.zeros((1, 5, 5))
        mask = torch.ones_like(value_map)
        opt = SimpleNamespace(
            dist_structure_protect=True,
            dist_structure_source="gt_edge_hf",
            dist_structure_edge_percentile=50.0,
            dist_structure_hf_percentile=50.0,
            dist_structure_protect_strength=0.5,
            dist_structure_soft_width=0.5,
            dist_structure_blur_pixels=3,
        )

        protect = build_dist_structure_protect_map(gt, value_map, opt)
        protected_mask, stats = apply_dist_structure_protection(mask, gt, value_map, opt)

        self.assertEqual(protect.shape, value_map.shape)
        self.assertGreater(protect.max().item(), 0.0)
        self.assertLess(protected_mask.mean().item(), mask.mean().item())
        self.assertEqual(stats["dist_structure_protect_enabled"].item(), 1.0)
        self.assertGreater(stats["dist_structure_protect_mean"].item(), 0.0)

    def test_validate_total_loss_regularizer_configuration_rejects_invalid_values(self):
        valid = SimpleNamespace(
            dist_start_iter=3001,
            normal_start_iter=7001,
            dist_warmup_iters=0,
            normal_warmup_iters=0,
            dist_warmup_schedule="linear",
            normal_warmup_schedule="cosine",
            dist_mask_mode="none",
            normal_mask_mode="alpha",
            dist_mask_floor=0.0,
            normal_mask_floor=0.05,
            dist_mask_threshold=0.0,
            normal_mask_threshold=0.0,
            dist_structure_source="gt_edge_hf",
            dist_structure_protect_strength=0.5,
            dist_structure_soft_width=0.15,
            dist_structure_edge_percentile=75.0,
            dist_structure_hf_percentile=75.0,
            dist_structure_blur_pixels=9,
            regularizer_mask_min_pixels=16,
        )
        validate_total_loss_regularizer_configuration(valid)

        invalid = SimpleNamespace(**vars(valid))
        invalid.normal_warmup_schedule = "quadratic"
        with self.assertRaisesRegex(ValueError, "normal_warmup_schedule"):
            validate_total_loss_regularizer_configuration(invalid)

        invalid = SimpleNamespace(**vars(valid))
        invalid.dist_mask_mode = "unknown"
        with self.assertRaisesRegex(ValueError, "dist_mask_mode"):
            validate_total_loss_regularizer_configuration(invalid)

        invalid = SimpleNamespace(**vars(valid))
        invalid.normal_mask_floor = 1.5
        with self.assertRaisesRegex(ValueError, "normal_mask_floor"):
            validate_total_loss_regularizer_configuration(invalid)

        invalid = SimpleNamespace(**vars(valid))
        invalid.dist_mask_threshold = 1.5
        with self.assertRaisesRegex(ValueError, "dist_mask_threshold"):
            validate_total_loss_regularizer_configuration(invalid)

        invalid = SimpleNamespace(**vars(valid))
        invalid.dist_structure_protect_strength = 1.5
        with self.assertRaisesRegex(ValueError, "dist_structure_protect_strength"):
            validate_total_loss_regularizer_configuration(invalid)

        invalid = SimpleNamespace(**vars(valid))
        invalid.dist_structure_edge_percentile = 0.0
        with self.assertRaisesRegex(ValueError, "dist_structure_edge_percentile"):
            validate_total_loss_regularizer_configuration(invalid)

        invalid = SimpleNamespace(**vars(valid))
        invalid.dist_structure_source = "unknown"
        with self.assertRaisesRegex(ValueError, "dist_structure_source"):
            validate_total_loss_regularizer_configuration(invalid)

        invalid = SimpleNamespace(**vars(valid))
        invalid.regularizer_mask_min_pixels = 0
        with self.assertRaisesRegex(ValueError, "regularizer_mask_min_pixels"):
            validate_total_loss_regularizer_configuration(invalid)


if __name__ == "__main__":
    unittest.main()
