import math
import unittest
from argparse import ArgumentParser
from types import SimpleNamespace

import torch

from arguments import OptimizationParams
from train import build_gabor_frequency_mask, build_hfleak_low_band_mask, training
from utils.gabor_frequency import FrequencyCutoff
from utils.loss_utils import gabor_angle_regularization, gabor_confidence_regularization, sky_band_energy_regularization


class FrequencyIntegrationTests(unittest.TestCase):
    def options(self):
        parser = ArgumentParser()
        params = OptimizationParams(parser)
        return params.extract(parser.parse_args([]))

    def test_curriculum_opens_by_cutoff_and_finishes_without_forward_dependency(self):
        opt = self.options()
        opt.gabor_frequency_warmup = True
        start = build_gabor_frequency_mask(0, 4, opt, 'cpu', torch.float32)
        mid = build_gabor_frequency_mask(3500, 4, opt, 'cpu', torch.float32)
        self.assertIsInstance(start, FrequencyCutoff)
        self.assertGreater(mid.cycles_per_pixel, start.cycles_per_pixel)
        self.assertIsNone(build_gabor_frequency_mask(7000, 4, opt, 'cpu', torch.float32))

    def test_gate_geometry_ablation_preserves_forward_and_frequency_gradient(self):
        from utils.gabor_frequency import project_wavevectors, lowpass_gate
        opt = self.options()
        self.assertFalse(opt.gabor_gate_detach_geometry)
        opt.gabor_frequency_warmup = True
        pc, cam = self.scene_for_energy(.4)
        inputs = [x.double().requires_grad_() for x in
                  (pc.get_xyz, pc.get_scaling, pc.get_rotation, pc.get_frequency_lengths)]
        inputs[2] = torch.tensor([[1., .1, .2, .05]], dtype=torch.float64, requires_grad=True)
        mask = build_gabor_frequency_mask(100, 4, opt, 'cpu', torch.float64)
        projected, valid = project_wavevectors(*inputs, cam)
        original = lowpass_gate(projected, mask.cycles_per_pixel) * valid[:, None]
        normal = mask.gate(*inputs, cam)
        opt.gabor_gate_detach_geometry = True
        test = build_gabor_frequency_mask(100, 4, opt, 'cpu', torch.float64)
        isolated = test.gate(*inputs, cam)
        self.assertTrue(torch.equal(original, normal) and torch.equal(normal, isolated))
        g = torch.autograd.grad(normal.sum(), inputs)
        h = torch.autograd.grad(isolated.sum(), inputs, allow_unused=True)
        self.assertTrue(all(t.abs().max() > 0 for t in g))
        self.assertEqual(h[:3], (None, None, None))
        self.assertTrue(torch.equal(g[3], h[3]))
        self.assertIsNone(build_gabor_frequency_mask(7000, 4, opt, 'cpu', torch.float64))
        opt.gabor_frequency_warmup = False
        self.assertIsNone(build_gabor_frequency_mask(1, 4, opt, 'cpu', torch.float64))

    def test_lowpass_has_frequency_units_and_rejects_index_band_configuration(self):
        mask = build_hfleak_low_band_mask(4, 1, 'cpu', torch.float32, cutoff=0.1)
        self.assertEqual(mask.cycles_per_pixel, 0.1)
        with self.assertRaises(ValueError):
            build_hfleak_low_band_mask(4, 2, 'cpu', torch.float32)

    def test_missing_confidence_maps_fail_before_output_creation_or_gpu_work(self):
        opt = self.options()
        opt.gabor_confidence_regularizer = True
        with self.assertRaisesRegex(ValueError, 'requires --weight_maps'):
            training(SimpleNamespace(weight_maps=''), opt, None, [], [], [], None)

    def test_obsolete_index_decoupling_fails_before_gpu_work(self):
        opt = self.options()
        opt.gabor_freq_band_decoupling = True
        with self.assertRaisesRegex(ValueError, 'obsolete'):
            training(SimpleNamespace(weight_maps=''), opt, None, [], [], [], None)

    def test_gt_conditioned_forward_flag_requires_explicit_migration(self):
        opt = self.options()
        opt.gabor_confidence_gate = True
        with self.assertRaisesRegex(ValueError, 'forward gate was removed'):
            training(SimpleNamespace(weight_maps=''), opt, None, [], [], [], None)

    def scene_for_energy(self, frequency=2.):
        proj = torch.eye(4); proj[2, 3], proj[3, 3] = 1., 0.
        camera = SimpleNamespace(full_proj_transform=proj, image_width=32, image_height=32,
                                 camera_center=torch.zeros(3))
        pc = SimpleNamespace(
            get_xyz=torch.tensor([[0., 0, 3.]]),
            get_scaling=torch.ones(1,2), get_rotation=torch.tensor([[1., 0, 0, 0]]),
            get_frequency_lengths=torch.tensor([[frequency, 0., 0., 0.]]),
            get_weights_for_frequency_angle=torch.tensor([[1., 0., 0., 0.]], requires_grad=True),
            get_features=torch.ones(1,1,3), get_features2=torch.zeros(1,1,3), active_sh_degree=0)
        return pc, camera

    def test_sky_energy_uses_actual_frequency_even_in_first_direction(self):
        pc, camera = self.scene_for_energy()
        prior = torch.ones(1,32,32)
        def energy():
            return sky_band_energy_regularization(pc, camera, torch.tensor([True]), prior,
                min_pixels=1, min_points=1, max_point_frac=0.)[0]
        high = energy()
        pc.get_frequency_lengths[0,0] = 0.02
        low = energy()
        self.assertGreater(high.item(), low.item()*1000)
        pc.get_features2 = pc.get_features
        self.assertEqual(energy().item(), 0.)

    def test_confidence_prior_supervises_high_frequency_parameters_without_forward_map(self):
        pc, camera = self.scene_for_energy()
        colors_a, colors_b = torch.ones(1,3), torch.zeros(1,3)
        args = (pc, camera, torch.zeros(1,32,32), torch.tensor([True]), torch.tensor([3]), colors_a, colors_b)
        loss = gabor_confidence_regularization(*args)
        gradient = torch.autograd.grad(loss, pc.get_weights_for_frequency_angle)[0]
        self.assertGreater(loss.item(), 0.)
        self.assertGreater(gradient[0,0].item(), 0.)
        confident = gabor_confidence_regularization(pc, camera, torch.ones(1,32,32),
                                                   torch.tensor([True]), torch.tensor([3]), colors_a, colors_b)
        self.assertEqual(confident.item(), 0.)

    def test_direction_regularizer_follows_rotated_primitive_frame(self):
        xyz = torch.tensor([[0., 0, 3.]])
        scales = torch.tensor([[0.5, 0.5]])
        q = torch.tensor([[math.cos(math.pi/4), 0, 0, math.sin(math.pi/4)]])
        proj = torch.eye(4); proj[2, 3], proj[3, 3] = 1., 0.
        camera = SimpleNamespace(full_proj_transform=proj, image_width=32, image_height=32)
        gt = torch.linspace(0, 1, 32)[None, None].expand(3, 32, -1)
        args = dict(gt_image=gt, xyz=xyz, camera=camera, visibility_filter=torch.tensor([True]),
                    radii=torch.tensor([3]), frequency_lengths=torch.ones(1, 4), scales=scales,
                    rotations=q, colors_a=torch.ones(1, 3), colors_b=torch.zeros(1, 3), edge_threshold=0)
        # Local x projects vertically after a 90-degree primitive rotation.
        wrong = gabor_angle_regularization(gabor_weights=torch.tensor([[1., 0, 0, 0]]), **args)
        # Local y projects horizontally, matching GT's horizontal gradient.
        correct = gabor_angle_regularization(gabor_weights=torch.tensor([[0., 0, 1, 0]]), **args)
        self.assertGreater(wrong.item(), 0.99)
        self.assertLess(correct.item(), 1e-5)
