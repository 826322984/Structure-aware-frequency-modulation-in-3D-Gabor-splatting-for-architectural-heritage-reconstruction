"""Physical invariants, not snapshots of implementation details."""
import math
import unittest
from types import SimpleNamespace

import torch

from utils.gabor_frequency import (
    evaluate_field, field_consistency, lowpass_gate, orientation_energy_loss,
    pack_dc_ac_weights, project_wavevectors, tangent_basis, transport_split_texture,
)


class GaborFrequencyTests(unittest.TestCase):
    def setUp(self):
        self.dtype = torch.float64
        self.xyz = torch.tensor([[0.1, -0.2, 3.0]], dtype=self.dtype)
        self.scales = torch.tensor([[0.4, 0.6]], dtype=self.dtype)
        self.rotation = torch.tensor([[1., 0, 0, 0]], dtype=self.dtype)
        self.frequencies = torch.tensor([[0.8, -0.2, 0.05, 1.2]], dtype=self.dtype)
        self.weights = torch.tensor([[0.4, -0.1, 0.3, 0.2]], dtype=self.dtype)
        self.phases = torch.tensor([[0.2, -0.4, 0.7, 1.1]], dtype=self.dtype)
        self.a = torch.tensor([[0.8, 0.5, 0.2]], dtype=self.dtype)
        self.b = torch.tensor([[0.2, 0.3, 0.6]], dtype=self.dtype)
        # clip=(x,y,z,z), row-vector convention; front-facing tangent plane.
        proj = torch.eye(4, dtype=self.dtype)
        proj[2, 3], proj[3, 3] = 1., 0.
        self.camera = SimpleNamespace(full_proj_transform=proj, image_width=640, image_height=480)

    def test_cutoff_follows_frequency_not_channel_index(self):
        f = torch.tensor([[[0.4, 0], [0.02, 0], [0, 0.2], [0, -0.01]]], dtype=self.dtype)
        gate = lowpass_gate(f, 0.1)
        self.assertTrue(gate[0, 0] < gate[0, 2] < gate[0, 1] < gate[0, 3])
        order = torch.tensor([2, 0, 3, 1])
        torch.testing.assert_close(lowpass_gate(f[:, order], 0.1), gate[:, order])

    def test_screen_frequency_accounts_for_scale_and_distance(self):
        vector, valid = project_wavevectors(self.xyz, self.scales, self.rotation, self.frequencies, self.camera)
        larger, _ = project_wavevectors(self.xyz, self.scales*2, self.rotation, self.frequencies, self.camera)
        farther, _ = project_wavevectors(self.xyz*2, self.scales, self.rotation, self.frequencies, self.camera)
        self.assertTrue(valid.all())
        torch.testing.assert_close(larger, vector/2)
        torch.testing.assert_close(farther, vector*2)

    def test_projected_phase_matches_pixel_displacement_under_perspective(self):
        tilt = torch.tensor([[math.cos(0.3), math.sin(0.3), 0, 0]], dtype=self.dtype)
        screen, valid = project_wavevectors(self.xyz, self.scales, tilt, self.frequencies, self.camera)
        self.assertTrue(valid.all())
        basis = tangent_basis(self.scales, tilt)[0]
        delta = torch.tensor([2e-6, -1e-6], dtype=self.dtype)
        def pixel(xyz):
            clip = torch.cat((xyz, torch.ones_like(xyz[:, :1])), -1) @ self.camera.full_proj_transform
            return clip[:, :2]/clip[:, 3:] * xyz.new_tensor([320, 240])
        dp = (pixel(self.xyz+(basis@delta)[None])-pixel(self.xyz))[0]
        local_phase_delta = self.frequencies[0, 0]*delta[0]
        torch.testing.assert_close(screen[0, 0]@dp, local_phase_delta, rtol=1e-5, atol=1e-12)

    def test_grazing_and_behind_camera_projections_are_finite_and_rejected(self):
        edge_on = torch.tensor([[math.cos(math.pi/4), 0, math.sin(math.pi/4), 0]], dtype=self.dtype)
        vector, valid = project_wavevectors(self.xyz*torch.tensor([[0., 1., 1.]]), self.scales, edge_on, self.frequencies, self.camera)
        self.assertFalse(valid.any())
        self.assertTrue(torch.isfinite(vector).all())
        _, valid = project_wavevectors(-self.xyz, self.scales, self.rotation, self.frequencies, self.camera)
        self.assertFalse(valid.any())

    def test_identity_gate_reconstructs_original_signed_weight_color_field(self):
        points = torch.tensor([[[-0.3, 0.4], [0.7, -0.2]]], dtype=self.dtype)
        plain = evaluate_field(self.weights, self.frequencies, self.phases, self.a, self.b, points)
        gated = evaluate_field(self.weights, self.frequencies, self.phases, self.a, self.b, points, torch.ones_like(self.weights))
        torch.testing.assert_close(plain, gated)

    def test_gates_cannot_darken_a_constant_color_field(self):
        points = torch.randn(1, 20, 2, dtype=self.dtype)
        color = self.a
        for gates in [torch.zeros_like(self.weights), torch.rand_like(self.weights), torch.ones_like(self.weights)]:
            result = evaluate_field(self.weights, self.frequencies, self.phases, color, color, points, gates)
            expected = (color*self.weights.sum())[:, None].expand_as(result)
            torch.testing.assert_close(result, expected)

    def test_every_gate_preserves_gaussian_weighted_mean_including_low_frequencies(self):
        mean_cosine = torch.exp(-2*math.pi**2*self.frequencies.square())*self.phases.cos()
        target = self.weights.sum(-1, keepdim=True)*(self.a+self.b)/2
        target += (self.weights*mean_cosine).sum(-1, keepdim=True)*(self.a-self.b)/2
        for gate in [torch.zeros_like(self.weights), torch.rand_like(self.weights), torch.ones_like(self.weights)]:
            dc_a, dc_b, ac = pack_dc_ac_weights(self.weights, self.frequencies, self.phases, gate).chunk(3, -1)
            actual = dc_a.sum(-1, keepdim=True)*self.a + dc_b.sum(-1, keepdim=True)*self.b
            actual += (ac*mean_cosine).sum(-1, keepdim=True)*(self.a-self.b)/2
            torch.testing.assert_close(actual, target)

    def test_split_transports_texture_on_same_world_points_after_rotation(self):
        q = torch.tensor([[math.cos(0.2), 0, math.sin(0.2), 0]], dtype=self.dtype)
        basis = tangent_basis(self.scales, q)
        delta = torch.tensor([[0.37, -0.25]], dtype=self.dtype)
        child_xyz = self.xyz+torch.einsum('nij,nj->ni', basis, delta)
        child_scales = self.scales/1.6
        f, phi = transport_split_texture(self.xyz, self.scales, q, self.frequencies,
                                         self.phases, child_xyz, child_scales)
        u_child = torch.randn(1, 100, 2, dtype=self.dtype)
        u_parent = delta[:, None]+u_child/1.6
        parent = evaluate_field(self.weights, self.frequencies, self.phases, self.a, self.b, u_parent)
        child = evaluate_field(self.weights, f, phi, self.a, self.b, u_child)
        torch.testing.assert_close(parent, child, atol=1e-12, rtol=1e-12)

    def test_nonisotropic_transport_is_explicitly_rejected(self):
        with self.assertRaises(ValueError):
            transport_split_texture(self.xyz, self.scales, self.rotation, self.frequencies,
                                     self.phases, self.xyz, self.scales*torch.tensor([[0.5, 0.7]]))

    def test_direction_energy_respects_physical_orientation_and_weight_sign(self):
        vectors = torch.tensor([[[0.2, 0], [0, 0.2]]], dtype=self.dtype)
        target = torch.tensor([[1., 0]], dtype=self.dtype)
        contrast = torch.ones(1, 3, dtype=self.dtype)
        aligned, _ = orientation_energy_loss(vectors, torch.tensor([[1., 0]], dtype=self.dtype), contrast, target)
        wrong, _ = orientation_energy_loss(vectors, torch.tensor([[0., 1]], dtype=self.dtype), contrast, target)
        negative, _ = orientation_energy_loss(vectors, torch.tensor([[-1., 0]], dtype=self.dtype), contrast, target)
        self.assertLess(aligned.item(), 1e-12)
        self.assertGreater(wrong.item(), 0.99)
        torch.testing.assert_close(aligned, negative)

    def test_common_world_field_consistency_allows_different_scales_and_phases(self):
        xyz = torch.tensor([[0., 0, 3], [0.15, 0, 3]], dtype=self.dtype)
        scales = torch.tensor([[1., 1], [0.7, 0.7]], dtype=self.dtype)
        rotation = self.rotation.expand(2, -1)
        weights = torch.tensor([[1., 0, 0, 0]], dtype=self.dtype).expand(2, -1)
        f = torch.tensor([[0.3, 0, 0, 0], [0.21, 0, 0, 0]], dtype=self.dtype)
        phi = torch.tensor([[0., 0, 0, 0], [2*math.pi*0.3*0.15, 0, 0, 0]], dtype=self.dtype)
        args = (weights, f, phi, self.a.expand(2, -1), self.b.expand(2, -1), xyz, scales, rotation)
        same = field_consistency(*args)
        self.assertLess(same.item(), 1e-24)
        # A one-sided phase error, unlike a shared global shift, must be detectable.
        bad_phi = phi.clone(); bad_phi[1, 0] += 0.4
        bad = field_consistency(weights, f, bad_phi, self.a.expand(2,-1), self.b.expand(2,-1), xyz, scales, rotation)
        self.assertGreater(bad.item(), 1e-5)

    def test_field_derivatives_with_signed_weights_and_gates(self):
        points = torch.tensor([[[0.3, -0.4]]], dtype=self.dtype)
        for gate in [0., 0.4, 1.]:
            values = [x.clone().requires_grad_() for x in (self.weights, self.frequencies, self.phases)]
            self.assertTrue(torch.autograd.gradcheck(
                lambda w, f, p: evaluate_field(w, f, p, self.a, self.b, points, torch.full_like(w, gate)),
                tuple(values)))


if __name__ == '__main__':
    unittest.main()
