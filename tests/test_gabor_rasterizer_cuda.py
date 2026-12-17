"""Small finite-difference integration test; skipped when CUDA is unavailable.

No dataset, optimizer, densification or training loop is involved.
"""
import math
import unittest
from types import SimpleNamespace

import torch


@unittest.skipUnless(torch.cuda.is_available(), 'CUDA device unavailable; native runtime gradients not verified')
class RasterizerGradientTests(unittest.TestCase):
    def test_texture_geometry_gradients_with_screen_filter_and_plane(self):
        """At pixel (8,8), scale .1 selects the screen floor, .6 the plane."""
        from gabor_renderer._backend import load_backend
        from utils.graphics_utils import getProjectionMatrix
        backend = load_backend()
        settings = backend.GaborRasterizationSettings(
            image_height=16, image_width=16, tanfovx=1., tanfovy=1.,
            bg=torch.zeros(3, device='cuda'), scale_modifier=1.,
            viewmatrix=torch.eye(4, device='cuda'),
            projmatrix=getProjectionMatrix(.01, 100., math.pi/2, math.pi/2).T.cuda(),
            sh_degree=0, campos=torch.zeros(3, device='cuda'), prefiltered=False, debug=False)
        rasterizer = backend.GaborRasterizer(settings)

        def tensor(row):
            return torch.tensor([row], dtype=torch.float32, device='cuda')

        def pixel(params, gate, axis):
            weights = [0.] * 4
            weights[axis*2] = 1.
            image, _, aux = rasterizer(
                means3D=params[:, :3].contiguous(), means2D=tensor([0., 0., 0.]),
                opacities=tensor([.4]), scales=params[:, 3:5].contiguous(),
                rotations=torch.nn.functional.normalize(params[:, 5:], dim=-1),
                colors_precomp=tensor([.8, .6, .2]), colors_precomp2=tensor([.2, .1, .4]),
                weights_for_frequency_angle=tensor(weights), frequency_lengths=tensor([.2]*4),
                phases=tensor([.25]*4), harmonic_gates=tensor([gate]*4))
            return image[0, 8, 8], aux[1, 8, 8]

        for scale in (.1, .6):
            for gate in (0., .5, 1.):
                for axis in (0, 1):
                    params = tensor([0., 0., 3., scale, scale, 1., 0., 0., 0.]).requires_grad_()
                    red, _ = pixel(params, gate, axis)
                    grad = torch.autograd.grad(red, params)[0]
                    for index in (3+axis, axis, 8):
                        with self.subTest(scale=scale, gate=gate, axis=axis, index=index), torch.no_grad():
                            step = torch.zeros_like(params)
                            step[0, index] = .0005
                            plus, ap = pixel(params+step, gate, axis)
                            minus, am = pixel(params-step, gate, axis)
                            numerical = (plus-minus)/.001
                            if scale == .1 and index == 3+axis:
                                torch.testing.assert_close(ap, am, rtol=0, atol=1e-6)
                                if gate:
                                    self.assertGreater(float(numerical.abs()), .4)
                            torch.testing.assert_close(grad[0, index], numerical, rtol=.004, atol=.0003)

    def test_geometry_isolation_only_affects_projected_gate_gradients(self):
        from gabor_renderer import render
        from utils.gabor_frequency import FrequencyCutoff
        from utils.graphics_utils import getProjectionMatrix
        fov = math.pi / 2
        cam = SimpleNamespace(image_width=32, image_height=32, FoVx=fov, FoVy=fov,
                              full_proj_transform=getProjectionMatrix(.01, 100., fov, fov).T.cuda(),
                              world_view_transform=torch.eye(4, device='cuda'),
                              camera_center=torch.zeros(3, device='cuda'))
        pipe = SimpleNamespace(compute_cov3D_python=False, convert_SHs_python=False, depth_ratio=0.)
        values = dict(xyz=[[.1, -.1, 3.]], scaling=[[.6, .5]],
                      rotation=[[.98, .14, .1, .05]], opacity=[[.4]],
                      weights_for_frequency_angle=[[.2, -.1, .3, .4]],
                      frequency_lengths=[[.8, .2, -.4, .7]], phases=[[.1, -.3, .5, .7]],
                      features=[[[1., .3, -.2]]], features2=[[[.1, -.4, .2]]])
        fields = {k: torch.tensor(v, device='cuda', requires_grad=True) for k, v in values.items()}
        pc = SimpleNamespace(active_sh_degree=0, **{'get_'+k: v for k, v in fields.items()})
        def evaluate(isolate):
            frame = render(cam, pc, pipe, torch.zeros(3, device='cuda'),
                           gabor_frequency_mask=FrequencyCutoff(.12, isolate))
            grads = torch.autograd.grad(frame['render'].square().sum(), tuple(fields.values()))
            return frame, dict(zip(fields, grads))
        a, ga = evaluate(False)
        b, gb = evaluate(True)
        for key in ('render', 'rend_alpha', 'surf_depth'):
            self.assertTrue(torch.equal(a[key], b[key]), key)
        for key in fields:
            self.assertTrue(torch.isfinite(gb[key]).all(), key)
            if key in ('xyz', 'rotation', 'scaling'):
                self.assertGreater(float(gb[key].norm()), 0, key)
                self.assertGreater(float((ga[key]-gb[key]).norm()), 1e-7, key)
            else:
                torch.testing.assert_close(ga[key], gb[key], rtol=1e-5, atol=1e-6, msg=key)

    def test_full_renderer_physical_filter_and_its_frequency_gradient(self):
        from gabor_renderer import render
        from utils.gabor_frequency import FrequencyCutoff
        from utils.graphics_utils import getProjectionMatrix
        projection = getProjectionMatrix(0.01, 100., math.pi/2, math.pi/2).T.cuda()
        camera = SimpleNamespace(image_width=16, image_height=16, FoVx=math.pi/2, FoVy=math.pi/2,
                                 full_proj_transform=projection, world_view_transform=torch.eye(4, device='cuda'),
                                 camera_center=torch.zeros(3, device='cuda'))
        features_a = torch.tensor([[[1., 0.3, -0.2]]], device='cuda')
        pc = SimpleNamespace(
            get_xyz=torch.tensor([[0., 0., 3.]], device='cuda'),
            get_opacity=torch.tensor([[0.4]], device='cuda'),
            get_weights_for_frequency_angle=torch.tensor([[0.2, -0.1, 0.3, 0.4]], device='cuda'),
            get_frequency_lengths=torch.tensor([[0.8, 0.2, -0.4, 0.7]], device='cuda', requires_grad=True),
            get_phases=torch.tensor([[0.1, -0.3, 0.5, 0.7]], device='cuda'),
            get_scaling=torch.tensor([[0.6, 0.5]], device='cuda'),
            get_rotation=torch.tensor([[1., 0, 0, 0]], device='cuda'),
            get_features=features_a, get_features2=features_a.clone(), active_sh_degree=0)
        pipe = SimpleNamespace(compute_cov3D_python=False, convert_SHs_python=False, depth_ratio=0.)
        bg = torch.zeros(3, device='cuda')
        plain = render(camera, pc, pipe, bg)['render']
        filtered = render(camera, pc, pipe, bg, gabor_frequency_mask=FrequencyCutoff(0.2))['render']
        torch.testing.assert_close(plain, filtered)
        # With actual contrast, the physical filter depends on the learned frequency.
        pc.get_features2 = torch.zeros_like(features_a)
        def value():
            return render(camera, pc, pipe, bg, gabor_frequency_mask=FrequencyCutoff(0.2))['render'].mean()
        analytic = torch.autograd.grad(value(), pc.get_frequency_lengths)[0][0, 1]
        with torch.no_grad():
            original = pc.get_frequency_lengths[0, 1].item()
            eps = 0.002
            pc.get_frequency_lengths[0, 1] = original+eps
            plus = value()
            pc.get_frequency_lengths[0, 1] = original-eps
            minus = value()
            pc.get_frequency_lengths[0, 1] = original
        torch.testing.assert_close(analytic, (plus-minus)/(2*eps), rtol=0.02, atol=2e-5)

    def test_native_signed_weight_frequency_and_phase_derivatives_with_centered_gates(self):
        from gabor_renderer._backend import load_backend
        from utils.graphics_utils import getProjectionMatrix
        backend = load_backend()
        settings = backend.GaborRasterizationSettings(
            image_height=16, image_width=16, tanfovx=1., tanfovy=1.,
            bg=torch.zeros(3, device='cuda'), scale_modifier=1.,
            viewmatrix=torch.eye(4, device='cuda'),
            projmatrix=getProjectionMatrix(0.01, 100., math.pi/2, math.pi/2).T.cuda(),
            sh_degree=0, campos=torch.zeros(3, device='cuda'), prefiltered=False, debug=False)
        rasterizer = backend.GaborRasterizer(settings)
        parameters = [torch.tensor([[0.2, -0.1, 0.3, 0.4]], device='cuda'),
                      torch.tensor([[0.8, 0.2, -0.4, 0.7]], device='cuda'),
                      torch.tensor([[0.1, -0.3, 0.5, 0.7]], device='cuda')]
        def loss(values, gate):
            color, _, _ = rasterizer(
                means3D=torch.tensor([[0., 0., 3.]], device='cuda'),
                means2D=torch.zeros(1, 3, device='cuda'),
                opacities=torch.tensor([[0.4]], device='cuda'),
                weights_for_frequency_angle=values[0], frequency_lengths=values[1], phases=values[2],
                colors_precomp=torch.tensor([[0.8, 0.6, 0.2]], device='cuda'),
                colors_precomp2=torch.tensor([[0.2, 0.1, 0.4]], device='cuda'),
                scales=torch.tensor([[0.6, 0.5]], device='cuda'),
                rotations=torch.tensor([[1., 0, 0, 0]], device='cuda'),
                harmonic_gates=torch.full_like(values[0], gate))
            return color.mean()
        for gate in [0., 0.4, 1.]:
            values = [p.clone().requires_grad_() for p in parameters]
            gradients = torch.autograd.grad(loss(values, gate), values)
            for which in range(3):
                plus, minus = [p.clone() for p in parameters], [p.clone() for p in parameters]
                eps = 0.002
                plus[which][0, 1] += eps; minus[which][0, 1] -= eps
                numerical = (loss(plus, gate)-loss(minus, gate))/(2*eps)
                torch.testing.assert_close(gradients[which][0, 1], numerical, rtol=0.02, atol=2e-5)
