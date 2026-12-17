"""Regression checks for scoring all COLMAP rows without a dense point x image grid."""
import unittest
from unittest.mock import patch
from types import SimpleNamespace
import numpy as np
import torch
from utils.gabor_surface_scale import (
    _group_costs, _rays, _sparse_grid, _support_options, _within_budget, initialize_surface_scales,
)


class AllSeedTest(unittest.TestCase):
    def test_sparse_matches_optical_grid_across_chunks(self):
        # XY -> local coordinates equal to XY/10 with a depth of two.
        transform = torch.diag(torch.tensor([20.,20.,2.]))[None]
        uv = torch.tensor([[10.,0.],[0.,0.],[0.,5.]])
        ratios = _support_options(torch.ones(1))
        _, expected = _rays(transform, uv, torch.tensor([.1]), ratios)
        def hits():
            for i in (0,1,2):
                xy = uv[i].view(1,1,2)
                local = xy/10
                alpha = .1*torch.exp(-.5*local.square().sum(-1))
                yield (slice(i,i+1), torch.zeros(1,1,dtype=torch.long), None, local,
                       2*xy.square().sum(-1), torch.ones(1,1,dtype=torch.bool), None, alpha)
        total = torch.zeros(1,12)
        with patch('utils.gabor_track_scale._ray_hits',return_value=hits()):
            cap, index, cols, costs = _sparse_grid(None,None,uv,torch.tensor([0]),ratios,
                                                   torch.zeros(3),total)
        np.testing.assert_array_equal(cols,[0,1])
        np.testing.assert_array_equal(index,[0,0])
        self.assertEqual(len(cap),2)
        torch.testing.assert_close(torch.from_numpy(costs),expected[0,[0,2]])
        torch.testing.assert_close(total,expected.mean(1))

    def test_shared_grid_indices_across_cameras(self):
        items=[(np.array([2,0]), np.array([1,2]), np.array([[.7],[.4]])),
               (np.array([2]), np.array([5]), np.array([[.3]]))]
        costs=_group_costs(items,4,1)
        np.testing.assert_array_equal(costs[2][0],[1,5])
        np.testing.assert_array_equal(costs[2][1],[[.7],[.3]])
        self.assertEqual(costs[1][1].shape,(0,1))
        self.assertEqual(_group_costs([],3,12)[2][1].shape,(0,12))

    def test_full_resolution_budget_includes_single_view_and_global(self):
        baseline=torch.full((20,),.95)
        self.assertTrue(_within_budget(baseline,baseline-.002))
        self.assertFalse(_within_budget(baseline,baseline-.004))
        candidate=baseline.clone()
        candidate[3]-=.016
        self.assertFalse(_within_budget(baseline,candidate))
        self.assertFalse(_within_budget(baseline,torch.full_like(baseline,float('nan'))))

    def test_missing_native_depths_are_rejected(self):
        with self.assertRaisesRegex(ValueError,'registered depths'):
            initialize_surface_scales(None,[],None,None,all_seeds=True)

    def test_multiview_tracks_are_eligible_without_knn_threshold(self):
        from tempfile import TemporaryDirectory
        from pathlib import Path
        from contextlib import ExitStack
        n=10
        model=SimpleNamespace(get_xyz=torch.arange(n*3,dtype=torch.float32).reshape(n,3),
                              get_scaling=torch.ones(n,2),get_rotation=torch.tensor([[1.,0,0,0]]*n),
                              get_opacity=torch.full((n,1),.1),_scaling=torch.zeros(n,2))
        cams=[SimpleNamespace(image_name=str(k),image_width=48,image_height=32) for k in range(3)]
        images={k:SimpleNamespace(name=str(k),point3D_ids=np.arange(n)) for k in range(3)}
        rays={str(k):(torch.zeros(2,2,dtype=torch.long),torch.ones(2)) for k in range(3)}
        def score(*args, candidate, **kw):
            # Only row 4 has a corroborated front conflict on its first axis.
            candidate(torch.tensor([[4],[4]]),torch.tensor([[[1.,0]],[[1.,0]]]),
                      torch.full((2,1),5.),torch.full((2,1),.1),torch.full((2,1),.05))
        with TemporaryDirectory() as tmp, ExitStack() as stack:
            for func, value in [('scene.colmap_loader.read_extrinsics_binary',images),
                                ('scene.colmap_loader.read_intrinsics_binary',{}),
                                ('utils.gabor_surface_scale._tracks',(np.arange(n),np.zeros(n))),
                                ('utils.gabor_surface_scale._sparse_grid',None),
                                ('gabor_renderer.render',dict(radii=torch.ones(n),rend_alpha=torch.ones(1,32,48)))]:
                stack.enter_context(patch(func,return_value=value))
            stack.enter_context(patch('utils.gabor_track_scale._score',side_effect=score))
            initialize_surface_scales(model,cams,tmp,tmp,track_rays=rays,transfer=True,all_seeds=True)
            with np.load(Path(tmp)/'surface_scale.npz') as report:
                self.assertEqual(len(report['row']),n)
                np.testing.assert_array_equal(report['registered_views'],np.full(n,3))
                np.testing.assert_array_equal(np.where(report['choice']>=0)[0],[4])
            self.assertLess(float(model._scaling[4,0]),0.)
            self.assertEqual(float(model._scaling[4,1]),0.)
