import unittest
from types import SimpleNamespace
import torch
from scene.gabor_model import GaborModel
from utils.gabor_track_scale import _transfer_weight, TrackScale, DirectionalVotes
from utils.gabor_surface_scale import _candidate_transfer


class TransferTest(unittest.TestCase):
    def test_unmodified_control_and_separate_opacity_reset(self):
        m = GaborModel.__new__(GaborModel)
        p = torch.nn.Parameter(torch.ones((2,1)))
        m.optimizer = torch.optim.Adam([dict(params=[p], name='opacity')], lr=.1)
        p.sum().backward()
        m.optimizer.step()
        q = m._prune_optimizer(torch.tensor([True,True]))['opacity']
        self.assertIsNone(q.grad)
        m.preserve_structure_grad = True
        q.sum().backward()
        r = m.replace_tensor_to_optimizer(torch.zeros_like(q),'opacity')['opacity']
        self.assertIsNone(r.grad)
        self.assertFalse(m.optimizer.state[r]['exp_avg'].any())
        self.assertFalse(m.optimizer.state[r]['exp_avg_sq'].any())

    def test_same_depth_replacement_and_saturated_front(self):
        a = torch.tensor([[.99,.5,.5]])
        z = torch.tensor([[4.,10.,10.]])
        tr = (1-a).cumprod(1)
        mass = torch.tensor([[.99,.005,.0025]])
        w = _transfer_weight(z>0,z,torch.tensor([[10.]]),mass,a,tr,torch.zeros(1))
        torch.testing.assert_close(w,torch.tensor([[0.,-.0025,-.0025]]))

    def test_adam_survivor_and_unobserved_child(self):
        for warm in (True, False):
            m = GaborModel.__new__(GaborModel)
            p = torch.nn.Parameter(torch.tensor([[1.], [2.]]))
            m.optimizer = torch.optim.Adam([dict(params=[p], name='xyz')], lr=.1)
            m.preserve_structure_grad = True
            m.track_ids = torch.arange(2)
            if warm:
                p.sum().backward()
                m.optimizer.step()
                m.optimizer.zero_grad(set_to_none=True)
            (p[0] + 2*p[1]).sum().backward()
            q = m.cat_tensors_to_optimizer({'xyz': torch.tensor([[3.]])})['xyz']
            self.assertEqual(q.grad.tolist(), [[1.],[2.],[0.]])
            q = m._prune_optimizer(torch.tensor([False,True,True]))['xyz']
            self.assertEqual(m.track_ids.tolist(), [1,-1])
            self.assertEqual(q.grad.tolist(), [[2.],[0.]])
            before = float(q[0])
            m.optimizer.step()
            self.assertLess(float(q[0]), before)
            self.assertEqual(float(q[1]), 3.)
            self.assertEqual(int(m.optimizer.state[q]['step']), 1+warm)
            m.optimizer.zero_grad(set_to_none=True)
            self.assertIsNone(m._prune_optimizer(torch.tensor([True, True]))['xyz'].grad)

    def test_registered_layer_matches_finite_compositing(self):
        alpha = torch.tensor([[.4,.2,.5,.3]])
        depth = torch.tensor([[4., 10., 10., 20.]])
        def composite(a):
            t = (1-a).cumprod(1)
            return t, a * torch.cat([torch.ones(1,1), t[:,:-1]], 1)
        tr, mass = composite(alpha)
        def weights(z, err=0.):
            return _transfer_weight(z>0, z, torch.tensor([[10.]]), mass, alpha, tr, torch.tensor([err]))
        w = weights(depth)
        for i in range(4):
            alt = alpha.clone()
            alt[:,i] *= .5
            diff = (composite(alt)[1]-mass)[:,1:3].sum()
            torch.testing.assert_close(diff, w[0,i]*.5)
        self.assertFalse(weights(depth, .01).any())
        self.assertFalse(weights(depth*0.2).any())

    def test_screen_floor(self):
        x = torch.tensor([[1.,0.]])
        gain = _candidate_transfer(x, torch.tensor([1.]), torch.tensor([.25]),
                                   torch.tensor([[[.5,1.]]]), torch.tensor([.1]))
        self.assertEqual(float(gain), 0.)

    def test_anchors_never_move_to_child(self):
        t = TrackScale.__new__(TrackScale)
        xyz = torch.zeros(3,3)
        t.votes = DirectionalVotes(xyz, {})
        t.votes.positive.fill_(True)
        t.previous = torch.zeros(3,2)
        t.reindex(torch.tensor([2,-1,0]))
        self.assertFalse(t.votes.positive.any())
        pos = SimpleNamespace(origin=xyz, apply=lambda x:x.copy_(torch.arange(3)[:,None]))
        t.apply = lambda x, step: x.copy_(torch.arange(3)[:,None])
        model = SimpleNamespace(get_xyz=xyz.clone()+9, _scaling=t.previous.clone()+9)
        t.apply_registered(model, pos, 601)
        self.assertEqual(model.get_xyz[:,0].tolist(), [2,9,0])
        self.assertEqual(model._scaling[:,0].tolist(), [2,9,0])
