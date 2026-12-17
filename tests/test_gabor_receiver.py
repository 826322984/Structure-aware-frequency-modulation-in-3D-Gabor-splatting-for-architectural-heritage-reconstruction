import argparse
import unittest

import torch
from arguments import OptimizationParams
from utils.gabor_receiver import budget_clone_logits, receiver_step, shared_clone_logits
from utils.gabor_visibility import DepthVisibility


class ReceiverTest(unittest.TestCase):
    def test_off_by_default(self):
        parser=argparse.ArgumentParser()
        args=OptimizationParams(parser).extract(parser.parse_args([]))
        self.assertFalse(args.gabor_receiver_fit)
        self.assertFalse(args.gabor_visibility_scale)
        self.assertFalse(args.gabor_share_clone_opacity)
        self.assertFalse(args.gabor_budget_clone_opacity)

    def test_clone_budget_entire_footprint(self):
        logits = torch.tensor([.01,.06,.099,.11,.3,.9,.99999]).logit()[:,None]
        p,c,ok = budget_clone_logits(logits, .05)
        self.assertEqual(ok.tolist(), [False]*3+[True]*4)
        self.assertTrue(torch.isfinite(p).all() and torch.isfinite(c).all())
        kernel = torch.linspace(0,1,1001)
        a = logits[ok].sigmoid() * kernel
        b = p[ok].sigmoid() * kernel
        d = c[ok].sigmoid() * kernel
        self.assertTrue(((b+d-b*d) <= a+2.e-7).all())
        self.assertTrue(((b+d-b*d) >= a-.048).all())
        self.assertTrue((p[ok].sigmoid() >= .05).all() and (c[ok].sigmoid() >= .05).all())
        self.assertFalse(budget_clone_logits(logits,.6)[2].any())

    def test_clone_transmittance(self):
        logits = torch.tensor([-100., -3., 0., 1., 50.], dtype=torch.float64)
        child = shared_clone_logits(logits)
        self.assertTrue(torch.isfinite(child).all())
        torch.testing.assert_close((-child).sigmoid().square(), (-logits).sigmoid())
        weak = torch.tensor([.06, .10]).logit()
        self.assertEqual((shared_clone_logits(weak).sigmoid() >= .05).tolist(), [False, True])

    def test_axes_match_gaussian_derivative(self):
        axes = torch.zeros(3, 2, dtype=torch.float64, requires_grad=True)
        logits = torch.zeros(3, 1, dtype=torch.float64, requires_grad=True)
        coords = axes.new_tensor([[.5,1.], [1.,0.], [.5,.25]])
        alpha = .5 * torch.exp(-.5 * (coords * (-axes).exp()).square().sum(-1))
        evidence = DepthVisibility(logits, log_scales=axes)
        evidence.add(torch.arange(3)[None], axes.new_tensor([[8.,10.,8.]]), alpha[None],
                     axes.new_tensor([[10.]]), axes.new_zeros(1),
                     local=coords[None], plane=torch.tensor([[True, True, False]]))
        expected = -torch.log1p(-alpha[0]) - alpha[1].log() - torch.log1p(-alpha[2].detach())
        torch.testing.assert_close(evidence.loss(), expected)
        grad, = torch.autograd.grad(evidence.loss(), axes)
        torch.testing.assert_close(grad, torch.autograd.grad(expected, axes)[0])
        self.assertGreater(grad[0,0],0)
        self.assertLess(grad[1,0],0)
        self.assertTrue((grad[2] == 0).all())

    def test_weak_and_strong_and_conflicting(self):
        op=torch.tensor([.1,.1,.8,.2])
        change=receiver_step(op,torch.tensor([0,1,2]),torch.tensor([0,0,1]),
                             torch.ones(3),2,torch.tensor([True,False,True,True]))
        self.assertGreater(change[0],0.)
        torch.testing.assert_close(change[1:],torch.zeros(3))

    def test_shared_receiver(self):
        op=torch.tensor([.4,.8])
        eligible=torch.tensor([True,True])
        a=receiver_step(op,torch.tensor([0]),torch.tensor([0]),torch.ones(1),1,eligible)
        b=receiver_step(op,torch.tensor([0,0,1]),torch.tensor([0,1,1]),torch.ones(3),2,eligible)
        torch.testing.assert_close(b,a/2)
