import argparse
import unittest

import torch
from arguments import OptimizationParams
from utils.gabor_track_scale import ConflictGuard
from utils.gabor_visibility import DepthVisibility


class TestConflictGuard(unittest.TestCase):
    def test_opt_in(self):
        parser = argparse.ArgumentParser()
        params = OptimizationParams(parser)
        self.assertFalse(params.extract(parser.parse_args([])).gabor_conflict_guard)
        self.assertTrue(params.extract(parser.parse_args(['--gabor_conflict_guard'])).gabor_conflict_guard)

    def test_seed_decay_axis_and_row_identity(self):
        guard = ConflictGuard(torch.zeros(3, 2), 2)
        guard.seed(torch.tensor([True, False, False]))
        self.assertEqual(guard.current(None).tolist(), [True, False, False])
        blocked = torch.tensor([[False, False], [True, False], [False, False]])
        self.assertTrue(torch.equal(guard.advance(blocked), blocked))
        # Live order: new child, original 2, original 1, new child.
        mapping = (4, torch.tensor([1, 2]), torch.tensor([2, 1]))
        self.assertEqual(guard.current(mapping).tolist(), [False, False, True, False])
        self.assertTrue(torch.equal(guard.advance(torch.zeros_like(blocked)), blocked))
        self.assertEqual(guard.current(None).tolist(), [False, True, False])
        self.assertFalse(guard.advance(torch.zeros_like(blocked)).any())
        self.assertFalse(guard.current(mapping).any())

    def run_hits(self, conflict, alpha):
        logits = torch.nn.Parameter(torch.zeros(3,1))
        scales = torch.nn.Parameter(torch.zeros(3,2))
        vis = DepthVisibility(logits, log_scales=scales)
        vis.conflict = conflict
        vis.add(torch.tensor([[0,1,2]]),torch.tensor([[1.,2.,2.]]),
                torch.tensor([alpha]),torch.tensor([[2.]]),torch.zeros(1),
                local=torch.ones(1,3,2),plane=torch.ones(1,3,dtype=torch.bool))
        loss = vis.loss()
        loss.backward()
        return loss.detach(), logits.grad[:,0], scales.grad

    def test_preserves_front_penalty_safe_receivers_and_forward(self):
        base = self.run_hits(None,[.1,.15,.55])
        fixed = self.run_hits(torch.tensor([True,True,False]),[.1,.15,.55])
        torch.testing.assert_close(fixed[0],base[0])
        for a,b in zip(base[1:],fixed[1:]):
            torch.testing.assert_close(a[[0,2]],b[[0,2]])
            self.assertTrue((b[0]>0).all() and (b[2]<0).all())
            self.assertTrue((a[1]<0).all() and (b[1]==0).all())

    def test_no_safe_alternative_keeps_weak_band(self):
        conflict = torch.ones(3,dtype=torch.bool)
        base = self.run_hits(None,[.1,.2,.1])
        guarded = self.run_hits(conflict,[.1,.2,.1])
        for a,b in zip(base,guarded):
            torch.testing.assert_close(a,b)
        # Two .6 receivers already reach .84, no further reward to either.
        _,opacity,axes = self.run_hits(conflict,[.1,.6,.6])
        self.assertTrue((opacity[1:]==0).all() and (axes[1:]==0).all())
        self.assertGreater(float(opacity[0]),0)

    def test_no_guarded_rows_matches_original(self):
        for a,b in zip(self.run_hits(None,[.2,.6,.7]),
                       self.run_hits(torch.zeros(3,dtype=torch.bool),[.2,.6,.7])):
            torch.testing.assert_close(a,b)


if __name__=='__main__':
    unittest.main()
