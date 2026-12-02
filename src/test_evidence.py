import unittest
import numpy as np
import torch
from candidate_features import Evidence, basis_filters, multiscale
from train_head import Ranker, ranks


class EvidenceTests(unittest.TestCase):
    def test_temporal_and_frequency_filters_reconstruct(self):
        for n in [7,18,63]:
            np.testing.assert_allclose(basis_filters(n,'temporal').sum(0),np.eye(n),atol=1e-6)
            np.testing.assert_allclose(basis_filters(n,'spectral').sum(0),1,atol=1e-6)

    def test_constant_signal_has_no_ac_evidence(self):
        for mode in ['temporal','spectral']:
            np.testing.assert_allclose(multiscale(np.ones((3,7),np.float32),np.arange(7,dtype=np.float32),mode),0,atol=1e-6)

    def test_population_counts_do_not_repeat_personal_edges(self):
        a=np.array([0,1,0,1,0,2,0,2]);b=np.array([0,2,0,2,0,2,0,2]);h={0:a,1:b}
        E=Evidence(h,{k:[v] for k,v in h.items()},np.zeros((3,2)),np.eye(3,dtype=np.float32),np.arange(3),np.arange(3))
        np.testing.assert_array_equal(E.other_transition(0,a),[0,0,4])
        _,nbr,pop,_,personal=E.conditional_evidence(a,E.similarity(np.array([a[-1]]),a[:-1])[0])
        for v in [nbr,pop,personal]:
            self.assertTrue(np.isfinite(v).all() and (v>=0).all())
            self.assertAlmostEqual(float(v.sum()),1.,places=5)

    def test_context_pool_exports_nonzero_evidence(self):
        rng=np.random.default_rng(21);n=100
        a=np.array([0,1,0,2,0,1,0,1]);b=np.array([1,2,1,2,1,3,1,3]);h={0:a,1:b}
        E=Evidence(h,{k:[v] for k,v in h.items()},rng.random((n,2)),rng.random((n,8)).astype(np.float32),np.arange(n)%4,np.arange(n)%7)
        score=rng.standard_normal(n).astype(np.float32)
        ids,_,_,_,top,context,_=E.query(0,score,pool='context')
        self.assertEqual(len(np.unique(ids)),96)
        np.testing.assert_array_equal(ids[:10],top[:10])
        self.assertGreater(float(np.abs(context).sum()),0)

    def test_single_observed_visit_keeps_training_population_separate(self):
        rng = np.random.default_rng(21)
        n = 100
        train = {0: np.array([0, 1, 0, 1]), 1: np.array([0, 2, 0, 2])}
        evidence = Evidence(train, {user: [seq] for user, seq in train.items()}, rng.random((n, 2)),
                            rng.random((n, 8)).astype(np.float32), np.arange(n) % 4, np.arange(n) % 7)
        score = rng.standard_normal(n).astype(np.float32)
        ids, features, temporal, spectral, _, context, _ = evidence.query(
            0, score, pool='context', query_history=[0])
        np.testing.assert_array_equal(features[:, 2].astype(bool), ids == 0)
        np.testing.assert_array_equal(temporal, 0)
        np.testing.assert_array_equal(spectral, 0)
        self.assertTrue(np.isfinite(context).all())

    def test_local_residual_cannot_cross_large_score_gap(self):
        torch.manual_seed(1);m=Ranker(52,'local')
        with torch.no_grad():m.net[-1].weight.normal_(0,100)
        base=torch.tensor([[1.]*5+[0.]*5]);out=m(torch.randn(1,10,52),base,torch.ones(1,10,dtype=torch.bool))
        self.assertTrue(torch.all((out-base).abs()<=.300001))
        self.assertEqual(set(out.topk(5).indices[0].tolist()),set(range(5)))

    def test_absent_candidate_is_not_a_hit(self):
        r=ranks(np.array([[1,2,3],[4,2,3]]),np.array([2,8]))
        self.assertEqual(r.tolist(),[2,100000])

    def test_group_head_supports_empty_route(self):
        x=torch.randn(2,96,52);b=torch.zeros(2,96);seen=torch.stack([torch.zeros(96,dtype=torch.bool),torch.ones(96,dtype=torch.bool)])
        score,cond,gate=Ranker(52,'routed').components(x,b,seen)
        self.assertTrue(torch.isfinite(score).all() and torch.isfinite(gate).all())
        torch.testing.assert_close(cond.exp().sum(1),torch.ones(2))


if __name__=='__main__':unittest.main(verbosity=2)
