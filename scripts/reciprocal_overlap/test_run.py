"""Small independent checks. Run with python3 scripts/reciprocal_overlap/test_run.py."""
import json
import unittest
from pathlib import Path
import numpy as np
from run import (TAU, MIN_PER_CLASS, SCORES, RATIO_SCORES, anatomy_rows,
                 anatomy_summary, auc, mass_shares, measure, rank_at_gt, reciprocity)


class TestReciprocity(unittest.TestCase):
    def setUp(self):
        self.x = np.array([[1, 0], [0, 1], [-1, 0]])
        self.y = np.array([[3, 0], [0, 2]])
        self.a, self.b = np.array([0, 1, -1]), np.array([2, 1])
        self.d = np.abs(np.arange(3)[:, None] - np.arange(3))

    def test_cycles_and_filter(self):
        c,w,h = reciprocity(self.x,self.y,self.a,self.b,self.d)
        self.assertEqual(h.tolist(), [[2,1],[1,0],[-1,-1]])
        k = np.exp(c/TAU)
        p,q = k / k.sum(1,keepdims=True),k.T / k.T.sum(1,keepdims=True)
        for z,r,gt,ref in [(c,w,[-1,1,0],p@q),(c.T,w.T,[0,-1],q@p)]:
            graph=h if len(z)==3 else h.T
            meta, out = measure(z,r,graph,np.array(gt))
            np.testing.assert_allclose(out['cycle'],np.diag(ref))
            np.testing.assert_allclose(out['filtered'],out['near']+out['unknown'])
            np.testing.assert_allclose(out['cycle'],out['filtered']+out['far'])
            self.assertLess(out['filtered'][0],.001)
            self.assertNotEqual(out['pred_filtered'][0],0)
            self.assertGreater(out['cycle'][0],.99)
        _,base=measure(c,w,h,np.array([-1,1,0]))
        _,swap=measure(c,w,h,np.array([1,-1,1]))
        for key in base:
            if not key.startswith('rank_'):
                np.testing.assert_array_equal(base[key],swap[key])

    def test_ties_and_rejection(self):
        self.assertEqual(auc(np.array([True,False]),np.ones(2)),.5)
        self.assertIsNone(auc(np.array([True,True]),np.ones(2)))
        self.assertEqual(rank_at_gt(np.ones((2,3)),np.array([2,-1])).tolist(),[3,-1])
        m,v=measure(np.ones((2,2)),np.full((2,2),.25),np.full((2,2),2),np.array([1,-1]))
        self.assertEqual(v['pred_filtered'].tolist(),[-1,-1])
        self.assertEqual(m['r10_filtered'],0)

    def test_mass_shares(self):
        labels = np.array([0, 0, 1, -1, 0, -1])
        values = dict(near=np.array([2, 1, 0, 0, 0, 1]),
                      far=np.array([1, 0, 1, 0, 0, 0]),
                      cycle=np.array([4, 2, 1, 1, 1, 1]))
        for scale in [1, 1e-5]:
            shares = mass_shares({k: scale * v for k, v in values.items()}, labels)
            np.testing.assert_allclose(shares['retained_share'],
                                       [.75, 1, 0, np.nan, np.nan, np.nan])
            np.testing.assert_allclose(shares['compatible_share'],
                                       [2/3, 1, 0, np.nan, np.nan, np.nan])

    def test_region_population(self):
        n = MIN_PER_CLASS
        gt = np.tile(np.repeat([0, -1], n), 2)
        labels = np.repeat([0, 1], 2*n)
        labels[-1] = -1
        record = dict(pair=1, source='a', target='b')
        scores = {key: (gt >= 0).astype(float) for key in SCORES}
        scores.update(mass_shares(dict(near=np.ones(len(gt)), far=np.zeros(len(gt)),
                                       cycle=np.ones(len(gt))), labels))
        rows = list(anatomy_rows(record, labels, gt, scores, ['head', 'neck']))
        self.assertEqual([r['usable'] for r in rows], [4*n-1, 2*n, 2*n-1])
        self.assertEqual([r['within_region'] for r in rows], [False, True, False])
        self.assertEqual(rows[1]['auc_cycle'], 1)
        self.assertTrue(rows[1]['constant_compatible_share'])
        self.assertEqual(rows[1]['auc_compatible_share'], .5)

    def test_pair_weighting(self):
        def row(pair, source, value):
            scores = {'auc_' + key: value for key in SCORES + RATIO_SCORES}
            return dict(pair=pair, source=source, category_id=0, usable=45,
                        within_region=True, **scores)
        rows = [row(1, 'a', 1), row(1, 'a', 1), row(1, 'b', 0), row(2, 'c', 0)]
        result = anatomy_summary(rows)
        self.assertIsNone(result['annotated']['per_pair']['auc_cycle'])
        self.assertEqual(result['within']['per_group']['auc_cycle'], .5)
        self.assertEqual(result['within']['per_pair']['auc_cycle'], .25)

    def test_cohorts(self):
        with np.load(Path(__file__).with_name('cohort.npz'),allow_pickle=False) as pack:
            meta=json.loads(str(pack['meta']))
            for split,n in [('validation',9),('test',50)]:
                subset=meta[split]
                self.assertEqual(len(subset['pairs']),n)
                sizes=[len(pack[x]) for pair in subset['pairs'] for x in pair[:2]]
                self.assertEqual(sum(sizes),subset['ref'][0])
                for name in subset['off']:
                    self.assertTrue(np.all((-1<=pack[name]) & (pack[name]<7)))


if __name__ == '__main__':
    unittest.main()
