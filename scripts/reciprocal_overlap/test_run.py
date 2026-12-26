"""Small independent checks. Run with python3 scripts/reciprocal_overlap/test_run.py."""
import json
import unittest
from pathlib import Path
import numpy as np
from run import TAU, auc, measure, rank_at_gt, reciprocity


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
