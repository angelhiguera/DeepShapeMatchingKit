"""Offline geometry, rank and reference-isolation checks. Run this file directly."""
import unittest

import numpy as np
from scipy.sparse.csgraph import dijkstra

import profiles
import topk as t


class TestTopK(unittest.TestCase):
    def test_surface_and_paths(self):
        points = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]])
        faces = np.array([[0, 1, 2], [2, 3, 0]])
        d, p = t.surface(points, faces)
        np.testing.assert_allclose(t.surface(points*3, faces)[0], d)
        self.assertAlmostEqual(d[0, 2], np.sqrt(2))
        self.assertAlmostEqual(d[1, 3], 2.)
        self.assertEqual(len(t.path(p, 1, 3)), 3)
        self.assertEqual(t.path(p, 1, -1), [])

    def test_semantic_paths_against_explicit_walks(self):
        # A chain with a gap in its annotation. Test arrival and length separately.
        n = 9
        g = np.diag(np.arange(1., n), k=1)
        d, pred = dijkstra(g+g.T, return_predecessors=True)
        lab = np.array([0, 0, -1, 1, 1, 1, -1, 0, 0])
        f = profiles.features(dict(dist=d, pred=pred), lab, [0, 1], count=n)
        for i in range(n):
            for c in (0, 1):
                arrival, length = [], []
                for root in range(n):
                    if i == root:
                        continue
                    walk = t.path(pred, root, i)[::-1]
                    hits = [v for v in walk if lab[v] == c]
                    if not hits:
                        continue
                    arrival.append(d[i, hits[0]])
                    length.append(sum(.5*d[x, y]*(int(lab[x] == c)+int(lab[y] == c))
                                      for x, y in zip(walk, walk[1:])))
                expected = np.quantile([arrival, length], profiles.QUANTILES, axis=1).T
                np.testing.assert_allclose(f['profile'][i, c], expected)
        for matrix in profiles.distances(f, f).values():
            np.testing.assert_allclose(matrix.diagonal(), 0)

    def test_maps_votes_and_gt_isolation(self):
        i = np.arange(120)
        d = np.abs(i[:, None]-i[None, :])/120
        hood, radius = t.neighbors(d)
        mesh = dict(nn=i, sim=np.linspace(.5, 1., len(i)), dist=d, hood=hood, radius=radius)
        c, orders = t.rank(mesh, mesh, d, .2)
        np.testing.assert_array_equal(c['votes_ab'], 50)
        np.testing.assert_array_equal(c['votes_ba'], 50)
        for group in orders:
            for ids in group.values():
                self.assertEqual(len(set(c['u'][ids[:100]])), 100)
                self.assertEqual(len(set(c['v'][ids[:100]])), 100)
        self.assertEqual(len(c['u']), len(i))
        np.testing.assert_array_equal(orders[0]['native'], i[::-1])
        np.testing.assert_array_equal(orders[1]['semantic_local'], i[::-1])
        gt = i.copy()
        gt[::2] = -1
        e = t.evaluate(mesh, mesh, gt, i, c)
        self.assertTrue(np.all(np.isinf(e[0][::2])))
        self.assertTrue(np.all(np.isinf(e[2][::2])))
        self.assertTrue(np.all(e[1] == 0))
        np.testing.assert_array_equal(orders[0]['native'], i[::-1])

    def test_packing_and_ceiling(self):
        u, v = np.array([0, 0, 1, 2]), np.array([0, 1, 0, 2])
        self.assertEqual(t.distinct(np.arange(4), u, v).tolist(), [0, 3])
        self.assertEqual(t.ceiling(u, v, np.ones(4, bool), (3, 3)), 3)
        i = np.arange(3)
        d = np.abs(i[:, None]-i[None, :])*.03
        self.assertEqual(t.spaced(i, i, i, d, d, relax=False).tolist(), [0, 2])
        self.assertEqual(t.spaced(i, i, i, d, d).tolist(), [0, 2, 1])

    def test_tied_profiles(self):
        lab = np.zeros(20, dtype=int)
        gt = np.arange(20)
        row, = profiles.diagnostics(1, 'a', 'b', lab, lab, gt, {'flat': np.zeros((20, 20))})
        self.assertAlmostEqual(row['flat_win'], .5)
        self.assertAlmostEqual(row['flat_r10'], .1)


if __name__ == '__main__':
    unittest.main()
