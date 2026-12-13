"""Numerical and frozen-subset checks. Run with python -m unittest discover -s tests."""
from collections import Counter
import importlib.util
import json
import math
from pathlib import Path
import unittest

import numpy as np
import torch
import trimesh

from scripts.semantic_overlap.anatomy import CATEGORIES, DISTANCES
from scripts.semantic_overlap.prepare_anatomical_subset import vertex_labels, direction_stats

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("rnc", ROOT / "losses/groupwise_rnc.py")
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
loss = module.anatomical_rnc_loss
HEAD, NECK, TORSO, HIP, FORE, HIND, TAIL = range(7)
EXPECTED = (
    (0, 1, 2, 3, 3, 4, 4), (1, 0, 1, 2, 2, 3, 3), (2, 1, 0, 1, 1, 2, 2),
    (3, 2, 1, 0, 2, 1, 1), (3, 2, 1, 2, 0, 3, 3), (4, 3, 2, 1, 3, 0, 2),
    (4, 3, 2, 1, 3, 2, 0))


def reference(x, y, ix, iy, tau):
    """Direct float64 scalar sums over vertices, with no compact IDs or masks."""
    terms = []
    for vec, a in zip(x, ix):
        if a < 0:
            continue
        mass = Counter()
        for other, b in zip(y, iy):
            if b >= 0:
                cosine = np.dot(vec, other) / (np.linalg.norm(vec) * np.linalg.norm(other))
                mass[b] += math.exp(cosine / tau)
        for c in mass:
            denom = sum(v for b, v in mass.items() if EXPECTED[a][b] >= EXPECTED[a][c])
            terms.append(math.log(denom / mass[c]))
    return np.mean(terms) if terms else 0.


def row(rid, primary, relation="single_category", confidence="high", views=(1,)):
    return dict(partfield_id=rid, primary=primary, relation=relation, confidence=confidence, views=views)


class TestAnatomicalRnC(unittest.TestCase):
    def test_graph(self):
        self.assertEqual(DISTANCES, EXPECTED)
        self.assertEqual([DISTANCES[HIND][k] for k in (TORSO, FORE, HEAD)], [2, 3, 4])

    def test_split_regions_pool_mass_and_keep_original_ids(self):
        # Three disconnected triangles. The two foreleg components have cosine 1 and 0,
        # the head component has cosine -1. Each triangle has three eligible vertices.
        vertices = [[x + dx, dy, 0] for x in (0, 2, 4) for dx, dy in ((0, 0), (1, 0), (0, 1))]
        mesh = trimesh.Trimesh(vertices, np.arange(9).reshape(3, 3), process=False)
        x = torch.tensor([[1., 0.]])
        y = torch.tensor([[1., 0.], [0., 1.], [-1., 0.]]).repeat_interleave(3, dim=0)
        expected = 0.5 * math.log1p(math.exp(-1) / (math.e + 1))
        for raw in ([10, 10, 30], [10, 20, 30]):
            ids = sorted(set(raw))
            rows = [row(i, "head" if i == 30 else "foreleg") for i in ids]
            evidence = [dict(partfield_id=i, images=[dict(qualified=True, view=1)]) for i in ids]
            regions, categories = vertex_labels(mesh, np.array(raw), rows, evidence)
            np.testing.assert_array_equal(regions, np.repeat(raw, 3))
            np.testing.assert_array_equal(categories, [FORE] * 6 + [HEAD] * 3)
            actual = loss(x, y, torch.tensor([HIND]), torch.from_numpy(categories),
                          temperature=1., symmetric=False)
            self.assertAlmostEqual(actual.item(), expected, places=6)

    def test_exclusion_predicates(self):
        rows = [row(0, "tail"), row(1, "tail", confidence="medium"), row(2, "tail", "composition"),
                row(3, None, "uncertainty"), row(4, None, "unknown"), row(5, "ear"),
                row(6, "tail", views=(2,)), row(7, "tail", confidence="low")]
        faces = np.arange(24).reshape(-1, 3)
        vertices = [[x + dx, dy, 0] for x in range(0, 16, 2) for dx, dy in ((0, 0), (1, 0), (0, 1))]
        mesh = trimesh.Trimesh(vertices + [[100, 0, 0]], faces, process=False)
        selection = [dict(partfield_id=i, images=[dict(qualified=True, view=1),
                                                   dict(qualified=False, view=2)]) for i in range(8)]
        _, labels = vertex_labels(mesh, np.arange(8), rows, selection)
        np.testing.assert_array_equal(labels, [TAIL] * 3 + [-1] * 22)

    def test_scalar_reference_chunks_gradients_and_symmetry(self):
        rng = np.random.default_rng(42)
        x, y = [torch.tensor(rng.normal(size=(n, 4)), dtype=torch.float32, requires_grad=True)
                for n in (6, 8)]
        ix = torch.tensor([HIND, HIND, TAIL, -1, TAIL, HIP])
        iy = torch.tensor([HEAD, TORSO, FORE, TORSO, -1, NECK, HEAD, -1])
        args = (x, y, ix, iy)
        xx, yy = [v.detach().numpy().astype(float) for v in (x, y)]
        xy = reference(xx, yy, ix.tolist(), iy.tolist(), 0.1)
        yx = reference(yy, xx, iy.tolist(), ix.tolist(), 0.1)
        self.assertAlmostEqual(loss(*args, symmetric=False).item(), xy, places=5)
        small = loss(*args, chunk_size=1)
        full = loss(*args, chunk_size=999)
        self.assertAlmostEqual(full.item(), (xy + yx) / 2, places=5)
        torch.testing.assert_close(small, full)
        torch.testing.assert_close(small, loss(y, x, iy, ix))
        for a, b, ids in zip(torch.autograd.grad(small, (x, y)), torch.autograd.grad(full, (x, y)), (ix, iy)):
            torch.testing.assert_close(a, b)
            self.assertTrue(a.isfinite().all() and a[ids >= 0].norm() > 0)
            self.assertEqual(a[ids < 0].norm().item(), 0.)

    def test_ties_singleton_and_one_informative_direction(self):
        x = torch.tensor([[1., 0.]])
        y = torch.tensor([[1., 0.], [0., 1.]])
        ix = torch.tensor([TORSO])
        for labels, expected in (([HIP, FORE], math.log1p(math.e) - 0.5),
                                 ([HIP, HEAD], math.log1p(1 / math.e) / 2)):
            iy = torch.tensor(labels)
            self.assertAlmostEqual(loss(x, y, ix, iy, symmetric=False, temperature=1.).item(), expected, places=6)
            self.assertEqual(loss(y, x, iy, ix, symmetric=False).item(), 0.)
            self.assertAlmostEqual(loss(x, y, ix, iy, temperature=1.).item(), expected / 2, places=6)
        tied = direction_stats({"torso": 3}, {"hindquarters": 5, "foreleg": 2}, 6)
        self.assertEqual(tied["fractions_of_all_vertices"]["tie_only"], 0.5)

    def test_empty_and_trivial_keep_bce_gradient(self):
        for a, b in (([-1, -1], [HEAD]), ([HIP, HIP], [-1]), ([HIP, HIP], [HEAD])):
            x, y = torch.randn(2, 3, requires_grad=True), torch.randn(1, 3, requires_grad=True)
            aux = loss(x, y, torch.tensor(a), torch.tensor(b))
            self.assertEqual(aux.item(), 0.)
            gx, gy = torch.autograd.grad(aux, (x, y), retain_graph=True)
            self.assertTrue(torch.all(gx == 0) and torch.all(gy == 0))
            bce = torch.nn.functional.binary_cross_entropy_with_logits(x[:, 0], torch.ones(2))
            (bce + 0.1 * aux).backward()
            self.assertTrue(torch.all(x.grad[:, 0] != 0))

    def test_frozen_inventory(self):
        root = ROOT / "research-results/semantic-overlap/anatomical-rnc/subset"
        subset = json.loads((root / "manifest.json").read_text())
        self.assertEqual((len(subset["meshes"]), len(subset["pairs"])), (13, 5))
        self.assertEqual(sum(m["eligible_vertices"] for m in subset["meshes"].values()), 17803)
        for name, info in subset["meshes"].items():
            with np.load(root / (name + ".npz")) as data:
                ids = data["anatomical_ids"]
                self.assertEqual(dict(Counter(CATEGORIES[i] for i in ids if i >= 0)), info["categories"])
                if name == "cuts_10_wolf_01":
                    wolf = ids[data["vertex_partfield_ids"] == 860]
                    self.assertEqual(len(wolf), 344)
                    self.assertTrue(np.all(wolf == -1))
        for pair in subset["pairs"]:
            self.assertEqual(len(pair["directions"]), 2)
            for d in pair["directions"]:
                self.assertEqual(sum(d["counts"].values()), d["eligible_anchors"])


if __name__ == "__main__":
    unittest.main()
