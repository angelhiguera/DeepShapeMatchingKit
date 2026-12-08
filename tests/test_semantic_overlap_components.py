"""CPU smoke tests; run python tests/test_semantic_overlap_components.py."""
import importlib.util
import math
from pathlib import Path
import unittest
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]

def load(name, path):
    spec = importlib.util.spec_from_file_location(name, ROOT / path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module

groupwise_rnc_loss = load("groupwise_rnc", "losses/groupwise_rnc.py").groupwise_rnc_loss
PairOverlapHead = load("pair_overlap_head", "networks/pair_overlap_head.py").PairOverlapHead


class TestComponents(unittest.TestCase):
    def test_brute_force_and_gradients(self):
        torch.manual_seed(7)
        x = torch.randn(5, 4, requires_grad=True)
        y = torch.randn(7, 4, requires_grad=True)
        ix = torch.tensor([0, 0, 1, 2, -1])
        iy = torch.tensor([1, 0, 1, 2, 2, -1, 0])
        tx, ty = torch.eye(3), torch.eye(3)
        tau = 0.1
        expected = []
        for i in range(len(x)):
            if ix[i] < 0:
                continue
            for j in range(len(ty)):
                numerator, denominator = [], []
                for k in range(len(y)):
                    if iy[k] < 0:
                        continue
                    z = F.cosine_similarity(x[i], y[k], dim=0) / tau
                    if iy[k] == j:
                        numerator.append(z)
                    if (tx[ix[i]] @ ty[iy[k]]) <= (tx[ix[i]] @ ty[j]):
                        denominator.append(z)
                expected.append(torch.logsumexp(torch.stack(denominator), 0)
                                - torch.logsumexp(torch.stack(numerator), 0))
        loss = groupwise_rnc_loss(x, y, ix, iy, tx, ty,
                                  temperature=tau, symmetric=False, chunk_size=2)
        torch.testing.assert_close(loss, torch.stack(expected).mean())
        loss.backward()
        self.assertTrue(torch.isfinite(x.grad).all())
        self.assertTrue(torch.isfinite(y.grad).all())
        self.assertEqual(x.grad[-1].abs().sum().item(), 0)
        self.assertEqual(y.grad[5].abs().sum().item(), 0)
        perm = torch.randperm(len(y))
        torch.testing.assert_close(loss, groupwise_rnc_loss(x, y[perm], ix, iy[perm], tx, ty,
                                                           symmetric=False))

    def test_ranking_and_ties(self):
        x = torch.tensor([[1., 0.]])
        y = torch.eye(2)
        ix, iy = torch.tensor([0]), torch.tensor([0, 1])
        labels = torch.eye(2)
        good = groupwise_rnc_loss(x, y, ix, iy, labels, labels, symmetric=False)
        bad = groupwise_rnc_loss(x, y.flip(0), ix, iy, labels, labels, symmetric=False)
        self.assertLess(good.item(), bad.item())
        tied = groupwise_rnc_loss(x, x.repeat(2, 1), ix, iy, labels,
                                  labels[0].repeat(2, 1), symmetric=False)
        self.assertAlmostEqual(tied.item(), math.log(2), places=5)

    def test_pair_head(self):
        torch.manual_seed(5)
        head = PairOverlapHead(8, 2)
        x, y = torch.randn(1, 5, 8), torch.randn(1, 7, 8)
        a, b = head(x, y)
        self.assertEqual(a.shape, (1, 5))
        self.assertEqual(b.shape, (1, 7))
        aa, bb = head(y, x)
        torch.testing.assert_close(a, bb)
        torch.testing.assert_close(b, aa)
        loss = F.binary_cross_entropy_with_logits(a, torch.ones_like(a)) + F.binary_cross_entropy_with_logits(b, torch.zeros_like(b))
        loss.backward()
        self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all() for p in head.parameters()))


if __name__ == '__main__':
    unittest.main()
