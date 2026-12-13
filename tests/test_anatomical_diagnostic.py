"""Small independent checks on the two non-optimizing descriptor diagnostics."""
import unittest
import torch

from scripts.semantic_overlap.anatomical_diagnostic import gradient_vector, strict_rank_counts


class DiagnosticTest(unittest.TestCase):
    def test_strict_category_mass(self):
        # Head is closer to neck than torso. Two torso vertices with zero cosine
        # beat the single neck with cosine 0.5 at T=1. The tail vertex is farther.
        x = torch.tensor([[1., 0.], [1., 0.], [1., 0.]])
        y = torch.tensor([[0.5, 0.75**0.5], [0., 1.], [0., 1.], [-1., 0.], [1., 0.]])
        ix = torch.tensor([0, 0, -1])
        iy = torch.tensor([1, 2, 2, 6, -1])
        for chunk in (1, 20):
            self.assertEqual(strict_rank_counts(x, y, ix, iy, 1., chunk), (4, 6))
        # Head to hind leg and tail has equal graph distance.
        iy = torch.tensor([5, 6, 6, 6, -1])
        self.assertEqual(strict_rank_counts(x, y, ix, iy, 1., 1), (0, 0))
        # Equal masses across unequal distances receive no strict hit.
        self.assertEqual(strict_rank_counts(x, x[:2], ix, torch.tensor([1, 2]), 1., 1), (0, 2))

    def test_gradient_probe_leaves_optimizer_grads_alone(self):
        p = torch.tensor([2., 3.], requires_grad=True)
        q = torch.tensor([1.], requires_grad=True)
        bce = p.sum()
        aux = -bce
        a = gradient_vector(bce, (p, q), True)
        b = gradient_vector(0.1 * aux, (p, q), False)
        torch.testing.assert_close(a, torch.tensor([1., 1., 0.]))
        torch.testing.assert_close(b, -a * 0.1)
        self.assertIsNone(p.grad)
        self.assertIsNone(q.grad)
