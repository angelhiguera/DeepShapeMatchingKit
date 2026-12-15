"""Network-level checks for optional late DINO fusion. Run from the repository root."""
import unittest

import torch
from torch.nn import functional as F
from networks.semantic_overlap_network import SemanticOverlapNet
from losses.groupwise_rnc import anatomical_rnc_loss


def shape(n):
    eye = torch.eye(n)[None]
    return dict(dino=torch.randn(1, n, 768),
                operators=dict(mass=torch.ones(1, n), L=eye, evals=torch.arange(n)[None],
                               evecs=eye, gradX=eye, gradY=eye))


class TestDinoRefinement(unittest.TestCase):
    def test_inference_symmetry_and_gradients(self):
        torch.manual_seed(42)
        net = SemanticOverlapNet(8, 2, use_dino=True).eval()
        x, y = shape(5), shape(7)
        fx, fy, lx, ly = net(x, y)
        self.assertEqual([v.shape for v in (fx, fy, lx, ly)],
                         [(1, 5, 8), (1, 7, 8), (1, 5), (1, 7)])
        for actual, expected in zip(net(y, x), (fy, fx, ly, lx)):
            torch.testing.assert_close(actual, expected)
        aux = anatomical_rnc_loss(fx[0], fy[0], torch.arange(5), torch.arange(7))
        head_params = tuple(net.overlap_head.parameters())
        grads = torch.autograd.grad(aux, head_params, retain_graph=True, allow_unused=True)
        self.assertTrue(all(g is None for g in grads))
        bce = (F.softplus(lx).mean() + F.softplus(-ly).mean()) / 2
        (bce + .1 * aux).backward()
        self.assertTrue(all(p.grad is not None and p.grad.isfinite().all() for p in net.parameters()))
        self.assertGreater(net.overlap_head.dino_projection.weight.grad.norm().item(), 0)

    def test_historical_head_formula_and_state(self):
        torch.manual_seed(42)
        net = SemanticOverlapNet(8, 2).eval()
        state = net.state_dict()
        self.assertFalse(any("projection" in k for k in state))
        reloaded = SemanticOverlapNet(8, 2, use_dino=False).eval()
        reloaded.load_state_dict(state, strict=True)
        x, y = shape(5), shape(7)
        fx, fy, lx, ly = reloaded(x, y)
        head = net.overlap_head
        for a, b, actual in ((fx, fy, lx), (fy, fx, ly)):
            message, _ = head.attention(a, b, b, need_weights=False)
            expected = head.predict(a + head.refine(torch.cat((a, message), dim=-1)))
            torch.testing.assert_close(actual, expected.squeeze(-1), rtol=0, atol=0)


if __name__ == "__main__":
    unittest.main()
