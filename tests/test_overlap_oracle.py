import unittest

import torch
from torch.nn.functional import normalize

from utils.fmap_util import nn_query
from utils.overlap_oracle import overlap_variants


class OverlapOracleTest(unittest.TestCase):
    def setUp(self):
        rng = torch.Generator().manual_seed(7)
        self.x, self.y = [normalize(torch.randn(1, n, 4, generator=rng), dim=-1)
                          for n in (11, 7)]
        self.target = torch.tensor([1, 4, 5, 9])
        self.query = torch.tensor([0, 3, 5])
        self.shapes = []
        for n, keep in [(11, self.target), (7, self.query)]:
            mask = torch.zeros(1, n)
            mask[:, keep] = 1
            self.shapes.append({'name': ['mesh'], 'partiality_mask': mask})

    def variants(self):
        return overlap_variants(self.x @ self.y.mT, self.x, self.y,
                                nn_query(self.x, self.y), *self.shapes)

    def test_six_maps(self):
        variants = self.variants()
        torch.testing.assert_close(variants['A'], nn_query(self.x, self.y))
        torch.testing.assert_close(variants['B'], self.target[nn_query(self.x[:, self.target], self.y)])
        for label in 'CDEF':
            x = self.target if label in 'DF' else torch.arange(11)
            y = self.query if label in 'EF' else torch.arange(7)
            logits = 10 * self.y[0, y] @ self.x[0, x].T
            confidence = logits.softmax(0) * logits.softmax(1)
            expected = torch.full((7,), -1)
            expected[y] = x[confidence.argmax(1)]
            torch.testing.assert_close(variants[label], expected)

    def test_empty_masks(self):
        for shape, role in zip(self.shapes, 'XY'):
            saved = shape['partiality_mask'].clone()
            shape['partiality_mask'].zero_()
            with self.assertRaisesRegex(ValueError, f'empty GT overlap on {role}'):
                self.variants()
            shape['partiality_mask'] = saved
