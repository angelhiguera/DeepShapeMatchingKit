"""Pair-conditioned overlap head inspired by DPFM, not a reproduction."""
import torch
from torch import nn


class PairOverlapHead(nn.Module):
    """Shared bidirectional cross-attention and per-vertex overlap logits."""
    def __init__(self, feature_dim=128, num_heads=4):
        super().__init__()
        self.attention = nn.MultiheadAttention(feature_dim, num_heads, batch_first=True)
        self.refine = nn.Sequential(nn.Linear(2 * feature_dim, feature_dim),
                                    nn.ReLU(), nn.Linear(feature_dim, feature_dim))
        self.predict = nn.Sequential(nn.Linear(feature_dim, feature_dim),
                                     nn.ReLU(), nn.Linear(feature_dim, 1))

    def _direction(self, source, target):
        message, _ = self.attention(source, target, target, need_weights=False)
        refined = source + self.refine(torch.cat((source, message), dim=-1))
        return self.predict(refined).squeeze(-1)

    def forward(self, features_x, features_y):
        # Both directions use the original descriptors, with shared weights.
        return self._direction(features_x, features_y), self._direction(features_y, features_x)
