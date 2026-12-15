"""Pair-conditioned overlap head inspired by DPFM, not a reproduction."""
import torch
from torch import nn


class PairOverlapHead(nn.Module):
    """Shared bidirectional cross-attention and per-vertex overlap logits."""
    def __init__(self, feature_dim=128, num_heads=4, use_dino=False):
        super().__init__()
        self.attention = nn.MultiheadAttention(feature_dim, num_heads, batch_first=True)
        self.refine = nn.Sequential(nn.Linear(2 * feature_dim, feature_dim),
                                    nn.ReLU(), nn.Linear(feature_dim, feature_dim))
        self.predict = nn.Sequential(nn.Linear(feature_dim, feature_dim),
                                     nn.ReLU(), nn.Linear(feature_dim, 1))
        self.dino_projection = None
        if use_dino:
            # Construct the historical head first so all common weights match
            # under the same seed, including the original refinement columns.
            original = self.refine[0]
            wider = nn.Linear(original.in_features + 128, feature_dim)
            with torch.no_grad():
                wider.weight[:, :original.in_features].copy_(original.weight)
                wider.bias.copy_(original.bias)
            self.refine[0] = wider
            self.dino_projection = nn.Linear(768, 128)

    def _direction(self, source, target, dino):
        message, _ = self.attention(source, target, target, need_weights=False)
        inputs = (source, message)
        if self.dino_projection is not None:
            inputs += (self.dino_projection(dino),)
        refined = source + self.refine(torch.cat(inputs, dim=-1))
        return self.predict(refined).squeeze(-1)

    def forward(self, features_x, features_y, dino_x=None, dino_y=None):
        # Both directions use the original descriptors, with shared weights.
        return (self._direction(features_x, features_y, dino_x),
                self._direction(features_y, features_x, dino_y))
