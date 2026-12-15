"""Overlap-only network for the controlled semantic supervision experiment."""
from torch import nn
from utils.registry import NETWORK_REGISTRY
from networks.diffusion_a_network import DiffusionNet_A
from networks.pair_overlap_head import PairOverlapHead


@NETWORK_REGISTRY.register()
class SemanticOverlapNet(nn.Module):
    """Same inference architecture regardless of the auxiliary training loss."""
    def __init__(self, feature_dim=128, num_heads=4, use_dino=False):
        super().__init__()
        self.feature_extractor = DiffusionNet_A(
            in_channels=768,
            out_channels=feature_dim,
            hidden_channels=feature_dim,
            n_block=4,
            dropout=True,
            with_gradient_features=True,
            with_gradient_rotations=True,
            input_type="dino",
        )
        self.overlap_head = PairOverlapHead(feature_dim, num_heads, use_dino=use_dino)

    def forward(self, data_x, data_y):
        features_x = self.feature_extractor(data=data_x)
        features_y = self.feature_extractor(data=data_y)
        logits_x, logits_y = self.overlap_head(features_x, features_y, data_x["dino"], data_y["dino"])
        return features_x, features_y, logits_x, logits_y
