"""Direct descriptor matching for the controlled PartialSMAL oracle."""

import torch

from utils.fmap_util import nn_query


def overlap_variants(similarity, feat_x, feat_y, point, data_x, data_y):
    """Build Y-to-X maps from one pair's frozen, L2-normalized descriptors."""
    selected = []
    direction = f"{data_y['name'][0]} -> {data_x['name'][0]}"
    for role, shape, features in [('X', data_x, feat_x), ('Y', data_y, feat_y)]:
        mask = shape.get('partiality_mask')
        if mask is None or mask.shape != features.shape[:2] or mask.size(0) != 1:
            raise ValueError(f"{direction}: invalid overlap mask on {role}")
        indices = torch.where(mask[0].bool())[0]
        if indices.numel() == 0:
            raise ValueError(f"{direction}: empty GT overlap on {role}")
        selected.append(indices)
    x, y = selected
    # Match the original target-restricted oracle's cdist and tie handling.
    restricted = x[nn_query(feat_x[:, x, :], feat_y)]
    variants = {'A': point, 'B': restricted}
    for label, target, query in [('C', None, None), ('D', x, None),
                                 ('E', None, y), ('F', x, y)]:
        scores = similarity[0]
        if target is not None:
            scores = scores.index_select(0, target)
        if query is not None:
            scores = scores.index_select(1, query)
        logits = scores / 0.1
        local = (logits.log_softmax(0) + logits.log_softmax(1)).argmax(0)
        prediction = local if target is None else target[local]
        if query is not None:
            full = torch.full((feat_y.size(1),), -1, device=y.device, dtype=torch.long)
            full[query] = prediction
            prediction = full
        variants[label] = prediction
    return variants
