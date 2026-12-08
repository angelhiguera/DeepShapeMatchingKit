"""Group-wise Rank-n-Contrast, adapted from UniMatch equations (4)-(6)."""
import torch
import torch.nn.functional as F


def _prepare(features, region_ids, text_embeddings):
    if features.ndim != 2 or text_embeddings.ndim != 2:
        raise ValueError('Expected [N,D] features and [K,L] text embeddings')
    if region_ids.ndim != 1 or len(region_ids) != len(features):
        raise ValueError('Expected one region ID per vertex')
    if region_ids.dtype != torch.long:
        raise ValueError('Region IDs must be int64')
    ids = region_ids.to(features.device)
    if torch.any(ids < -1) or torch.any(ids >= len(text_embeddings)):
        raise ValueError('Region IDs out of range; -1 means unlabelled')
    valid = ids >= 0
    if not valid.any():
        raise ValueError('Shape has no annotated vertices')
    groups, compact = torch.unique(ids[valid], sorted=True, return_inverse=True)
    labels = text_embeddings.detach().to(device=features.device, dtype=torch.float32)[groups]
    if not torch.isfinite(labels).all() or torch.any(labels.norm(dim=-1) == 0):
        raise ValueError('Invalid text embeddings for annotated regions')
    return F.normalize(features[valid].float(), dim=-1), compact, F.normalize(labels, dim=-1)


def groupwise_rnc_loss(features_x, features_y, region_ids_x, region_ids_y,
                       text_embeddings_x, text_embeddings_y, *, temperature=0.1,
                       chunk_size=256, symmetric=True, tie_eps=1e-6):
    """Cosine feature similarity; cosine-distance ranks; sum over group members.

    Inputs are unbatched. Region IDs index the corresponding embedding table.
    ID -1 excludes an unlabelled vertex from the auxiliary loss only.
    Temperature, symmetric reduction and near-tie tolerance are adaptation choices.
    """
    if temperature <= 0 or chunk_size <= 0 or tie_eps < 0:
        raise ValueError('Invalid temperature, chunk size or tie tolerance')
    x, ix, tx = _prepare(features_x, region_ids_x, text_embeddings_x)
    y, iy, ty = _prepare(features_y, region_ids_y, text_embeddings_y)
    if x.device != y.device or x.shape[1] != y.shape[1] or tx.shape[1] != ty.shape[1]:
        raise ValueError('Incompatible feature or embedding dimensions/devices')

    def directional(a, b, ia, ib, ta, tb):
        # For each source region and reference target region j, keep all
        # target groups k that are at least as distant semantically as j.
        similarity = ta @ tb.T
        allowed = similarity[:, None, :] <= similarity[:, :, None] + tie_eps
        members = [torch.where(ib == k)[0] for k in range(len(tb))]
        total = a.new_zeros(())
        for start in range(0, len(a), chunk_size):
            end = min(start + chunk_size, len(a))
            logits = a[start:end] @ b.T / temperature
            log_mass = torch.stack([
                torch.logsumexp(logits[:, group], dim=1) for group in members
            ], dim=1)
            log_denom = torch.logsumexp(
                log_mass[:, None, :].masked_fill(~allowed[ia[start:end]], -torch.inf),
                dim=-1,
            )
            total = total + (log_denom - log_mass).sum()
        return total / (len(a) * len(tb))

    loss = directional(x, y, ix, iy, tx, ty)
    if symmetric:
        loss = 0.5 * (loss + directional(y, x, iy, ix, ty, tx))
    return loss
