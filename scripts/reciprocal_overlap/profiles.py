"""Semantic profiles on edge paths. All geometry and feature construction is reference-free."""
import numpy as np
from scipy.spatial.distance import cdist

QUANTILES = (.1, .25, .5, .75, .9)
LANDMARKS = 96


def landmarks(dist, labels, shared, count):
    """Farthest-point samples including a representative of every shared region."""
    best = [int(dist.mean(1).argmin())]
    nearest = dist[best[0]].copy()
    while len(best) < min(count, len(dist)):
        k = int(nearest.argmax())
        best.append(k)
        nearest = np.minimum(nearest, dist[k])
    for c in shared:
        if c not in labels[best]:
            idx = np.flatnonzero(labels == c)
            best.append(int(idx[dist[np.ix_(idx, idx)].mean(1).argmin()]))
    return np.array(best)


def features(mesh, labels, shared, count=LANDMARKS):
    """Quantiles of first arrival and observed in-region length along sampled shortest paths."""
    dist = mesh['dist']
    roots = landmarks(dist, labels, shared, count)
    pred = mesh['pred'][roots].copy()
    vertices = np.arange(len(dist))[None, :]
    pred[pred < 0] = np.broadcast_to(vertices, pred.shape)[pred < 0]
    row = np.arange(len(roots))[:, None]
    root_d = dist[roots]
    # Doubling the path length each pass covers every vertex-to-root path in log n passes.
    steps = [pred]
    while not np.all(steps[-1] == roots[:, None]):
        parent = steps[-1]
        nxt = parent[row, parent]
        if np.array_equal(nxt, parent):
            raise ValueError('Semantic paths need connected meshes')
        steps.append(nxt)
    parts, mins, radial = [], [], []
    seg = dist[vertices, pred]
    for c in shared:
        belongs = labels == c
        mins.append(dist[:, belongs].min(axis=1))
        radial.append(np.quantile(dist[:, belongs], QUANTILES, axis=1).T)
        # Each endpoint contributes half an edge. Unlabeled endpoints cast no vote.
        length = seg * (.5*belongs[None, :] + .5*belongs[pred])
        last = np.where(belongs[None, :], root_d, -np.inf)
        for parent in steps:
            length += length[row, parent]
            last = np.maximum(last, last[row, parent])
        reached = (last >= 0) & (root_d > 0)
        arrival = np.where(reached, np.maximum(0., root_d-last), np.nan)
        length[~reached] = np.nan
        # A vertex alone in its category can have a zero-length self path only.
        missing = ~reached.any(0)
        arrival[:, missing] = 0.
        length[:, missing] = 0.
        parts.append(np.stack([np.nanquantile(v, QUANTILES, axis=0).T
                               for v in (arrival, length)], axis=1))
    return dict(profile=np.stack(parts, axis=1), minimum=np.stack(mins, axis=1),
                radial=np.stack(radial, axis=1),
                paths=pred[:12].copy(), landmarks=len(roots))


def distances(a, b):
    """Equal weight to each shared region, each statistic and each quantile."""
    def difference(key):
        x, y = [m[key].reshape(len(m[key]), -1) for m in (a, b)]
        return cdist(x, y, metric='cityblock') / x.shape[1]
    return {key: difference(key) for key in ('minimum', 'radial', 'profile')}


def diagnostics(pair, source, target, labels, other, gt, matrices):
    """Only for evaluation. Each alternative belongs to the same annotated part as the GT."""
    known = np.flatnonzero((labels >= 0) & (gt >= 0))
    same = known[labels[known] == other[gt[known]]]
    for c in np.unique(labels[same]):
        q = same[labels[same] == c]
        j = np.flatnonzero(other == c)
        if len(j) < 2:
            continue
        row = dict(pair=pair, source=source, target=target, region=int(c), queries=len(q),
                   candidates=len(j))
        for key, matrix in matrices.items():
            s = matrix[np.ix_(q, j)]
            truth = matrix[q, gt[q]][:, None]
            better = (s < truth).sum(1)
            ties = (s == truth).sum(1)
            row[key + '_win'] = float((1-(better+.5*(ties-1))/(len(j)-1)).mean())
            row[key + '_r10'] = float(np.clip(((len(j)+9)//10 - better)/ties, 0, 1).mean())
        yield row
