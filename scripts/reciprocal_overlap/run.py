"""Frozen DINO reciprocity on PartialSMAL. Run from the checkout with the caches."""
import argparse
import base64
import csv
from datetime import datetime
import hashlib
import json
from pathlib import Path
import webbrowser

import numpy as np


HERE = Path(__file__).resolve().parent
TAU = 0.1
SCORES = ("cosine", "cycle", "filtered", "penalty")
RATIO_SCORES = ("retained_share", "compatible_share")
MIN_PER_CLASS = 20


def unit(x):
    x = np.asarray(x, dtype=np.float64)
    norm = np.linalg.norm(x, axis=1, keepdims=True)
    if not np.all(np.isfinite(norm) & (norm > 0)):
        raise ValueError("Non-finite or zero DINO descriptor")
    return x / norm


def reciprocity(x, y, a, b, distances):
    """No GT inputs. Returns the same path contributions for both directions."""
    cosine = unit(x) @ unit(y).T
    # A common offset cancels in both softmaxes. Cosines are in [-1, 1].
    k = np.exp((cosine - 1) / TAU)
    w = (k / k.sum(1, keepdims=True)) * (k / k.sum(0, keepdims=True))
    # Last row and column of this lookup mean unknown, never incompatible.
    lookup = np.pad(distances, ((0, 1), (0, 1)), constant_values=-1)
    hops = lookup[a[:, None], b[None, :]]
    return cosine, w, hops


def auc(y, s):
    """Probability that a positive outranks a negative, half credit for ties."""
    v = np.sort(s[~y])
    if not len(v) or not y.any():
        return None
    return float((np.searchsorted(v, s[y], 'left') +
                  np.searchsorted(v, s[y], 'right')).mean() / (2 * len(v)))


def mass_shares(values, labels):
    """Keep unknown mass in the first denominator. Missing evidence is not 100% agreement."""
    near, far, total = (np.asarray(values[k], dtype=np.float64) for k in ('near', 'far', 'cycle'))
    known = near + far
    valid = (labels >= 0) & (known > 0) & (total > 0)
    missing = np.full(total.shape, np.nan)
    return {
        'retained_share': 1 - np.divide(far, total, out=missing.copy(), where=valid),
        'compatible_share': np.divide(near, known, out=missing, where=valid),
    }


def anatomy_rows(record, labels, gt, values, categories):
    """Compare every score on exactly the same sources, also within each source label."""
    usable = np.isfinite(values['compatible_share']) & np.isfinite(values['retained_share'])
    present = gt >= 0
    for c in [None, *np.unique(labels[labels >= 0]).tolist()]:
        group = np.ones(len(gt), dtype=bool) if c is None else labels == c
        take = group & usable
        truth = present[take]
        pos = int(truth.sum())
        neg = int(len(truth) - pos)
        row = {k: record[k] for k in ('pair', 'source', 'target')}
        row.update(category_id=c, category='all' if c is None else categories[c],
                   vertices=int(group.sum()), usable=len(truth), positives=pos, negatives=neg,
                   excluded=int(group.sum()) - len(truth),
                   within_region=c is not None and min(pos, neg) >= MIN_PER_CLASS)
        for key in SCORES + RATIO_SCORES:
            scores = values[key][take]
            row['auc_' + key] = auc(truth, scores)
            if key in RATIO_SCORES:
                row['constant_' + key] = bool(len(scores) and np.all(scores == scores[0]))
        yield row


def anatomy_summary(rows):
    """Report the group average and a check giving each pair equal weight."""
    overall = [r for r in rows if r['category_id'] is None]
    regions = [r for r in rows if r['within_region']]

    def average(group):
        return {k: float(np.mean([r[k] for r in group])) if group else None
                for k in ('auc_' + key for key in SCORES + RATIO_SCORES)}

    def aggregate(group):
        valid = [r for r in group if r['auc_cycle'] is not None]
        by_pair = {}
        for r in valid:
            by_pair.setdefault(r['pair'], {}).setdefault(r['source'], []).append(r)
        pair_means = [average([average(d) for d in directions.values()])
                      for directions in by_pair.values()]
        return dict(vertices=sum(r['usable'] for r in group), pairs=len(by_pair),
                    directions=sum(len(p) for p in by_pair.values()), groups=len(valid),
                    per_pair=average(pair_means), per_group=average(valid))

    return dict(min_per_class=MIN_PER_CLASS, annotated=aggregate(overall),
                within=aggregate(regions))


def rank_at_gt(scores, gt):
    # Stable ties by original target index. Masked GT entries always miss.
    valid = np.flatnonzero(gt >= 0)
    rank = np.full(len(gt), -1, dtype=int)
    indices = np.arange(scores.shape[1])
    for start in range(0, len(valid), 256):
        q = valid[start:start + 256]
        block = scores[q]
        ref = scores[q, gt[q], None]
        before = (block > ref) | ((block == ref) & (indices < gt[q, None]))
        rank[q] = np.where(np.isfinite(ref[:, 0]), 1 + before.sum(1), scores.shape[1] + 1)
    return rank


def measure(cosine, w, hops, gt, geo=None):
    """Row i is always source vertex i. Ground truth enters only for scoring."""
    present = gt >= 0
    far = hops > 1
    kept = np.where(far, 0., w)
    out = dict(cosine=cosine.max(1), cycle=w.sum(1), filtered=kept.sum(1),
               far=np.where(far, w, 0.).sum(1), unknown=np.where(hops < 0, w, 0.).sum(1))
    out['near'] = np.where((hops >= 0) & ~far, w, 0.).sum(1)
    out['penalty'] = out['filtered'] - out['far']
    meta = dict(vertices=len(gt), mapped=int(present.sum()))
    gt_hops = hops[present, gt[present]]
    meta.update(both_labeled=int((gt_hops >= 0).sum()), blocked_gt=int((gt_hops > 1).sum()))
    for key in SCORES:
        meta['auc_' + key] = auc(present, out[key])
    k = (len(w.T) + 9) // 10
    # The penalty is a vertex score, not a fourth correspondence map.
    kept[far] = -np.inf
    for key, matrix in [('cosine', cosine), ('cycle', w), ('filtered', kept)]:
        pred = matrix.argmax(1)
        pred[~np.isfinite(matrix[np.arange(len(gt)), pred])] = -1
        ranks = rank_at_gt(matrix, gt)
        ok = present & (pred >= 0)
        out['pred_' + key] = pred
        out['rank_' + key] = ranks
        meta['r10_' + key] = float((ranks[present] <= k).mean()) if present.any() else None
        meta['unmatched_' + key] = int((present & ~ok).sum())
        if geo is not None and ok.any() and ok.sum() == present.sum():
            meta['geo_' + key] = float(geo[gt[ok], pred[ok]].mean())
    return meta, out


def checked(path, expected):
    if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
        raise ValueError(f'Unexpected file or vertex order: {path}')
    return path


def off(path):
    lines = (s.partition('#')[0].strip() for s in path.read_text().splitlines())
    lines = (s for s in lines if s)
    first = next(lines)
    if not first.startswith('OFF'):
        raise ValueError(path)
    nv, nf, *_ = map(int, (first[3:].strip() or next(lines)).split())
    xyz = np.array([next(lines).split()[:3] for _ in range(nv)], dtype=np.float64).astype('<f4')
    tri = np.array([next(lines).split()[:4] for _ in range(nf)], dtype='<i8')
    if not np.all(tri[:, 0] == 3) or tri[:, 1:].min() < 0 or tri[:, 1:].max() >= nv:
        raise ValueError(f'Expected triangle OFF: {path}')
    return xyz, np.ascontiguousarray(tri[:, 1:])


def find(roots, rel, required=True):
    for root in roots:
        if (root / rel).is_file():
            return root / rel
    if required:
        raise FileNotFoundError(f'{rel} not found under {roots}. See --data and --fields.')


def mesh(name, roots, fields, spec, labels):
    path = checked(find(roots, 'shapes/' + name + '.off'), spec['off'][name])
    xyz, faces = off(path)
    # Match the cache naming convention in utils.geometry_util.hash_arrays.
    key = hashlib.sha1(xyz.tobytes() + faces.tobytes()).hexdigest() + '_0.npz'
    raw = find(roots, 'dino/' + key, required=False) if fields is None else None
    if raw is not None and key in spec['dino']:
        with np.load(checked(raw, spec['dino'][key]), allow_pickle=False) as pack:
            np.testing.assert_array_equal(xyz, pack['verts'])
            np.testing.assert_array_equal(faces, pack['faces'])
            feats = pack['result']
        origin = key
    else:
        fields = fields or Path('results/semantic_overlap/descriptor-eval/fields')
        export = find([fields], name + '.npz', required=False)
        if export is None:
            raise FileNotFoundError(f'{name}: need frozen dino/{key} or {fields}/{name}.npz')
        with np.load(export, allow_pickle=False) as pack:
            feats = pack['DINO']
        origin = export.name + ':' + hashlib.sha256(feats.tobytes()).hexdigest()
    if feats.shape != (len(xyz), 768) or len(labels) != len(xyz):
        raise ValueError(f'Unexpected DINO shape or label count for {name}: {feats.shape}')
    return xyz, faces, feats, origin


def pack(a, dtype):
    return base64.b64encode(np.asarray(a, dtype=dtype).tobytes()).decode('ascii')


def view(name, xyz, faces, labels, gt, out):
    obj = dict(name=name, xyz=pack(xyz, '<f4'), faces=pack(faces, '<u2'),
               label=pack(labels, 'i1'), gt=pack(gt, '<i4'))
    for key, values in out.items():
        if not key.startswith('rank_'):
            obj[key] = pack(values, '<i4' if key.startswith('pred_') else '<f4')
    return obj


def save_csv(path, rows):
    with path.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(dict.fromkeys(k for row in rows for k in row)))
        writer.writeheader()
        writer.writerows(rows)


def run(args):
    with np.load(HERE / 'cohort.npz', allow_pickle=False) as z:
        info = json.loads(str(z['meta']))
        spec = info[args.split]
        labels = {n: z[n].astype(int) for n in spec['off']}
    distances = np.asarray(info['distances'], dtype=int)
    work = Path('results/semantic_overlap')
    val = args.split == 'validation'
    part = 'train' if val else 'test'
    roots = [work / ('descriptor-eval/train' if val else 'official-test/test'),
             work / 'upstream-partialsmal/PARTIALSMAL' / part,
             Path('../data/PARTIALSMAL') / part, Path('data/PARTIALSMAL') / part]
    if args.data:
        roots = [args.data, args.data / part]
    dest = args.out or Path('results/reciprocal_overlap') / (args.split + datetime.now().strftime('-%Y%m%d-%H%M%S'))
    if dest.exists():
        raise FileExistsError(f'Choose a new output directory: {dest}')
    records, pairs, views, traces, origins = [], [], [], {}, {}
    anatomy = []
    audit_n = audit_hits = 0
    for number, (a, b, hash_ab, hash_ba) in enumerate(spec['pairs'], 1):
        print(f'{number}/{len(spec["pairs"])}   {a}   {b}', flush=True)
        data = {n: mesh(n, roots, args.fields, spec, labels[n]) for n in (a, b)}
        co, w, hops = reciprocity(data[a][2], data[b][2], labels[a], labels[b], distances)
        edges = []
        for u, v, digest in [(a, b, hash_ab), (b, a, hash_ba)]:
            vts = checked(find(roots, f'maps/{u}_{v}.vts'), digest)
            gt = np.loadtxt(vts, dtype=np.int64)
            if gt.shape != labels[u].shape or gt.min() < -1 or gt.max() >= len(labels[v]):
                raise ValueError(f'Invalid directional map: {vts}')
            geo = None
            dist = work / f'descriptor-eval/dist/{v}.npy'
            if val and dist.is_file():
                geo = np.load(checked(dist, spec['dist'][v]), mmap_mode='r')
                if geo.shape != (len(labels[v]),) * 2:
                    raise ValueError(f'Distance matrix does not match {v}')
            mats = (co, w, hops) if u == a else (co.T, w.T, hops.T)
            meta, out = measure(*mats, gt, geo)
            # Independent alignment check on the historical DINO retrieval population.
            if u.split('_')[2:] != v.split('_')[2:] and len(set(labels[v]) - {-1}) >= 2:
                q = np.flatnonzero(gt >= 0)
                q = q[labels[v][gt[q]] >= 0]
                audit_n += len(q)
                audit_hits += int((out['rank_cosine'][q] <= (len(labels[v]) + 9) // 10).sum())
            records.append(dict(pair=number, source=u, target=v, **meta))
            out.update(mass_shares(out, labels[u]))
            anatomy.extend(anatomy_rows(records[-1], labels[u], gt, out, info['categories']))
            xyz, faces, _, origins[u] = data[u]
            edges.append(view(u, xyz, faces, labels[u], gt, out))
            traces[f'{u}__{v}'] = np.rec.fromarrays([gt, labels[u], *out.values()],
                                                   names=['gt', 'category', *out])
        views.append(edges)
        pairs.append(dict(pair=number, a=a, b=b, **{k: np.mean([r[k] for r in records[-2:]])
                          for k in meta if k.startswith(('auc_', 'r10_', 'geo_'))
                          and all(r.get(k) is not None for r in records[-2:])}))
        del mats, co, w, hops
    check = [sum(r[k] for r in records) for k in ('vertices','mapped','both_labeled','blocked_gt')]
    check += [audit_n, audit_hits]
    if check != spec['ref']:
        raise ValueError(f'Frozen cohort / raw DINO parity failed: {check} != {spec["ref"]}')
    metrics = {k: float(np.mean([p[k] for p in pairs])) for k in pairs[0]
               if k.startswith(('auc_', 'r10_', 'geo_')) and all(k in p for p in pairs)}
    summary = dict(split=args.split, pairs=len(pairs), directions=len(records), tau=TAU,
                   vertices=check[0], mapped=check[1], both_labeled=check[2], blocked_gt=check[3],
                   parity_queries=audit_n, parity_hits=audit_hits, metrics=metrics,
                   anatomy=anatomy_summary(anatomy))
    dest.mkdir(parents=True, exist_ok=False)
    save_csv(dest / 'directions.csv', records)
    save_csv(dest / 'pairs.csv', pairs)
    save_csv(dest / 'anatomy.csv', anatomy)
    np.savez_compressed(dest / 'vertices.npz', **traces)
    (dest / 'summary.json').write_text(json.dumps({**summary, 'inputs':origins}, indent=2, allow_nan=False))
    page = (HERE / 'viewer.html').read_text()
    payload = dict(summary=summary, pairs=views, distances=info['distances'], records=records,
                   anatomy=anatomy)
    html = dest / 'index.html'
    html.write_text(page.replace('__EXPERIMENT__', json.dumps(payload, separators=(',', ':'), allow_nan=False)))
    print(json.dumps(summary, indent=2), html.resolve(), sep='\n')
    if args.open:
        webbrowser.open(html.resolve().as_uri())


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--split', choices=['validation','test'], default='validation')
    cli.add_argument('--data', type=Path, help='PartialSMAL split directory containing shapes, maps and dino')
    cli.add_argument('--fields', type=Path, help='Optional directory of named DINO descriptor exports')
    cli.add_argument('--out', type=Path, help='Fresh results directory')
    cli.add_argument('--open', action='store_true', help='Open the offline report in the default browser')
    run(cli.parse_args())
