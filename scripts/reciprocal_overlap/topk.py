"""Rank frozen DINO matches from an offline reciprocal_overlap report. Requires NumPy and SciPy."""
import argparse
import base64
import csv
import json
from pathlib import Path
import webbrowser

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra, maximum_bipartite_matching
if __package__:
    from . import profiles
else:
    import profiles


HERE = Path(__file__).resolve().parent
K = (10, 20, 50, 100)
TOLERANCES = (0., .05, .10)
NEIGHBORS = 50
SPACING = .05


def unpack(value, dtype):
    return np.frombuffer(base64.b64decode(value, validate=True), dtype=dtype)


def pack(a, dtype):
    return base64.b64encode(np.asarray(a, dtype=dtype).tobytes()).decode('ascii')


def surface(xyz, faces):
    """Edge shortest paths, normalized by sqrt(area) of this partial mesh."""
    t = xyz[faces]
    area = np.linalg.norm(np.cross(t[:, 1]-t[:, 0], t[:, 2]-t[:, 0]), axis=1).sum() / 2
    if not np.isfinite(area) or area <= 0:
        raise ValueError('Invalid surface area')
    edges = np.vstack([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]])
    u, v = np.unique(np.sort(edges, axis=1), axis=0).T
    lengths = np.linalg.norm(xyz[u]-xyz[v], axis=1)
    g = csr_matrix((lengths, (u, v)), shape=(len(xyz), len(xyz)))
    if np.any(lengths == 0):
        raise ValueError('Zero-length edge')
    dist, pred = dijkstra(g + g.T, return_predecessors=True)
    dist /= np.sqrt(area)
    return dist, pred


def neighbors(dist, count=NEIGHBORS):
    """The center does not vote for itself. Its image is allowed in the other ball."""
    if len(dist) <= count:
        raise ValueError('Too few vertices for the requested neighborhood')
    ids = np.argsort(dist, axis=1, kind='stable')[:, 1:count+1].copy()
    radius = dist[np.arange(len(dist)), ids[:, -1]]
    if not np.isfinite(radius).all():
        raise ValueError('A connected component is smaller than the voting neighborhood')
    return ids, radius


def decode(obj, size):
    xyz = unpack(obj['xyz'], '<f4').reshape(-1, 3).astype(float)
    faces = unpack(obj['faces'], '<u2').reshape(-1, 3).astype(int)
    if len(xyz) != size or faces.max() >= size or not np.isfinite(xyz).all():
        raise ValueError('Inconsistent mesh data')
    dist, pred = surface(xyz, faces)
    hood, radius = neighbors(dist)
    return dict(dist=dist, pred=pred, hood=hood, radius=radius)


def votes(a, b, u, v):
    images = a['nn'][a['hood'][u]]
    return (b['dist'][v[:, None], images] <= b['radius'][v, None]).sum(axis=1)


def agreement(x, y, u, v, mutual):
    """Support from other mutual matches, up to a single fitted distance scale."""
    p, q = u[mutual], v[mutual]
    if len(p) < 3:
        return np.zeros(len(u))
    i, j = np.triu_indices(len(p), k=1)
    with np.errstate(divide='ignore', invalid='ignore'):
        scales = np.log(y[q[i], q[j]] / x[p[i], p[j]])
        finite = scales[np.isfinite(scales)]
        if not len(finite):
            return np.zeros(len(u))
        ratio = np.log(y[np.ix_(v, q)] / x[np.ix_(u, p)])
    other = (u[:, None] != p) & (v[:, None] != q) & np.isfinite(ratio)
    good = other & (np.abs(ratio-np.median(finite)) <= np.log(1.25))
    return good.sum(1) / np.maximum(other.sum(1), 1)


def distinct(order, u, v):
    """Greedy one-to-one subset in input order. Never pad with repeated endpoints."""
    left, right, keep = set(), set(), []
    for i in order:
        if u[i] not in left and v[i] not in right:
            keep.append(i)
            left.add(u[i])
            right.add(v[i])
    return np.array(keep, dtype=int)


def spaced(order, u, v, x, y, relax=True):
    """Greedy packing on both surfaces. A second and third pass can fill a fixed budget."""
    keep = []
    for radius in ([SPACING, SPACING/2, 0.] if relax else [SPACING]):
        available = np.ones(len(order), dtype=bool)

        def block(i):
            available[:] &= (x[u[i], u[order]] >= radius) & (y[v[i], v[order]] >= radius)
            available[:] &= (u[order] != u[i]) & (v[order] != v[i])

        for i in keep:
            block(i)
        for pos, i in enumerate(order):
            if available[pos]:
                keep.append(i)
                block(i)
                if len(keep) == max(K):
                    break
        if len(keep) == max(K):
            break
    return np.array(keep, dtype=int)


def rank(a, b, profile=None, scale=None):
    """All rankings use geometry and NN predictions only. No labels or reference maps."""
    x, y = a['nn'], b['nn']
    reverse_only = np.flatnonzero(x[y] != np.arange(len(y)))
    u = np.r_[np.arange(len(x)), y[reverse_only]]
    v = np.r_[x, reverse_only]
    sx = np.r_[a['sim'], b['sim'][reverse_only]]
    sy = sx.copy()
    left, right = x[u] == v, y[v] == u
    sy[right] = b['sim'][v[right]]
    pair_score = np.maximum(sx, sy)
    ab, ba = votes(a, b, u, v), votes(b, a, v, u)
    score = ab * ba
    support = agreement(a['dist'], b['dist'], u, v, left & right)
    dx = a['dist'][u, y[v]]
    dy = b['dist'][v, x[u]]
    gap = np.full(len(u), np.nan) if profile is None else profile[u, v]
    if profile is not None:
        combined = score * np.exp(-gap/scale)
    orders = []
    for i, j, mask, cycle, sim, mesh in [(u, v, left, dx, sx, a), (v, u, right, dy, sy, b)]:
        def ordered(pool, primary):
            return pool[np.lexsort((i[pool], -sim[pool], primary[pool]))]
        pool = np.flatnonzero(mask)
        raw = ordered(pool, -sim)
        unique = distinct(raw, i, j)
        local = ordered(unique, -score)
        methods = dict(native=raw, local=ordered(raw, -score), unique=unique,
                       unique_local=local, spread=spaced(local, u, v, a['dist'], b['dist']),
                       cycle=ordered(unique, cycle), agreement=ordered(unique, -support))
        if profile is not None:
            methods.update(semantic=ordered(unique, gap), semantic_local=ordered(unique, -combined))
        for key, values in mesh.get('extra', {}).items():
            good = pool[np.isfinite(values[i[pool]])]
            if len(good):
                methods[key] = ordered(good, -values[i])
        orders.append(methods)
    joint = {}
    criteria = dict(joint_native=-pair_score, joint_local=-score)
    if profile is not None:
        criteria.update(joint_semantic=gap, joint_semantic_local=-combined)
    for key, primary in criteria.items():
        joint[key] = distinct(np.lexsort((v, u, -pair_score, primary)), u, v)
    joint['joint_spread'] = spaced(joint['joint_local'], u, v, a['dist'], b['dist'])
    candidates = dict(u=u, v=v, sx=sx, sy=sy, gap=gap, votes_ab=ab, votes_ba=ba,
                      agreement=support, cycle_x=dx, cycle_y=dy, forward=left, reverse=right)
    return candidates, [*orders, joint]


def evaluate(a, b, gt_a, gt_b, c):
    u, v = c['u'], c['v']
    errors = []
    for src, dst, gt, target in [(u, v, gt_a, b), (v, u, gt_b, a)]:
        valid = gt[src] >= 0
        err = np.full(len(src), np.inf)
        err[valid] = target['dist'][dst[valid], gt[src[valid]]]
        errors.append(err)
    return [*errors, np.maximum(*errors)]


def ceiling(u, v, ok, size):
    """Diagnostic only. Largest set of passing edges with no shared vertices."""
    graph = csr_matrix((np.ones(int(ok.sum())), (u[ok], v[ok])), shape=size)
    return int(np.count_nonzero(maximum_bipartite_matching(graph) >= 0))


def path(pred, start, end):
    if end < 0 or start == end or pred[start, end] < 0:
        return []
    p = [int(end)]
    while p[-1] != start:
        p.append(int(pred[start, p[-1]]))
    return p[::-1]


def number(x):
    return float(x) if np.isfinite(x) else None


def read_gt(obj, size, other):
    gt = unpack(obj['gt'], '<i4')
    if len(gt) != size or np.any((gt < -1) | (gt >= other)):
        raise ValueError('Inconsistent reference map')
    return gt


def numeric_item(c, e, i):
    return dict(u=int(c['u'][i]), v=int(c['v'][i]), sx=float(c['sx'][i]), sy=float(c['sy'][i]),
                profile=number(c['gap'][i]),
                votes_ab=int(c['votes_ab'][i]), votes_ba=int(c['votes_ba'][i]),
                agreement=float(c['agreement'][i]), cycle_x=number(c['cycle_x'][i]),
                cycle_y=number(c['cycle_y'][i]), forward=bool(c['forward'][i]),
                reverse=bool(c['reverse'][i]), error_ab=number(e[0][i]), error_ba=number(e[1][i]))


def report_pair(num, objects, records, metrics, matches, diagnostics):
    names = [obj['name'] for obj in objects]
    sizes = [int(r['vertices']) for r in records]
    for j in (0, 1):
        if (names[j] != records[j]['source'] or names[1-j] != records[j]['target']
                or not names[j].startswith('cuts_') or not names[j].replace('_', '').isalnum()):
            raise ValueError('Pair order or mesh name mismatch')
    a, b = [decode(obj, sizes[j]) for j, obj in enumerate(objects)]
    gt_a, gt_b = [read_gt(obj, sizes[j], sizes[1-j]) for j, obj in enumerate(objects)]
    labels = [unpack(o['label'], 'i1') for o in objects]
    shared = sorted(map(int, (set(labels[0]) & set(labels[1])) - {-1}))
    meshes = [dict(name=o['name'], xyz=o['xyz'], faces=o['faces'], gt=o['gt'], label=o['label'],
                   hood=pack(m['hood'], '<u2')) for o, m in zip(objects, [a, b])]
    profile, scale = None, None
    if shared:
        parts = [profiles.features(m, lab, shared) for m, lab in zip((a, b), labels)]
        for obj, part in zip(meshes, parts):
            obj.update(profile=pack(part['profile'], '<f4'), paths=pack(part['paths'], '<u2'),
                       landmarks=part['landmarks'])
        matrices = profiles.distances(*parts)
        for d, gt in enumerate((gt_a, gt_b)):
            oriented = {k: v.T if d else v for k, v in matrices.items()}
            diagnostics.extend(profiles.diagnostics(num, names[d], names[1-d], labels[d],
                                                     labels[1-d], gt, oriented))
        profile = matrices['profile']
        scale = max(float(np.median(profile)), 1e-12)
        del matrices, oriented
    maps = {}
    for name in ['cosine', 'cycle', 'filtered'] + (['profile'] if shared else []):
        mapped = []
        for d, (m, obj) in enumerate(zip((a, b), objects)):
            extra = {}
            if name == 'profile':
                matrix = profile.T if d else profile
                nn = matrix.argmin(1)
                sim = -matrix[np.arange(len(nn)), nn]
            else:
                nn = unpack(obj['pred_'+name], '<i4')
                sim = unpack(obj[name], '<f4').astype(float)
                if (len(nn) != sizes[d] or len(sim) != sizes[d] or not np.isfinite(sim).all()
                        or np.any((nn < 0) | (nn >= sizes[1-d]))):
                    raise ValueError(f'Need a valid top-1 target at every source for {name}')
                if name == 'filtered':
                    near, far, total = [unpack(obj[k], '<f4').astype(float)
                                        for k in ('near', 'far', 'cycle')]
                    good = (labels[d] >= 0) & (near+far > 0) & (total > 0)
                    extra['penalty'] = unpack(obj['penalty'], '<f4')
                    for key, nume, denom in [('retained', total-far, total),
                                              ('compatible', near, near+far)]:
                        extra[key] = np.divide(nume, denom, out=np.full_like(total, np.nan), where=good)
            mapped.append(dict(m, nn=nn, sim=sim, extra=extra))
        maps[name] = report_map(num, names, records, mapped, name, gt_a, gt_b, profile, scale, metrics, matches)
    return dict(meshes=meshes, maps=maps, shared=shared, scale=scale)


def report_map(num, names, records, mapped, name, gt_a, gt_b, profile, scale, metrics, matches):
    a, b = mapped
    sizes = [len(gt_a), len(gt_b)]
    c, full = rank(a, b, profile if name != 'profile' else None, scale)
    if name == 'profile':
        c['gap'] = profile[c['u'], c['v']]
    e = evaluate(a, b, gt_a, gt_b, c)
    for j, mask in enumerate([c['forward'], c['reverse']]):
        ref = records[j].get('geo_'+name)
        if ref is not None and not np.isclose(e[j][mask & np.isfinite(e[j])].mean(), ref, atol=1e-6):
            raise ValueError(f'Geodesic parity failed for {names[j]}')
    orders = [{key: ids[:max(K)] for key, ids in group.items()} for group in full]
    used = sorted({i for group in orders for idx in group.values() for i in idx})
    lookup = {i: k for k, i in enumerate(used)}
    items = []
    for i in used:
        item = numeric_item(c, e, i)
        u, v = item['u'], item['v']
        for key in a['extra']:
            item[key] = [number(a['extra'][key][u]), number(b['extra'][key][v])]
        item['path_y'] = path(b['pred'], v, gt_a[u])
        item['path_x'] = path(a['pred'], u, gt_b[v])
        items.append(item)
    ceilings = []
    separations = []
    for j, group in enumerate(orders):
        x, y = (c['v'], c['u']) if j == 1 else (c['u'], c['v'])
        source, target = names[::-1] if j == 1 else names
        population = [c['forward'], c['reverse'], np.ones(len(x), bool)][j]
        info = dict(pair=num, mode='joint' if j == 2 else 'directed', source=source, target=target,
                    mapping=name, has_profile=profile is not None)
        caps = []
        for tol in TOLERANCES:
            ok = population & (e[j] <= tol)
            caps.append(dict(hits=int(ok.sum()), distinct=ceiling(c['u'], c['v'], ok, tuple(sizes))))
        ceilings.append(caps)
        packed = {}
        for key, ids in group.items():
            group[key] = [lookup[i] for i in ids]
            packed[key] = []
            for r, i in enumerate(ids, 1):
                m = items[lookup[i]]
                matches.append(dict(**info, method=key, rank=r, source_id=int(x[i]), target_id=int(y[i]),
                    gt_target=int((gt_b if j == 1 else gt_a)[x[i]]),
                    gt_source=int((gt_a if j == 1 else gt_b)[y[i]]), profile_gap=m['profile'],
                    native_score=(m['sx'], m['sy'], max(m['sx'], m['sy']))[j],
                    alternative_score=m[key][j] if key in a['extra'] else None,
                    votes_out=m['votes_ba' if j == 1 else 'votes_ab'],
                    votes_back=m['votes_ab' if j == 1 else 'votes_ba'],
                    cycle_source=m['cycle_y' if j == 1 else 'cycle_x'], agreement=m['agreement'],
                    error_out=number(e[int(j == 1)][i]), error_back=number(e[int(j != 1)][i]),
                    hit_005=bool(e[j][i] <= .05), hit_010=bool(e[j][i] <= .10)))
            for k in K:
                selected = ids[:k]
                for h, tol in enumerate(TOLERANCES):
                    hits = selected[e[j][selected] <= tol]
                    separated = spaced(hits, c['u'], c['v'], a['dist'], b['dist'], relax=False)
                    packed[key].append(len(separated))
                    metrics.append(dict(**info, method=key, k=k, tolerance=tol, selected=len(selected),
                        distinct_targets=len(np.unique(y[selected])), overlap=int(np.isfinite(e[j][selected]).sum()),
                        correct=len(hits), separated_correct=len(separated), pool_hits=caps[h]['hits'],
                        max_distinct_hits=caps[h]['distinct']))
        separations.append(packed)
    return dict(items=items, orders=orders, ceilings=ceilings, separations=separations,
                mutual=int((c['forward'] & c['reverse']).sum()))


def run(report, dest):
    if dest.exists():
        raise FileExistsError(f'Choose a new directory: {dest}')
    # Read only JSON. The input may be a saved offline page from the original viewer.
    blob = report.read_text(encoding='utf-8').partition('id="payload">')[2].partition('</script>')[0]
    data = json.loads(blob)
    split = data['summary']['split']
    if split not in ('validation', 'test') or len(data['records']) != 2 * len(data['pairs']):
        raise ValueError('Expected the original reciprocal_overlap report')
    metrics, matches, pairs, diagnostics = [], [], [], []
    for i, objects in enumerate(data['pairs']):
        print(f"{i+1}/{len(data['pairs'])}", *(o['name'] for o in objects), flush=True)
        pairs.append(report_pair(i+1, objects, data['records'][2*i:2*i+2], metrics, matches, diagnostics))
    result = dict(split=split, pairs=pairs, ks=K, tolerances=TOLERANCES, neighbors=NEIGHBORS,
                  diagnostics=diagnostics)
    template = (HERE / 'topk.html').read_text(encoding='utf-8')
    payload = json.dumps(result, separators=(',', ':'), allow_nan=False).replace('<', '\\u003c')
    dest.mkdir(parents=True, exist_ok=False)
    for filename, rows in [('metrics.csv', metrics), ('matches.csv', matches), ('profiles.csv', diagnostics)]:
        if not rows:
            continue
        with (dest / filename).open('w', newline='', encoding='utf-8') as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    html = dest / 'index.html'
    html.write_text(template.replace('__TOPK__', payload), encoding='utf-8')
    print(html.resolve())
    return html


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('report', type=Path, help='index.html generated by run.py')
    cli.add_argument('--out', type=Path, help='Fresh results directory')
    cli.add_argument('--open', action='store_true')
    args = cli.parse_args()
    output = run(args.report, args.out or args.report.parent / 'topk')
    if args.open:
        webbrowser.open(output.resolve().as_uri())
