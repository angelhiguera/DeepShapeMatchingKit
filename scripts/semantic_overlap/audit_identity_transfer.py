"""Audit exact identity-surface transfer on official training cuts. Output counts only."""
import argparse
from collections import Counter, defaultdict
from functools import lru_cache
import hashlib
from itertools import combinations
import json
from pathlib import Path

import numpy as np


@lru_cache(maxsize=16384)
def joined_fans(signatures):
    """Join incident triangle sets only when they share an exact oriented corner."""
    groups = []
    for signature in signatures:
        joined = set(signature)
        separate = []
        for group in groups:
            if signature & group:
                joined.update(group)
            else:
                separate.append(group)
        groups = separate + [joined]
    return groups


def read_cut(path, positions):
    with path.open() as stream:
        assert stream.readline().strip() == "OFF"
        nv, nf, _ = map(int, stream.readline().split())
        points = np.loadtxt(stream, max_rows=nv)
        faces = np.loadtxt(stream, dtype=int)
    assert points.shape == (nv, 3) and np.isfinite(points).all()
    assert faces.shape == (nf, 4) and (faces[:, 0] == 3).all()
    faces = faces[:, 1:]
    assert faces.min() >= 0 and faces.max() < nv
    xyz = [positions.setdefault(tuple(p), len(positions)) for p in points]
    rings = [set() for _ in xyz]
    for a, b, c in faces.tolist():
        x, y, z = xyz[a], xyz[b], xyz[c]
        rings[a].add((y, z))
        rings[b].add((z, x))
        rings[c].add((x, y))
    assert all(rings)
    return [(x, frozenset(ring)) for x, ring in zip(xyz, rings)], faces


def oriented_face(a, b, c):
    return min((a, b, c), (b, c, a), (c, a, b))


def audit(files, required, directions, train):
    positions, meshes, counts = {}, {}, defaultdict(Counter)
    repeated_xyz = set()
    for path in files:
        if path.stem in required:
            assert hashlib.sha256(path.read_bytes()).hexdigest() == required[path.stem]["off_sha256"]
        rows, faces = read_cut(path, positions)
        meshes[path.stem] = rows, faces
        repeated_xyz.update(x for x, n in Counter(x for x, _ in rows).items() if n > 1)
        for x, ring in rows:
            counts[x][ring] += 1
    full = {x: joined_fans(frozenset(rings)) for x, rings in counts.items()}
    keys, cuts, observed_faces = {}, {}, Counter()
    for name, (rows, faces) in meshes.items():
        ids = []
        for x, ring in rows:
            match, = [j for j, fan in enumerate(full[x]) if ring <= fan]
            ids.append(keys.setdefault((x, match), len(keys)))
        triangles = {oriented_face(ids[a], ids[b], ids[c]) for a, b, c in faces.tolist()}
        assert len(triangles) == len(faces) and all(len(set(t)) == 3 for t in triangles)
        cuts[name] = np.array(ids), triangles
        observed_faces.update(triangles)

    totals = Counter()
    targets = []
    for name, (rows, _) in meshes.items():
        if name not in required:
            continue
        ids, triangles = cuts[name]
        targets.append((set(ids.tolist()), triangles))
        totals["required_vertices"] += len(rows)
        totals["required_faces"] += len(triangles)
        totals["required_coincident_xyz_rows"] += sum(x in repeated_xyz for x, _ in rows)
        totals["required_noninjective_rows"] += len(ids) - len(set(ids))
        totals["faces_witnessed_elsewhere"] += sum(observed_faces[t] > 1 for t in triangles)
        # Exclude every row of this cut before asking if each corner fan is supported.
        for x, ring in rows:
            counts[x][ring] -= 1
        for x, ring in rows:
            fans = joined_fans(frozenset(s for s, n in counts[x].items() if n > 0))
            matches = [fan for fan in fans if ring <= fan]
            if len(matches) == 1 and sum(matches[0] <= fan for fan in full[x]) == 1:
                totals["unique_withheld_vertex_matches"] += 1
        for x, ring in rows:
            counts[x][ring] += 1

    required_ids = set.union(*(ids for ids, _ in targets))
    required_faces = set.union(*(tris for _, tris in targets))
    edges = Counter()
    for a, b, c in observed_faces:
        for i, j in ((a, b), (b, c), (c, a)):
            edges[tuple(sorted((i, j)))] += 1
    comparisons = []
    for d in directions:
        a, b = d["source"], d["target"]
        if a not in cuts or b not in cuts:
            continue
        path = train / "maps" / d["map"]
        assert hashlib.sha256(path.read_bytes()).hexdigest() == d["sha256"]
        mapping = np.loadtxt(path, dtype=int)
        valid = mapping >= 0
        src, dst = cuts[a][0][valid], cuts[b][0][mapping[valid]]
        va, vb = (np.array([x for x, _ in meshes[n][0]]) for n in (a, b))
        comparisons.append(dict(map=d["map"], mapped=int(valid.sum()),
                                equal_xyz=int((va[valid] == vb[mapping[valid]]).sum()),
                                equal_surface_id=int((src == dst).sum())))
    joined_fans.cache_clear()
    return dict(**totals, training_cuts=len(files), required_cuts=len(targets),
                proxy_vertices=len(keys), proxy_faces=len(observed_faces),
                required_union_vertices=len(required_ids), required_union_faces=len(required_faces),
                boundary_edges=sum(n == 1 for n in edges.values()), overfull_edges=sum(n > 2 for n in edges.values()),
                euler=len(keys)-len(edges)+len(observed_faces),
                single_cut_covers_required=any(required_ids <= set(ids) for ids, _ in cuts.values()),
                pairs_sharing_faces=sum(bool(f & g) for (_, f), (_, g) in combinations(targets, 2)),
                pairs_sharing_vertices=sum(bool(a & b) for (a, _), (b, _) in combinations(targets, 2)),
                pairs=len(targets)*(len(targets)-1)//2, same_identity_maps=comparisons)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", required=True, type=Path)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    if args.train.name != "train":
        parser.error("Expected the official train directory")
    manifest = json.loads(args.manifest.read_text())
    identities = defaultdict(list)
    for p in sorted((args.train / "shapes").glob("cuts_*.off")):
        identities[p.stem.split("_", 2)[2]].append(p)
    required = manifest["meshes"]
    assert set(required) <= {p.stem for files in identities.values() for p in files}
    names = sorted({n.split("_", 2)[2] for n in required})
    result = {n: audit(identities[n], required, manifest["directions"], args.train) for n in names}
    with args.out.open("x") as stream:
        json.dump(result, stream, indent=2)
        stream.write("\n")
