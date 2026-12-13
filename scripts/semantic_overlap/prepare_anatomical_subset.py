"""Freeze anatomical vertex targets and the complete pairs in the train inventory."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

import numpy as np
import trimesh

from scripts.semantic_overlap.anatomy import CATEGORIES, DISTANCES, EDGES
from scripts.semantic_overlap.export_annotation import digest, verify_order, vertex_regions

ROOT = Path(__file__).resolve().parents[2]
EVIDENCE = ROOT / "research-results/semantic-overlap"
MODEL = EVIDENCE / "anatomical-model"
PILOT = ROOT / "docs/research-protocols/manifests/partialsmal-pilot.json"


def read(path):
    return json.loads(path.read_text())


def vertex_labels(mesh, face_ids, annotations, selection):
    original, winner = vertex_regions(mesh, face_ids)
    rows = {r["partfield_id"]: r for r in annotations}
    views = {r["partfield_id"]: r["images"] for r in selection}
    if set(original) != rows.keys() or set(original) != views.keys() or len(rows) != len(annotations):
        raise ValueError("Region inventory differs from the face labels")
    # Keep a final sentinel row for unassigned (-1) votes.
    category = np.full(len(original) + 1, -1, dtype=np.int64)
    for i, rid in enumerate(original):
        row = rows[rid]
        qualified = {im["view"] for im in views[rid] if im["qualified"]}
        if (row["relation"] == "single_category" and row["confidence"] == "high"
                and row["primary"] in CATEGORIES and qualified.intersection(row["views"])):
            category[i] = CATEGORIES.index(row["primary"])
    return np.append(original.astype(np.int64), -1)[winner], category[winner]


def direction_stats(source, target, total_vertices):
    counts = Counter(informative=0, tie_only=0, trivial=0)
    levels = {}
    for category, n in source.items():
        row = DISTANCES[CATEGORIES.index(category)]
        available = sorted({row[CATEGORIES.index(c)] for c in target})
        levels[category] = available
        kind = "informative" if len(available) > 1 else "tie_only" if len(target) > 1 else "trivial"
        counts[kind] += n
    eligible = sum(source.values())
    return dict(eligible_anchors=eligible, counts=counts, distance_levels_by_category=levels,
                fractions_of_eligible={k: v / eligible if eligible else 0 for k, v in counts.items()},
                fractions_of_all_vertices={k: v / total_vertices for k, v in counts.items()})


def checked(path, expected):
    if digest(path) != expected:
        raise ValueError(f"Hash mismatch: {path}")


def prepare(train, out):
    pilot = read(PILOT)
    meshes = {}
    out.mkdir(parents=True, exist_ok=False)
    for entry in read(EVIDENCE / "native-visual-pilot/manifest.json")["entries"]:
        name = entry["mesh"]
        ann_path = MODEL / "annotations" / (name + ".json")
        checked(ann_path, read(MODEL / "validation" / (name + ".json"))["annotation_sha256"])
        ann = read(ann_path)
        metadata = ROOT / entry["metadata"]
        checked(metadata, ann["metadata_sha256"])
        meta = read(metadata)
        ply, labels = Path(meta["mesh"]), Path(meta["labels"])
        checked(ply, meta["mesh_sha256"])
        checked(labels, meta["labels_sha256"])
        off = train / "shapes" / (name + ".off")
        checked(off, pilot["meshes"][name]["off_sha256"])
        mesh = trimesh.load(ply, process=False)
        verify_order(trimesh.load(off, process=False), mesh)
        regions, categories = vertex_labels(mesh, np.load(labels, allow_pickle=False), ann["regions"],
                                           meta["selection"]["regions"])
        archive = out / (name + ".npz")
        np.savez_compressed(archive, vertex_partfield_ids=regions, anatomical_ids=categories)
        valid = categories[categories >= 0]
        meshes[name] = dict(off_sha256=digest(off), annotation_sha256=digest(ann_path),
                            metadata_sha256=digest(metadata), archive_sha256=digest(archive),
                            vertices=len(regions), eligible_vertices=len(valid),
                            categories={CATEGORIES[k]: int(v) for k, v in zip(*np.unique(valid, return_counts=True))})
    by_pair = defaultdict(list)
    for row in pilot["directions"]:
        a, b = row["source"], row["target"]
        if a in meshes and b in meshes:
            checked(train / "maps" / row["map"], row["sha256"])
            stats = direction_stats(meshes[a]["categories"], meshes[b]["categories"], meshes[a]["vertices"])
            by_pair[tuple(sorted((a, b)))].append(dict(source=a, target=b, map=row["map"],
                                                       sha256=row["sha256"], **stats))
    pairs = []
    for (a, b), directions in sorted(by_pair.items()):
        directions.sort(key=lambda d: d["source"])
        if [(d["source"], d["target"]) for d in directions] != [(a, b), (b, a)] or a == b:
            raise ValueError(f"Incomplete or duplicated train maps for {a}, {b}")
        pairs.append(dict(meshes=[a, b], sample_map=directions[0]["map"], directions=directions))
    manifest = dict(pilot_sha256=digest(PILOT), categories=CATEGORIES, edges=EDGES, distances=DISTANCES,
                    meshes=meshes, pairs=pairs)
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--train", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True, help="New directory for the frozen subset")
    args = p.parse_args()
    prepare(args.train, args.out)
