"""Reproduce the four-leg inspection layer for one reviewed PartialSMAL cut."""
import argparse
import base64
import hashlib
import json
from pathlib import Path

import numpy as np

from bundle import WOLF, read_mesh


# The segment choices and the vertical axis are specific to this one pose.
# Guard against accidental reuse on a remesh, another cut or other annotations.
MESH_SHA256 = "c4c8695578f204aeddf70894e2f1b49a15e82529bd00d505eaed5521bc60b2a3"
PAIRS = {"foreleg": (422, 4496), "hind leg": (3699, 968)}
ORIGINAL = {-1: "unlabelled", 2: "torso", 3: "hindquarters", 4: "foreleg", 5: "hind leg", 6: "tail"}


def annotate(mesh, archive):
    xyz, faces, label = (base64.b64decode(mesh[k], validate=True)
                         for k in ("xyz", "faces", "label"))
    if mesh["name"] != WOLF or hashlib.sha256(xyz + faces + label).hexdigest() != MESH_SHA256:
        raise ValueError("This overlay is for the original cuts_4_wolf_03 vertex order only.")
    vertices = np.frombuffer(xyz, dtype="<f4").reshape(-1, 3)
    original = np.frombuffer(label, dtype=np.int8)
    with np.load(archive, allow_pickle=False) as data:
        parts = data["vertex_partfield_ids"]
        if parts.shape != original.shape or not np.array_equal(data["anatomical_ids"], original):
            raise ValueError("The archive does not match the mesh labels.")
    counts = {422: 392, 4496: 335, 3699: 415, 968: 460, 743: 270}
    for part, count in counts.items():
        ids = parts == part
        expected = 4 if part in PAIRS["foreleg"] else -1
        if ids.sum() != count or np.any(original[ids] != expected):
            raise ValueError(f"Unexpected segment {part} in the PartField archive.")

    # Segment 743 runs beside the tail and rump. Keep its original unknown label.
    return with_sides(mesh, vertices, original, parts, PAIRS)


def with_sides(mesh, vertices, original, parts, pairs):
    # Each foot is represented by the lowest quarter of its segment. In this
    # mesh +Y points down. Infer anatomical left relative to the animal itself.
    feet = {}
    for pair in pairs.values():
        for part in pair:
            pts = vertices[parts == part]
            feet[part] = pts[pts[:, 1] >= np.quantile(pts[:, 1], .75)].mean(axis=0)
    front, rear = (np.mean([feet[p] for p in pairs[k]], axis=0)
                   for k in ("foreleg", "hind leg"))
    left = np.cross([0, -1, 0], front - rear)
    sided = [ORIGINAL[i] for i in original]
    for kind, (a, b) in pairs.items():
        side = np.dot(feet[a] - feet[b], left)
        if not np.isfinite(side) or abs(side) < 1e-8:
            raise ValueError(f"Ambiguous side for {kind}.")
        for p, prefix in zip((a, b) if side > 0 else (b, a), ("left", "right")):
            for i in np.flatnonzero(parts == p):
                sided[i] = f"{prefix} {kind}"
    return {**mesh, "label_sided": sided}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="Local report or original mesh JSON")
    parser.add_argument("archive", type=Path, help="Per-vertex PartField and anatomy NPZ")
    parser.add_argument("output", type=Path, help="New local JSON path")
    args = parser.parse_args()
    result = annotate(read_mesh(args.source, WOLF), args.archive)
    with args.output.open("x", encoding="utf-8") as handle:
        json.dump(result, handle, separators=(",", ":"))
