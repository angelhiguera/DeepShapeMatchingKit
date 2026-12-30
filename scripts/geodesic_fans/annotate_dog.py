"""Split the annotated leg components of dog 07, cut 13, into animal sides."""
import argparse
import base64
import hashlib
import json
from pathlib import Path

import numpy as np

from annotate_wolf import with_sides
from bundle import read_mesh

DOG = "cuts_13_dog_07"
MESH_SHA256 = "def139755fad2e010e5ed00fbe4280d6a566836f6419b92547ab3d2489349205"


def annotate(mesh):
    xyz, faces, label = (base64.b64decode(mesh[k], validate=True)
                         for k in ("xyz", "faces", "label"))
    if mesh["name"] != DOG or hashlib.sha256(xyz + faces + label).hexdigest() != MESH_SHA256:
        raise ValueError("This overlay is specific to the reviewed cuts_13_dog_07 mesh.")
    v = np.frombuffer(xyz, dtype="<f4").reshape(-1, 3)
    labels = np.frombuffer(label, dtype=np.int8)
    adjacent = [set() for _ in v]
    for i, j, k in np.frombuffer(faces, dtype="<u2").reshape(-1, 3):
        adjacent[i].update((j, k))
        adjacent[j].update((i, k))
        adjacent[k].update((i, j))
    # Each original limb category has two disjoint connected components here.
    parts = np.full(len(v), -1)
    pairs = {}
    for value, name in [(4, "foreleg"), (5, "hind leg")]:
        remaining = set(np.flatnonzero(labels == value))
        pair = []
        while remaining:
            part = len(pair) + 2 * len(pairs)
            pair.append(part)
            stack = [remaining.pop()]
            while stack:
                i = stack.pop()
                parts[i] = part
                new = adjacent[i].intersection(remaining)
                remaining.difference_update(new)
                stack.extend(new)
        if len(pair) != 2:
            raise ValueError(f"Expected two components for {name}.")
        pairs[name] = pair
    return with_sides(mesh, v, labels, parts, pairs)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="Local report or original mesh JSON")
    parser.add_argument("output", type=Path, help="New local JSON path")
    args = parser.parse_args()
    result = annotate(read_mesh(args.source, DOG))
    with args.output.open("x", encoding="utf-8") as handle:
        json.dump(result, handle, separators=(",", ":"))
