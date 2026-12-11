"""Inventory official PartialSMAL train maps and select intact pairs deterministically."""
import argparse
import hashlib
import json
from pathlib import Path
import re

import numpy as np


def inventory(root, budget=10):
    if root.name != "train" or budget < 2:
        raise ValueError("Expected the official train directory and a budget of at least two")
    meshes, directions = {}, {}
    for path in sorted((root / "maps").glob("*.vts")):
        match = re.fullmatch(r"(cuts_\d+_[a-z]+_\d+)_(cuts_\d+_[a-z]+_\d+)", path.stem)
        if not match:
            raise ValueError(path)
        a, b = match.groups()
        for name in (a, b):
            if name in meshes:
                continue
            off = root / "shapes" / (name + ".off")
            with off.open() as f:
                if f.readline().strip() != "OFF":
                    raise ValueError(off)
                nv, nf, _ = map(int, f.readline().split())
            meshes[name] = dict(species=name.split("_")[2], cut=int(name.split("_")[1]),
                                vertices=nv, faces=nf, off_sha256=hashlib.sha256(off.read_bytes()).hexdigest())
        mapping = np.loadtxt(path, dtype=np.int64)
        if a == b or mapping.shape != (meshes[a]["vertices"],) or np.any(mapping < -1) or np.any(mapping >= meshes[b]["vertices"]):
            raise ValueError(f"Invalid training correspondence: {path}")
        directions[a, b] = dict(source=a, target=b, map=path.name, overlap=float(np.mean(mapping >= 0)),
                                sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    edges = sorted({tuple(sorted(pair)) for pair in directions})
    if not edges or any((b, a) not in directions for a, b in directions):
        raise ValueError("Expected paired directional maps")
    cuts = np.quantile([m["vertices"] for m in meshes.values()], [1/3, 2/3])
    for m in meshes.values():
        m["size_bin"] = int(np.searchsorted(cuts, m["vertices"]))
    chosen = set()
    anchor = "cuts_0_cow_02"
    while len(chosen) < budget:
        candidates = [e for e in edges if set(e)-chosen and len(chosen.union(e)) <= budget]
        if not candidates:
            break
        def score(edge):
            combined = chosen.union(edge)
            return (anchor in combined, len({meshes[n]["species"] for n in combined}),
                    len({meshes[n]["size_bin"] for n in combined}),
                    len({meshes[n]["cut"] for n in combined}),
                    len({int(3*directions[a,b]["overlap"]) for a,b in directions if {a,b} <= combined}),
                    sum({a,b} <= combined for a,b in edges))
        chosen.update(max(candidates, key=score))
    return dict(training_shapes_available=len(list((root/"shapes").glob("*.off"))),
                meshes=dict(sorted(meshes.items())), directions=list(directions.values()),
                size_terciles=cuts.tolist(), budget=budget, selected=sorted(chosen),
                selected_maps=[v["map"] for (a,b),v in directions.items() if {a,b} <= chosen])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--train", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--budget", default=10, type=int)
    args = p.parse_args()
    result = inventory(args.train, args.budget)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n")
    print(len(result["directions"]), "maps;", len(result["meshes"]), "required meshes")
    print(result["selected"])
