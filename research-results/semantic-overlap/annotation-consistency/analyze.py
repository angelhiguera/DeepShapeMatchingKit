"""Audit reliable labels at both endpoints of frozen directional correspondences."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

from scripts.semantic_overlap.anatomy import CATEGORIES, DISTANCES

OUT = Path(__file__).resolve().parent
V1 = OUT.parent / "anatomical-expansion-v1"
V2 = OUT.parent / "anatomical-expansion-v2"
SPLITS = {
    "training": (V2 / "vertices/fitting.json", "b7a4cbda5ee0505382a89dd67299f0fc27315b7ac27c58067a46f46138458854", 94),
    "validation": (V1 / "vertices/validation.json", "9df7e33ab996a7c2c8128c50511d3188e5d4aed09c3bc9e9fb2291ad31c51d3c", 9),
}


def verify(path, expected):
    if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
        raise ValueError(f"Frozen file hash mismatch: {path}")


def write_csv(name, rows):
    with (OUT / name).open("w", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def analyze(data_root):
    coverage, distances, mismatches, directions = [], [], [], []
    records = {}
    for folder in (V1, V2):
        records.update(json.loads((folder / "coverage.json").read_bytes())["meshes"])
    graph = np.asarray(DISTANCES)
    for split, (path, digest, pairs) in SPLITS.items():
        verify(path, digest)
        manifest = json.loads(path.read_bytes())
        assert len(manifest["pairs"]) == pairs and manifest["categories"] == list(CATEGORIES)
        np.testing.assert_array_equal(manifest["distances"], graph)
        labels = {}
        for name, info in manifest["meshes"].items():
            archive = path.parent / (name + ".npz")
            verify(archive, info["archive_sha256"])
            verify(data_root / "shapes" / (name + ".off"), info["off_sha256"])
            verify(Path(records[name]["annotation"]), info["annotation_sha256"])
            with np.load(archive, allow_pickle=False) as arrays:
                ids = arrays["anatomical_ids"]
            assert ids.shape == (info["vertices"],) and ids.dtype == np.int64
            assert np.all((ids >= -1) & (ids < len(CATEGORIES)))
            labels[name] = ids
        matrix = np.zeros_like(graph)
        mapped_total = 0
        seen = set()
        for pair in manifest["pairs"]:
            a, b = pair["meshes"]
            assert {(d["source"], d["target"]) for d in pair["directions"]} == {(a, b), (b, a)}
            for direction in pair["directions"]:
                src, dst = direction["source"], direction["target"]
                assert (src, dst) not in seen
                seen.add((src, dst))
                map_path = data_root / "maps" / direction["map"]
                verify(map_path, direction["sha256"])
                mapping = np.loadtxt(map_path, dtype=np.int64)
                assert mapping.shape == labels[src].shape and np.all((mapping >= -1) & (mapping < len(labels[dst])))
                valid = mapping >= 0
                source = labels[src][valid]
                target = labels[dst][mapping[valid]]
                both = (source >= 0) & (target >= 0)
                left, right = source[both], target[both]
                np.add.at(matrix, (left, right), 1)
                counts = np.bincount(graph[left, right], minlength=5)
                directions.append(dict(split=split, source=src, target=dst, mapped=len(source), both_reliable=len(left),
                                       **{f"distance_{k}": int(n) for k, n in enumerate(counts)}))
                mapped_total += len(source)
        assert len(seen) == 2 * pairs
        n = int(matrix.sum())
        coverage.append(dict(split=split, pairs=pairs, directions=len(seen), mapped=mapped_total,
                             both_reliable=n, percent_of_mapped=100*n/mapped_total))
        for k in range(5):
            count = int(matrix[graph == k].sum())
            distances.append(dict(split=split, distance=k, count=count, both_reliable=n, percent_of_both_reliable=100*count/n))
        different = n - int(np.trace(matrix))
        ranked = []
        for i, first in enumerate(CATEGORIES):
            for j in range(i + 1, len(CATEGORIES)):
                forward, reverse = int(matrix[i, j]), int(matrix[j, i])
                ranked.append(dict(split=split, category_a=first, category_b=CATEGORIES[j], distance=int(graph[i,j]),
                                   a_to_b=forward, b_to_a=reverse, total=forward+reverse,
                                   percent_of_mismatches=100*(forward+reverse)/different))
        mismatches.extend(sorted(ranked, key=lambda r: -r["total"]))
    write_csv("coverage.csv", coverage)
    write_csv("distances.csv", distances)
    write_csv("mismatches.csv", mismatches)
    write_csv("directions.csv", directions)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=Path("results/semantic_overlap/descriptor-eval/train"),
                        help="PartialSMAL training-data directory holding the frozen shapes and maps for both splits")
    analyze(parser.parse_args().data_root)
