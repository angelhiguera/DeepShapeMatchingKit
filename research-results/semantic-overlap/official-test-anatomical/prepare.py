"""Prepare the official-test shape inventory and render original PartField packets."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import shutil
import sys
from types import SimpleNamespace

import trimesh

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[2]
LOCAL = ROOT / "results/semantic_overlap" / OUT.name
SCRIPTS = ROOT / "scripts/semantic_overlap"
V1 = OUT.with_name("anatomical-expansion-v1")
V2 = OUT.with_name("anatomical-expansion-v2")
SOURCE = OUT.with_name("official-test") / "evaluation.json"
SHAPES = LOCAL.parent / "official-test/test/shapes"
sys.path.insert(0, str(SCRIPTS))
from local_batch import process
from export_annotation import digest


def read(path):
    return json.loads(path.read_text())


def write(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    data = json.dumps(obj, indent=2) + "\n"
    if path.exists() and path.read_text() != data:
        raise ValueError(f"Existing record differs: {path}")
    path.write_text(data)


def inputs():
    frozen = read(SOURCE)["maps"]
    hashes, pairs = {}, Counter()
    for row in frozen:
        name = row["source"]
        assert set(row["pair"]) == {name, row["target"]}
        assert hashes.setdefault(name, row["off_sha256"]) == row["off_sha256"]
        pairs[tuple(row["pair"])] += 1
    assert len(pairs) == 50 and set(pairs.values()) == {2} and len(hashes) == 89
    assert len({n.split("_", 2)[2] for n in hashes}) == 20
    meshes = {}
    for name in sorted(hashes):
        off = SHAPES / (name + ".off")
        assert digest(off) == hashes[name]
        obj = trimesh.load(off, process=False)
        _, cut, species, animal = name.split("_")
        meshes[name] = dict(
            split="official_test",
            species=species,
            identity=species + "_" + animal,
            cut=int(cut),
            vertices=len(obj.vertices),
            faces=len(obj.faces),
            off_sha256=hashes[name],
        )
    assert {m["species"] for m in meshes.values()} == {"cougar", "hippo", "horse"}
    # Deterministic identity-independent ordering for the separate single-mesh packets.
    names = sorted(meshes, key=lambda n: hashlib.sha256(n.encode()).digest())
    batches = [names[i : i + 13] for i in range(0, len(names), 13)]
    return dict(
        source=str(SOURCE.relative_to(ROOT)),
        source_sha256=digest(SOURCE),
        pairs=sorted(pairs),
        meshes=meshes,
        batches=batches,
    )


def loader_pairs():
    """Copy the existing directional inventory metadata without opening any map."""
    pairs = {}
    for row in read(SOURCE)["maps"]:
        a, b = row["pair"]
        src, tgt = row["source"], row["target"]
        pair = pairs.setdefault(
            (a, b), dict(meshes=[a, b], sample_map=row["loader_entry"], directions=[])
        )
        assert pair["sample_map"] == row["loader_entry"] and a < b
        pair["directions"].append(
            dict(
                source=src, target=tgt, map=f"{src}_{tgt}.vts", sha256=row["map_sha256"]
            )
        )
    for (a, b), pair in pairs.items():
        assert {(d["source"], d["target"]) for d in pair["directions"]} == {
            (a, b),
            (b, a),
        }
    return [pairs[k] for k in sorted(pairs)]


def prepare(action, batch=None):
    original = read(V1 / "provenance.json")
    for path, sha in original["scripts"].items():
        assert digest(ROOT / path) == sha
    prompts = read(V2 / "prompt-provenance.json")
    assert digest(V2 / "annotation-prompt.md") == prompts["visual_instruction_sha256"]
    assert (
        digest(ROOT / prompts["packet_template"]) == prompts["packet_template_sha256"]
    )
    manifest = inputs()
    write(OUT / "manifest.json", manifest)
    for i, names in enumerate(manifest["batches"], 1):
        if batch and i != batch:
            continue
        folder = LOCAL / f"batch-{i:02}"
        specs = {n: manifest["meshes"][n] for n in names}
        if action == "inventory":
            write(folder / "manifest.json", dict(selected=names, meshes=specs))
            for s in (
                "partfield_pilot.sbatch",
                "partfield_batch.py",
                "export_annotation.py",
            ):
                shutil.copyfile(SCRIPTS / s, folder / s)
        else:
            stamp = read(folder / "partfield/batch.json")
            assert (
                stamp["manifest_sha256"] == digest(folder / "manifest.json")
                and stamp["provenance"] == original["partfield"]
            )
            opts = SimpleNamespace(
                bundles=folder / "partfield/bundles",
                stage="prepare",
                work=folder / "local",
                annotations=folder / "unused-exports",
                reviews=folder / "unused-reviews",
            )
            for n in names:
                assert (
                    read(opts.bundles / n / "partfield.json")["provenance"]
                    == original["partfield"]
                )
                process(opts, n, specs[n])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["inventory", "render"])
    parser.add_argument("--batch", type=int, choices=range(1, 8))
    args = parser.parse_args()
    prepare(args.action, args.batch)
