"""Prepare, export or audit manifest-selected pilot shapes using the local environments."""
import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import time
from types import SimpleNamespace

import numpy as np
import trimesh

from export_annotation import digest, export, validated_labels, verify_order, vertex_regions

REVISION = "454d76372c2cf5eb48fa0d871fd0534481484d97"


def filesums(root):
    return {str(p.relative_to(root)): digest(p) for p in sorted(root.rglob("*")) if p.is_file()}


def cached_dir(dest, build, inputs):
    stamp = dest.with_suffix(".receipt.json")
    if dest.exists():
        receipt = json.loads(stamp.read_text())
        if receipt != dict(inputs=inputs, outputs=filesums(dest)):
            raise ValueError(f"Stale {dest}; retain it and select a fresh work directory")
        return
    with TemporaryDirectory(dir=dest.parent) as tmp:
        staged = Path(tmp) / "build"
        build(staged)
        receipt = dict(inputs=inputs, outputs=filesums(staged))
        staged_stamp = Path(tmp) / "receipt.json"
        staged_stamp.write_text(json.dumps(receipt, indent=2))
        staged_stamp.replace(stamp)
        staged.rename(dest)


def validate_archive(path, off, ply, labels, reviewed=None):
    original = trimesh.load(off, process=False)
    geometry = verify_order(original, trimesh.load(ply, process=False))
    raw = np.load(labels, allow_pickle=False)
    keys, winners = vertex_regions(original, raw)
    with np.load(path, allow_pickle=False) as data:
        info = json.loads(data["provenance"].item())
        if (info["off_sha256"],info["render"]["mesh_sha256"],info["render"]["labels_sha256"],info["revision"]) != (
            digest(off),digest(ply),digest(labels),REVISION):
            raise ValueError(f"{path}: input hashes or encoder revision changed")
        if reviewed is not None and json.loads(reviewed.read_text()) != info["annotation"]:
            raise ValueError(f"{path}: review differs")
        names = validated_labels(info["annotation"], info["render"], keys)
        np.testing.assert_array_equal(raw, data["face_partfield_ids"])
        np.testing.assert_array_equal(keys, data["partfield_ids"])
        assigned = winners >= 0
        originals = np.full(len(winners), -1, dtype=np.int64)
        originals[assigned] = keys[winners[assigned]]
        np.testing.assert_array_equal(originals, data["vertex_partfield_ids"])
        named = np.array([label is not None for label in names])
        winners[~named[winners]] = -1
        np.testing.assert_array_equal(winners, data["region_ids"])
        emb = data["text_embeddings"]
        if (data["region_ids"].dtype != np.int64 or emb.dtype != np.float32 or emb.shape != (len(keys),512)
                or not assigned.any() or not (winners >= 0).any() or not np.isfinite(emb).all()):
            raise ValueError(f"{path}: invalid training arrays")
        np.testing.assert_allclose(np.linalg.norm(emb,axis=1), named, atol=1e-5)
    return dict(geometry=geometry, labelled_vertices=int((winners>=0).sum()), sha256=digest(path))


def process(args, name, spec):
    base = args.bundles / name
    off, ply, labels = base / (name+".off"), base/"mesh.ply", base/"faces.npy"
    work = args.work / name
    work.mkdir(parents=True, exist_ok=True)
    record = json.loads((base/"partfield.json").read_text())
    actual = {p.name:digest(p) for p in (off, ply, labels)}
    if actual != record["files"] or actual[off.name] != spec["off_sha256"]:
        raise ValueError(f"{name}: transfer hashes differ")
    reviewed = args.reviews / (name+".json")
    dest = args.annotations / (name+".npz")
    if dest.exists():
        return validate_archive(dest, off, ply, labels, reviewed if reviewed.exists() else None)
    if args.stage == "audit":
        raise FileNotFoundError(dest)
    renderdir, packet = work/"render", work/"packet"
    meta = renderdir/"metadata.json"
    if args.stage == "prepare":
        from render_multiview import render
        from annotate_regions import prepare
        geometry = verify_order(trimesh.load(off,process=False),trimesh.load(ply,process=False))
        raw = np.load(labels, allow_pickle=False)
        if raw.shape != (geometry["faces"],) or len(np.unique(raw)) != 8:
            raise ValueError("Expected eight face regions")
        cached_dir(renderdir, lambda path: render(ply,labels,path), dict(**actual, renderer=digest(
            Path(__file__).with_name("render_multiview.py"))))
        cached_dir(packet, lambda path: prepare(meta,path), dict(metadata=digest(meta),
                   prompt=digest(Path(__file__).with_name("annotation_prompt.md")),
                   interface=digest(Path(__file__).with_name("annotate_regions.py"))))
        return dict(geometry=geometry, awaiting_review=str(packet))
    if not reviewed.is_file():
        raise ValueError(f"Awaiting reviewed labels: {reviewed}")
    receipt = json.loads((packet/"packet.json").read_text())
    review = json.loads(reviewed.read_text())
    if (review["packet_sha256"] != digest(packet/"packet.json") or receipt["metadata_sha256"] != digest(meta)
            or any(digest(packet/k)!=v for k,v in receipt["hashes"].items())):
        raise ValueError("Packet changed since review")
    export(SimpleNamespace(metadata=meta, annotation=reviewed, off=off, ply=ply,
                           labels=labels, encoder_revision=REVISION, out=args.annotations))
    return validate_archive(dest, off, ply, labels, reviewed)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage",choices=["prepare","export","audit"])
    for key in ("manifest","bundles","work","reviews","annotations"):
        p.add_argument("--"+key,type=Path,required=True)
    p.add_argument("--all-required",action="store_true",help="Audit all training references")
    args = p.parse_args()
    if args.all_required and args.stage != "audit":
        p.error("--all-required applies to the completeness audit")
    args.work.mkdir(parents=True,exist_ok=True)
    inventory = json.loads(args.manifest.read_text())
    names = inventory["meshes"] if args.all_required else inventory["selected"]
    failures = []
    for name in names:
        start = time.monotonic()
        entry = dict(name=name, stage=args.stage)
        try:
            entry.update(process(args,name,inventory["meshes"][name]))
        except Exception as exc:
            failures.append(name)
            entry["error"] = repr(exc)
        entry["seconds"] = round(time.monotonic()-start,3)
        print(json.dumps(entry),flush=True)
        with (args.work/"events.jsonl").open("a") as f:
            print(json.dumps(entry),file=f)
    if failures:
        raise SystemExit(f"{len(failures)}/{len(names)} incomplete; see events.jsonl")
