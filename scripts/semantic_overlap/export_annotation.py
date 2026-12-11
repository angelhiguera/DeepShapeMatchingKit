"""Export reviewed region names in original OFF vertex order, one training mesh at a time."""
import argparse
import hashlib
from functools import lru_cache
import json
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import trimesh


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify_order(original, partfield):
    # PartField may have applied translation and a uniform positive scale.
    if not np.array_equal(original.faces, partfield.faces):
        raise ValueError("OFF and PartField triangle indices differ")
    def canonical(mesh):
        vertices = np.asarray(mesh.vertices)
        extent = np.ptp(vertices, axis=0).max()
        if not np.isfinite(vertices).all() or extent <= 0:
            raise ValueError("Invalid vertex coordinates")
        return (vertices - vertices.min(0)) / extent

    if original.vertices.shape != partfield.vertices.shape:
        raise ValueError("OFF and PartField vertex counts differ")
    error = float(np.max(np.abs(canonical(original) - canonical(partfield))))
    if error > 1e-6:
        raise ValueError("OFF and PartField vertex order or geometry differs")


    return dict(vertices=len(original.vertices), faces=len(original.faces), face_indices_equal=True,
                max_normalized_coordinate_error=error, tolerance=1e-6)


def vertex_regions(mesh, raw):
    if raw.shape != (len(mesh.faces),) or not np.issubdtype(raw.dtype, np.integer):
        raise ValueError("Expected one integer PartField ID per face")
    original_ids, compact = np.unique(raw, return_inverse=True)
    votes = np.zeros((len(mesh.vertices), len(original_ids)))
    for corners in mesh.faces.T:
        np.add.at(votes, (corners, compact), mesh.area_faces)
    winners = votes.argmax(axis=1).astype(np.int64)
    winners[votes.max(axis=1) == 0] = -1
    return original_ids, winners


def validated_labels(annotation, manifest, original_ids):
    rows = annotation["regions"]
    if {r["partfield_id"] for r in rows} != set(original_ids) or len(rows) != len(original_ids):
        raise ValueError("Expected one annotation for each original PartField ID")
    by_id = {r["partfield_id"]: r for r in rows}
    labels = []
    for rid, evidence in zip(original_ids, manifest["selection"]["regions"], strict=True):
        row = by_id[rid]
        if evidence["partfield_id"] != rid:
            raise ValueError("Render region mapping differs from face labels")
        usable = {im["view"] for im in evidence["images"] if im["qualified"]}
        cited = set(row["views"])
        if not cited <= {im["view"] for im in evidence["images"]}:
            raise ValueError("Cited view lacks a highlight for this region")
        if row["status"] == "named":
            if not isinstance(row["label"], str) or not row["label"].strip() or not cited & usable:
                raise ValueError("Named regions require a label and qualifying evidence")
            labels.append(row["label"].strip())
        elif row["status"] in ("ambiguous", "insufficient_visibility") and row["label"] is None:
            labels.append(None)
        else:
            raise ValueError("Invalid annotation status or label")
    return labels


@lru_cache(maxsize=1)
def encoder(revision):
    from transformers import AutoModelForCausalLM, AutoTokenizer

    model_id = "qihoo360/fg-clip-base"
    tokenizer = AutoTokenizer.from_pretrained(model_id, revision=revision)
    model = AutoModelForCausalLM.from_pretrained(model_id, revision=revision, trust_remote_code=True).eval()
    return tokenizer, model


def encode(labels, revision):
    import torch
    tokenizer, model = encoder(revision)
    valid = [i for i, label in enumerate(labels) if label is not None]
    tokens = tokenizer([labels[i] for i in valid], max_length=77, padding="max_length",
                       truncation=True, return_tensors="pt")
    with torch.inference_mode():
        vectors = model.get_text_features(tokens.input_ids, walk_short_pos=True).float()
        vectors = (vectors / vectors.norm(dim=-1, keepdim=True)).cpu().numpy()
    if vectors.ndim != 2 or not np.isfinite(vectors).all():
        raise ValueError("Invalid FG-CLIP features")
    embeddings = np.zeros((len(labels), vectors.shape[1]), dtype=np.float32)
    embeddings[valid] = vectors
    return embeddings


def export(args):
    manifest = json.loads(args.metadata.read_text())
    annotation = json.loads(args.annotation.read_text())
    if annotation["metadata_sha256"] != digest(args.metadata):
        raise ValueError("Annotation belongs to a different render")
    if not all(annotation[key] for key in ("annotator", "prompt_version", "segmentation_version")):
        raise ValueError("Missing annotation provenance")
    if (digest(args.ply), digest(args.labels)) != (manifest["mesh_sha256"], manifest["labels_sha256"]):
        raise ValueError("Render input hashes differ")
    original = trimesh.load(args.off, process=False)
    geometry = verify_order(original, trimesh.load(args.ply, process=False))
    raw = np.load(args.labels, allow_pickle=False)
    original_ids, ids = vertex_regions(original, raw)
    vertex_partfield_ids = np.full_like(ids, -1)
    assigned = ids >= 0
    vertex_partfield_ids[assigned] = original_ids[ids[assigned]]
    labels = validated_labels(annotation, manifest, original_ids)
    ids[np.isin(ids, [i for i, label in enumerate(labels) if label is None])] = -1
    if not (ids >= 0).any():
        raise ValueError("No vertices with a reviewed name")
    revision = args.encoder_revision
    if len(revision) != 40 or any(c not in "0123456789abcdef" for c in revision):
        raise ValueError("Specify the FG-CLIP checkpoint commit SHA")
    embeddings = encode(labels, revision)
    provenance = dict(geometry=geometry, annotation=annotation, render=manifest, off_sha256=digest(args.off),
                      encoder="qihoo360/fg-clip-base", revision=revision, short_caption=True)
    args.out.mkdir(parents=True, exist_ok=True)
    dest = args.out / (args.off.stem + ".npz")
    with NamedTemporaryFile(dir=args.out, suffix=".npz") as tmp:
        np.savez_compressed(tmp, region_ids=ids, text_embeddings=embeddings,
                            face_partfield_ids=raw, vertex_partfield_ids=vertex_partfield_ids,
                            partfield_ids=original_ids,
                            provenance=json.dumps(provenance))
        tmp.flush()
        # Publish only a complete file and preserve any existing annotation.
        dest.hardlink_to(tmp.name)
    print(dest)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("off", "ply", "labels", "metadata", "annotation", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--encoder-revision", required=True)
    export(parser.parse_args())
