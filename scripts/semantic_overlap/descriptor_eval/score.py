"""Score frozen direct matches and candidate restrictions on the two official maps per pair."""
import argparse
from collections import defaultdict
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
import trimesh

from metrics.geodist_metric import calculate_geodesic_error
from utils.fmap_util import nn_query
from utils.shape_util import compute_geodesic_distmat, read_shape

ROOT = Path("research-results/semantic-overlap")
MANIFEST = ROOT / "anatomical-expansion-v1/vertices/validation.json"
TRAIN = Path("results/semantic_overlap/upstream-partialsmal/PARTIALSMAL/train")
WORK = Path("results/semantic_overlap/descriptor-eval")
DIRECT = ROOT / "anatomical-descriptors"
RESTRICTED = ROOT / "anatomical-echomatch"
FAMILIES = ("DINO","EchoMatch","E2","E3")
FRACTIONS = (1,5,10,25,50,100)


def write_csv(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def norm(a):
    a = a.astype(np.float64)
    norms = np.linalg.norm(a, axis=1, keepdims=True)
    assert np.isfinite(norms).all() and (norms > 0).all()
    return a / norms


def distances():
    manifest = json.loads(MANIFEST.read_text())
    for name, info in manifest["meshes"].items():
        mesh = TRAIN / "shapes" / (name+".off")
        assert sha(mesh) == info["off_sha256"]
        verts, faces = read_shape(str(mesh))
        area = trimesh.Trimesh(verts, faces, process=False).area
        dist = compute_geodesic_distmat(verts.astype("float32"), faces)
        assert np.isfinite(dist).all() and (dist.diagonal()==0).all() and area>0
        np.save(WORK / "dist" / (name+".npy"), (dist / np.sqrt(area)).astype("float32"))


def aggregate(rows, keys):
    groups = defaultdict(list)
    for row in rows:
        groups[tuple(row[k] for k in keys)].append(row)
    result = []
    for key, group in groups.items():
        queries = sum(r["queries"] for r in group)
        entry = dict(zip(keys,key))
        entry.update(queries=queries, empty_queries=sum(r["empty_queries"] for r in group))
        for metric in ("geodesic_error","retention","candidates","candidate_fraction","exact_nn"):
            entry[metric] = sum(r["queries"] * r[metric] for r in group) / queries
        result.append(entry)
    return result


def score():
    manifest = json.loads(MANIFEST.read_text())
    direct, restrictions = [], []
    endpoint_masks = {arm:{r["source"]:r["iou"] for r in json.loads(
        (ROOT/"anatomical-expanded-15200"/arm/"validation-15200.json").read_text())} for arm in ("E2","E3")}
    overlap_checks = []
    for pair in manifest["pairs"]:
        for direction in pair["directions"]:
            source,target = direction["source"], direction["target"]
            map_path = TRAIN / "maps" / direction["map"]
            assert sha(map_path) == direction["sha256"]
            raw = np.loadtxt(map_path,dtype=int)
            q = np.flatnonzero(raw>=0)
            gt = raw[q]
            with np.load(WORK/"fields"/(source+".npz")) as src, np.load(WORK/"fields"/(target+".npz")) as dst:
                sim = {f:norm(src[f])[q] @ norm(dst[f]).T for f in FAMILIES}
                # Double precision resolves near-equal cosines. Check the original pointwise matcher independently.
                reference = nn_query(torch.from_numpy(norm(dst["EchoMatch"])), torch.from_numpy(norm(src["EchoMatch"])[q])).numpy()
                masks = {f:dst[f+"_logits"]>0 for f in ("E2","E3")}
                for arm in masks:
                    predicted = src[arm+"_logits"] > 0
                    actual = raw >= 0
                    iou = np.count_nonzero(predicted & actual) / np.count_nonzero(predicted | actual)
                    overlap_checks.append(dict(source=source,arm=arm,local_iou=iou,
                                               original_gpu_iou=endpoint_masks[arm][source]))
            dist = np.load(WORK/"dist"/(target+".npy"), mmap_mode="r")
            n = dist.shape[0]
            assert len(raw) == manifest["meshes"][source]["vertices"] and gt.max()<n
            ordered = {f:np.argsort(-sim[f],axis=1,kind="stable") for f in FAMILIES}
            ranks = {f:(order==gt[:,None]).argmax(axis=1)+1 for f,order in ordered.items()}
            np.savez(WORK/(source+"_"+target+"-ranks.npz"),queries=q,gt=gt,**ranks)
            def row(method, percent, prediction, kept, size):
                # Evaluate the complete query set through the repository's y -> x error function.
                p2p = np.zeros(len(raw), dtype=int)
                p2p[q] = prediction
                error = calculate_geodesic_error(dist, gt, q, p2p, return_mean=False)
                assert np.array_equal(error, dist[gt,prediction])
                return dict(pair="|".join(pair["meshes"]),source=source,target=target,method=method,
                            percent=percent,queries=len(q),empty_queries=len(q) if size==0 else 0,
                            geodesic_error=float(error.mean(dtype=np.float64)),retention=float(np.mean(kept)),
                            candidates=size,candidate_fraction=size/n,exact_nn=float(np.mean(prediction==gt)))
            nearest = ordered["EchoMatch"][:,0]
            assert np.array_equal(nearest,reference), (source,target)
            restrictions.append(row("EchoMatch","all",nearest,np.ones(len(q)),n))
            for f,mask in masks.items():
                pred = np.where(mask[None,:],sim["EchoMatch"],-np.inf).argmax(axis=1) if mask.any() else nearest
                restrictions.append(row(f+" overlap","threshold",pred,mask[gt],int(mask.sum())))
            for pct in FRACTIONS:
                k = (n*pct + 99)//100
                for f,order in ordered.items():
                    kept = ranks[f]<=k
                    direct.append(row(f,pct,order[:,0],kept,k))
                    if f in masks:
                        candidates = order[:,:k]
                        scores = np.take_along_axis(sim["EchoMatch"],candidates,axis=1)
                        # Match the unrestricted tie rule: choose the smallest original target index.
                        pred = np.where(scores==scores.max(axis=1,keepdims=True),candidates,n).min(axis=1)
                        restrictions.append(row(f+" descriptors",pct,pred,kept,k))
                        if pct==100:
                            assert np.array_equal(pred,nearest) and kept.all()
    write_csv(DIRECT/"endpoint-parity.csv",overlap_checks)
    for folder, records in ((DIRECT,direct),(RESTRICTED,restrictions)):
        write_csv(folder/"per-direction.csv",records)
        write_csv(folder/"per-pair.csv",aggregate(records,("pair","method","percent")))
        write_csv(folder/"aggregate.csv",aggregate(records,("method","percent")))


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage",choices=("distances","score"))
    if p.parse_args().stage=="distances":
        distances()
    else:
        score()
