"""Paired coarse anatomical evaluation from archived raw responses and export receipts."""
import argparse
import csv
import json
from collections import Counter
from pathlib import Path

import numpy as np

from export_annotation import digest
from vlm_score import normalize

ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "research-results/semantic-overlap"
MAPPING = Path(__file__).with_name("restricted") / "coarse_mapping.json"
LIMBS = {"foreleg", "hind leg", "leg"}


def read(path):
    return json.loads(path.read_text())


def responses(run, name, arm):
    dest = run / name
    raw = []
    queries = []
    if arm == "A":
        receipt = read(dest / "completed.json")
        folder = dest / receipt["attempt"]
        validated = folder / "validated.json"
        attempts = [(receipt, folder)]
        geometry = []
    else:
        mesh = read(dest / "mesh.json")
        geometry = mesh["geometric_exclusions"]
        validated = dest / "validated.json"
        attempts = []
        for key in mesh["queries"]:
            q = read(dest / (key+".json"))
            attempts.append((q, dest / q["attempt"]))
    for q, folder in attempts:
        queries.append(q)
        try:
            obj = read(folder / "raw.txt")
        except json.JSONDecodeError:
            continue
        if not isinstance(obj, dict) or not isinstance(obj.get("regions"), list):
            continue
        for row in obj["regions"]:
            if isinstance(row, dict) and type(row.get("partfield_id")) is int:
                if "ids" not in q or row["partfield_id"] in q["ids"]:
                    raw.append(row)
    ids = Counter(r["partfield_id"] for r in raw)
    observed = {r["partfield_id"]:r for r in raw if ids[r["partfield_id"]] == 1}
    observed.update({r["partfield_id"]:r for r in geometry})
    usable = read(validated)["regions"] if validated.exists() else []
    return observed, {r["partfield_id"]:r for r in usable}, queries, len(geometry)


def score(args):
    groups = read(MAPPING)
    mapping = {term: category for category, terms in groups.items() for term in terms}
    reference = read(args.reference)
    rows, summary = [], {}
    for arm, run in args.runs.items():
        total, confusion, shapes = Counter(), Counter(), {}
        signature = read(run / "run.json")
        cohort = set(signature["packets"])
        partial = getattr(args, "reviewed_subset", False)
        if not reference or not set(reference) <= cohort or (not partial and set(reference) != cohort):
            raise ValueError(f"{arm}: different mesh cohort")
        peaks, reserved = [], []
        for name, entry in reference.items():
            checksum = entry["review"]["packet_sha256"]
            if checksum != signature["packets"][name]:
                raise ValueError(f"{name}: wrong packet")
            observed, usable, queries, ngeom = responses(run, name, arm)
            archive = args.archives / (name+".npz")
            if digest(archive) != entry.get("vertex_archive_sha256", entry.get("source_v1_npz_sha256")):
                raise ValueError(f"{name}: wrong vertex archive")
            with np.load(archive, allow_pickle=False) as data:
                ids = data["vertex_partfield_ids"]
            count = Counter(vertices=len(ids), queries=len(queries), geometry_assigned=ngeom,
                            valid_meshes=int(bool(usable)), errors=sum("error" in q for q in queries),
                            invalid_json=sum(q["invalid_json"] for q in queries),
                            seconds=sum(q["seconds"] for q in queries))
            mem = max((q["peak_allocated_bytes"] for q in queries), default=0)
            peaks.append(mem)
            reserved.append(max((q.get("peak_reserved_bytes",0) for q in queries), default=0))
            for truth in entry["review"]["regions"]:
                rid = truth["partfield_id"]
                row = observed.get(rid, {})
                n = int((ids == rid).sum())
                expected = truth["status"]
                if expected not in ("named","ambiguous","insufficient_visibility"):
                    raise ValueError(f"{name}/{rid}: incomplete reference")
                ref = mapping[normalize(truth["label"])] if expected == "named" else expected
                status = row.get("status", "missing")
                label = row.get("label")
                pred = mapping.get(normalize(label), "unresolved") if status == "named" and isinstance(label,str) else status
                available = usable.get(rid, {}).get("status") == "named"
                count["regions"] += 1
                count["validated_named"] += available
                count["validated_vertices"] += n * available
                count[f"{expected} -> {status}"] += 1
                exact = expected == "named" and ref != "unresolved" and status == "named" and ref == pred
                compatible = ref in LIMBS and pred in LIMBS and ref != pred and "leg" in (ref,pred)
                if expected == "named":
                    count["reference_named"] += 1
                    count["reference_vertices"] += n
                    count["strict"] += exact
                    count["strict_vertices"] += n * exact
                    count["validated_strict"] += exact and available
                    count["generic_compatible_extra"] += compatible
                    count["generic_compatible_extra_vertices"] += n * compatible
                    if ref in LIMBS:
                        confusion[f"{ref} -> {pred}"] += 1
                rows.append(dict(arm=arm, mesh=name, id=rid, vertices=n, reference=expected,
                                 reference_label=truth["label"], reference_coarse=ref,
                                 prediction=status, raw_label=label, predicted_coarse=pred, strict=exact,
                                 generic_compatible_extra=compatible, validated_named=available))
            shapes[name] = dict(count, peak_allocated_bytes=mem)
            total.update(count)
        sessions = list(run.glob("session-*/runtime.json"))
        summary[arm] = dict(counts=dict(total), per_mesh=shapes, limb_confusion=dict(confusion),
                            unscored_meshes=sorted(cohort-set(reference)),
                            strict_region_fraction=total["strict"]/total["reference_named"],
                            strict_vertex_fraction=total["strict_vertices"]/total["reference_vertices"],
                            validated_vertex_coverage=total["validated_vertices"]/total["vertices"],
                            peak_allocated_bytes=max(peaks), peak_reserved_bytes=max(reserved), load_seconds=[read(p)["load_seconds"] for p in sessions],
                            session_seconds=[read(p)["seconds"] for p in run.glob("session-*/elapsed.json")])
    paired = []
    for arm1, arm2 in (("A","B"),("A","C"),("B","C")):
        if arm1 not in summary or arm2 not in summary:
            continue
        lhs = {(r["mesh"],r["id"]):r for r in rows if r["arm"] == arm1 and r["reference"] == "named"}
        rhs = {(r["mesh"],r["id"]):r for r in rows if r["arm"] == arm2 and r["reference"] == "named"}
        if lhs.keys() != rhs.keys():
            raise ValueError("Mismatched paired regions")
        changes = Counter()
        for key, before in lhs.items():
            after = rhs[key]
            transition = {(False,True):"gained",(True,False):"lost",(True,True):"both_correct",
                          (False,False):"both_incorrect"}[(before["strict"],after["strict"])]
            changes[transition] += 1
            changes[transition+"_vertices"] += before["vertices"]
        paired.append(dict(before=arm1, after=arm2, counts=dict(changes)))
    args.output.mkdir(parents=True, exist_ok=False)
    if paired:
        (args.output/"paired.json").write_text(json.dumps(paired,indent=2)+"\n")
    (args.output/"summary.json").write_text(json.dumps(summary,indent=2)+"\n")
    with (args.output/"regions.csv").open("w") as f:
        writer=csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--reference",type=Path,default=ROOT/"docs/research-protocols/manifests/partialsmal-k8-reviewed-v2.json")
    p.add_argument("--archives",type=Path,default=ROOT/"results/semantic_overlap/pilot/annotations")
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--reviewed-subset", action="store_true", help="Score only the fully reviewed meshes in the supplied reference")
    for arm in "ABC":
        p.add_argument("--"+arm,type=Path)
    a=p.parse_args()
    a.runs={arm:getattr(a,arm) for arm in "ABC" if getattr(a,arm) is not None}
    if not a.runs:
        p.error("Supply at least one experiment")
    score(a)
