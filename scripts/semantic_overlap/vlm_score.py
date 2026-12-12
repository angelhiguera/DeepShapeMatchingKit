"""Score a completed frozen pilot run offline, separately against each review."""
import argparse
from collections import Counter
import csv
import json
import os
from pathlib import Path

import numpy as np
from PIL import Image

from export_annotation import digest
from vlm_packets import read_packet


# Equivalent expressions for the same anatomical structure and specificity.
SYNONYMS = {"front leg": "foreleg", "fore leg": "foreleg", "forelimb": "foreleg",
            "hindleg": "hind leg", "hindlimb": "hind leg", "rear leg": "hind leg",
            "mandible": "lower jaw", "abdomen": "belly"}
LIMBS = {"foreleg", "leg", "hind leg"}


def normalize(s):
    return " ".join(s.casefold().replace("-", " ").split())


def score(ref, inputs, run, archives, output):
    reviews = json.loads(ref.read_text())
    manifest = json.loads((run / "run.json").read_text())
    counts, limbs, raw_limbs = Counter(), Counter(), Counter()
    per_shape, rows, links, previews = {}, [], [], {}
    for name, entry in reviews.items():
        review = entry["review"]
        checksum = review["packet_sha256"]
        if checksum != manifest["packets"][name]:
            raise ValueError(f"{name}: wrong run inputs")
        packet, _ = read_packet(inputs / name, checksum)
        result = json.loads((run / name / "completed.json").read_text())
        attempt = run / name / result["attempt"]
        valid = "error" not in result
        # Audit what the model actually said even if another row invalidated the packet.
        raw_by_id = {}
        if not result["invalid_json"]:
            raw = json.loads((attempt / "raw.txt").read_text())
            raw_rows = raw.get("regions") if isinstance(raw, dict) else None
            if isinstance(raw_rows, list):
                for raw_row in raw_rows:
                    if isinstance(raw_row, dict) and type(raw_row.get("partfield_id")) is int:
                        raw_by_id.setdefault(raw_row["partfield_id"], []).append(raw_row)
        predicted = {}
        if valid:
            prediction = json.loads((attempt / "validated.json").read_text())
            if prediction["packet_sha256"] != checksum:
                raise ValueError(f"{name}: mismatched prediction")
            predicted = {r["partfield_id"]:r for r in prediction["regions"]}
        label_archive = archives / (name + ".npz")
        if digest(label_archive) != entry.get("source_v1_npz_sha256", entry.get("annotation_sha256")):
            raise ValueError(f"{name}: wrong vertex archive")
        with np.load(label_archive, allow_pickle=False) as archive:
            ids = archive["vertex_partfield_ids"]
        c = Counter(vertices=len(ids), invalid_packets=int(not valid), invalid_json=int(result["invalid_json"]))
        for key in ("missing_ids", "unexpected_ids", "duplicate_ids"):
            c[key] = len(result.get(key, []))
        c["malformed_ids"] = result.get("malformed_ids", 0)
        c["unassigned_vertices"] = int((ids < 0).sum())
        c["inference_seconds"] = result["seconds"]
        for truth in review["regions"]:
            rid = truth["partfield_id"]
            n = int((ids == rid).sum())
            target = truth["status"]
            row = predicted.get(rid, {})
            status = row.get("status", "invalid_packet")
            a, b = [normalize(r.get("label") or "") for r in (truth,row)]
            observed = raw_by_id.get(rid, [])
            raw_row = observed[0] if len(observed) == 1 else {}
            raw_status = raw_row.get("status", "unavailable")
            if not isinstance(raw_status, str):
                raw_status = "malformed"
            raw_label = raw_row.get("label")
            raw_named = raw_status == "named" and isinstance(raw_label, str) and bool(raw_label.strip())
            if raw_named:
                raw_name = normalize(raw_label)
                c["raw_named_regions"] += 1
                c["raw_named_vertices"] += n
                c["raw_ambiguous_named"] += int(target == "ambiguous")
                c["raw_visibility_named"] += int(target == "insufficient_visibility")
                if target == "named":
                    raw_agree = SYNONYMS.get(raw_name, raw_name) == SYNONYMS.get(a, a)
                    c["raw_exact_named"] += int(raw_name == a)
                    c["raw_anatomical_named"] += int(raw_agree)
                    c["raw_exact_named_vertices"] += n * (raw_name == a)
                    c["raw_anatomical_named_vertices"] += n * raw_agree
            raw_target = SYNONYMS.get(a, a) or target
            raw_value = SYNONYMS.get(raw_name, raw_name) if raw_named else raw_status
            if raw_target in LIMBS or raw_value in LIMBS:
                raw_limbs[f"{raw_target} -> {raw_value}"] += 1
            c[f"raw {target} -> {raw_status}"] += 1
            if target == "named" and raw_status in ("ambiguous", "insufficient_visibility"):
                c["raw_unnecessary_abstentions"] += 1
            exact = target == status and a == b
            a1, b1 = [SYNONYMS.get(x,x) for x in (a,b)]
            anatomical = target == status and a1 == b1
            if a1 in LIMBS or b1 in LIMBS:
                limbs[f"{a1 or target} -> {b1 or status}"] += 1
            c["regions"] += 1
            c["named"] += int(status == "named")
            c["named_vertices"] += n * (status == "named")
            c["reference_named"] += int(target == "named")
            c["reference_named_vertices"] += n * (target == "named")
            c["exact_named"] += int(exact and target == "named")
            c["anatomical_named"] += int(anatomical and target == "named")
            c["exact_named_vertices"] += n * (exact and target == "named")
            c["anatomical_named_vertices"] += n * (anatomical and target == "named")
            c["decision_agreement"] += int(exact)
            c["vertices_" + status] += n
            c[f"{target} -> {status}"] += 1
            image = inputs / name / f"region_{rid}.png"
            if not image.exists():
                image = inputs / name / packet["images"][0]
            link = Path(os.path.relpath(image, output)).as_posix()
            rows.append(dict(shape=name, id=rid, vertices=n, reference=target, reference_label=a,
                             predicted=status, predicted_label=b, exact=exact, anatomical=anatomical,
                             raw_rows=json.dumps(raw_by_id.get(rid, [])), image=link, preview=""))
            if not exact:
                preview = Path("views") / f"{name}-{rid}.webp"
                previews[preview] = image
                rows[-1]["preview"] = preview.as_posix()
                detail = ""
                if not valid and observed:
                    detail = " · raw: " + ", ".join(str(r.get("label") or r.get("status")) for r in observed)
                links.append(f"- {name}, [{rid}]({preview.as_posix()}) · {a or target} → {b or status}{detail}"
                             f" · [full resolution]({link})")
        counts.update(c)
        per_shape[name] = dict(metrics(c), counts=dict(c), peak_allocated_bytes=result["peak_allocated_bytes"],
                               peak_reserved_bytes=result["peak_reserved_bytes"], validation={
                                   k:result[k] for k in ("invalid_json","missing_ids","unexpected_ids",
                                                         "duplicate_ids","malformed_ids","error") if k in result})
    output.mkdir(parents=True, exist_ok=False)
    if previews:
        (output / "views").mkdir()
    for dest, source in previews.items():
        with Image.open(source) as image:
            image.thumbnail((1152, 552), Image.Resampling.LANCZOS)
            image.save(output / dest, format="WEBP", quality=78)
    sessions = list(run.glob("session-*/runtime.json"))
    loads = [json.loads(p.read_text())["load_seconds"] for p in sessions]
    elapsed = list(run.glob("session-*/elapsed.json"))
    bytes_used = lambda root: sum(p.stat().st_size for p in root.rglob("*") if p.is_file())
    efficiency = dict(session_load_seconds=loads, completed_session_seconds=[
        json.loads(p.read_text())["seconds"] for p in elapsed], sessions_without_elapsed=len(sessions)-len(elapsed),
        estimated_255_gpu_hours_one_load=(sum(loads)/len(loads) +
            255*counts["inference_seconds"]/len(reviews))/3600,
        input_bytes=bytes_used(inputs), prediction_bytes=bytes_used(run),
        peak_allocated_bytes=max(x["peak_allocated_bytes"] for x in per_shape.values()),
        peak_reserved_bytes=max(x["peak_reserved_bytes"] for x in per_shape.values()))
    report = dict(reference=ref.name, counts=dict(counts), metrics=metrics(counts), per_shape=per_shape,
                  limb_confusion=dict(limbs), raw_limb_confusion=dict(raw_limbs), efficiency=efficiency)
    (output / "summary.json").write_text(json.dumps(report,indent=2)+"\n")
    (output / "disagreements.md").write_text("# Region disagreements\n\n"+"\n".join(links)+"\n")
    with (output / "regions.csv").open("w",newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def metrics(c):
    return dict(exact_named=c["exact_named"]/c["reference_named"],
                anatomical_named=c["anatomical_named"]/c["reference_named"],
                vertex_exact_named=c["exact_named_vertices"]/c["reference_named_vertices"],
                vertex_anatomical_named=c["anatomical_named_vertices"]/c["reference_named_vertices"],
                decision_agreement=c["decision_agreement"]/c["regions"],
                named_fraction=c["named"]/c["regions"], vertex_coverage=c["named_vertices"]/c["vertices"])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("inputs","run","archives","output","reference"):
        p.add_argument("--"+key, type=Path, required=True)
    a = p.parse_args()
    score(a.reference, a.inputs, a.run, a.archives, a.output)
