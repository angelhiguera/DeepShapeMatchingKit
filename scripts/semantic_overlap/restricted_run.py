"""Run restricted-vocabulary mesh or region queries on frozen annotation packets."""
import argparse
import fcntl
import json
import os
import time
from pathlib import Path
from tempfile import mkdtemp

from annotate_regions import write_new
from export_annotation import digest
from vlm_inference import HuggingFaceVLM, validate
from vlm_packets import read_packet

LABELS = {"head", "neck", "torso", "hindquarters", "foreleg", "hind leg", "tail", "leg"}
PROMPTS = Path(__file__).with_name("restricted")


def groups(meta, mode):
    eligible, excluded = [], []
    for region in meta["selection"]["regions"]:
        rid = region["partfield_id"]
        if any(im["qualified"] for im in region["images"]):
            eligible.append(rid)
        else:
            excluded.append(dict(partfield_id=rid, status="insufficient_visibility", label=None, views=[]))
    if mode == "B":
        return ([eligible] if eligible else []), excluded
    return [[rid] for rid in eligible], excluded


def annotate_mesh(model, src, dest, mode, checksum, cfg, prompt, version, session):
    packet, meta = read_packet(src, checksum)
    batches, excluded = groups(meta, mode)
    dest.mkdir(exist_ok=True)
    if (dest / "mesh.json").exists():
        return
    results, rows, errors = [], list(excluded), []
    for ids in batches:
        key = "all-regions" if mode == "B" else str(ids[0])
        done = dest / (key + ".json")
        if not done.exists():
            attempt = Path(mkdtemp(prefix=key+"-", dir=dest))
            query = prompt + "\nRequested PartField IDs: " + json.dumps(ids) + "\n"
            images = ["global.png", *(f"region_{i}.png" for i in ids)]
            if not set(images) <= set(packet["images"]):
                raise ValueError("Missing indexed image")
            (attempt / "prompt.txt").write_text(query, encoding="utf-8")
            began = time.monotonic()
            raw, stats = model.predict(query, [src / n for n in images])
            (attempt / "raw.txt").write_text(raw, encoding="utf-8")
            diagnostic = {}
            sub = dict(meta, regions=[r for r in meta["regions"] if r["partfield_id"] in ids],
                       selection=dict(regions=[r for r in meta["selection"]["regions"] if r["partfield_id"] in ids]))
            try:
                prediction = validate(raw, sub, packet, checksum, cfg, diagnostic)
                for row in prediction["regions"]:
                    if row["status"] == "named" and row["label"] not in LABELS:
                        raise ValueError("Label outside restricted vocabulary")
                    if row["status"] not in ("named", "ambiguous"):
                        raise ValueError("Invalid semantic status")
            except (ValueError, KeyError, TypeError, AttributeError) as exc:
                diagnostic["error"] = str(exc)
            record = dict(ids=ids, attempt=attempt.name, session=session.name,
                          seconds=time.monotonic()-began, **diagnostic, **stats)
            write_new(attempt / "query.json", record)
            done.hardlink_to(attempt / "query.json")
        result = json.loads(done.read_text(encoding="utf-8"))
        results.append(key)
        if "error" in result:
            errors.append(key)
        else:
            rows.extend(json.loads((dest / result["attempt"] / "raw.txt").read_text(encoding="utf-8"))["regions"])
    if not errors:
        ordered = sorted(rows, key=lambda row: row["partfield_id"])
        validated = validate(json.dumps(dict(regions=ordered)), meta, packet, checksum, cfg, {})
        validated["prompt_version"] = version
        complete = dest / "validated.json"
        if complete.exists():
            if json.loads(complete.read_text(encoding="utf-8")) != validated:
                raise ValueError("Incomplete run differs from recovered predictions")
        else:
            write_new(complete, validated)
    tmp = Path(mkdtemp(prefix="receipt-", dir=dest)) / "mesh.json"
    write_new(tmp, dict(queries=results, errors=errors, geometric_exclusions=excluded))
    (dest / "mesh.json").hardlink_to(tmp)


def main(args):
    cfg = json.loads(args.config.read_text(encoding="utf-8"))
    index = json.loads((args.inputs / "index.json").read_text(encoding="utf-8"))
    files = [PROMPTS / "prompt.txt", PROMPTS / (args.mode.lower()+".txt")]
    prompt = "\n".join(f.read_text(encoding="utf-8") for f in files)
    version = "restricted-v1/" + args.mode + "/" + "/".join(digest(f) for f in files)
    signature = dict(config=cfg, packets=index, mode=args.mode, prompt_version=version,
                     runner=digest(Path(__file__)), backend=digest(Path(__file__).with_name("vlm_inference.py")))
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        manifest = args.output / "run.json"
        if not manifest.exists():
            write_new(manifest, signature)
        if json.loads(manifest.read_text(encoding="utf-8")) != signature:
            raise ValueError("Resume inputs differ")
        pending = [n for n in sorted(index) if not (args.output/n/"mesh.json").exists()]
        if not pending:
            return
        start = time.monotonic()
        model = HuggingFaceVLM(cfg)
        session = Path(mkdtemp(prefix="session-", dir=args.output))
        write_new(session/"runtime.json", dict(**model.info, load_seconds=time.monotonic()-start,
                                               slurm_job=os.environ["SLURM_JOB_ID"]))
        for name in pending:
            annotate_mesh(model, args.inputs/name, args.output/name, args.mode, index[name],
                          cfg, prompt, version, session)
        write_new(session/"elapsed.json", dict(seconds=time.monotonic()-start))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("config","inputs","output"):
        parser.add_argument("--"+key, required=True, type=Path)
    parser.add_argument("--mode", choices=["B","C"], required=True)
    main(parser.parse_args())
