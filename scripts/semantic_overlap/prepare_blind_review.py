"""Package fresh train-only K=8 renders for blinded review and subsequent scoring."""
import argparse
import json
import shutil
from pathlib import Path

import numpy as np
import trimesh

from annotate_regions import write_new
from export_annotation import digest, verify_order, vertex_regions
from vlm_packets import read_packet


def prepare(manifest, local, bundles, dest):
    inventory = json.loads(manifest.read_text())
    dest.mkdir(parents=True, exist_ok=False)
    inputs, weights = dest / "inputs", dest / "weights"
    inputs.mkdir()
    weights.mkdir()
    index, template = {}, {}
    sheets = ["# Blinded coarse anatomical review", "",
              "Choose head, neck, torso, hindquarters, foreleg, hind leg, tail or leg.",
              "Use ambiguous when structures are incompatible or context is insufficient.",
              "For named rows cite one or more original camera IDs, including a qualified view.",
              "The excluded rows are assigned from rendering metadata. Keep all original IDs.", ""]
    for name in inventory["selected"]:
        source = local / name
        bundle = bundles / name
        off = bundle / (name+".off")
        pkt = json.loads((source/"packet/packet.json").read_text())
        folder = inputs/name
        folder.mkdir()
        for filename in ["packet.json", *pkt["hashes"]]:
            shutil.copyfile(source/"packet"/filename, folder/filename)
        shutil.copyfile(source/"render/metadata.json", folder/"metadata.json")
        index[name] = digest(folder/"packet.json")
        _, meta = read_packet(folder, index[name])
        if (digest(off), digest(bundle/"mesh.ply"), digest(bundle/"faces.npy")) != (
                inventory["meshes"][name]["off_sha256"],meta["mesh_sha256"],meta["labels_sha256"]):
            raise ValueError(f"{name}: mesh inputs differ")
        original = trimesh.load(off, process=False)
        verify_order(original, trimesh.load(bundle/"mesh.ply", process=False))
        keys, winners = vertex_regions(original, np.load(bundle/"faces.npy", allow_pickle=False))
        vertex_ids = np.full_like(winners,-1)
        assigned = winners >= 0
        vertex_ids[assigned] = keys[winners[assigned]]
        archive = weights / (name+".npz")
        np.savez_compressed(archive, vertex_partfield_ids=vertex_ids)
        regions=[]
        sheets.extend([f"## {name}", "", f"[Global views](inputs/{name}/global.png)", ""])
        for region in meta["selection"]["regions"]:
            rid = region["partfield_id"]
            eligible = [im["view"] for im in region["images"] if im["qualified"]]
            status = "awaiting_review" if eligible else "insufficient_visibility"
            regions.append(dict(partfield_id=rid,status=status,label=None,views=[]))
            sheets.append(f"- [{rid}](inputs/{name}/region_{rid}.png) · {status} · qualified cameras {eligible}"
                          if region["images"] else f"- {rid} · {status} · no highlight")
        sheets.append("")
        template[name] = dict(vertex_archive_sha256=digest(archive), review=dict(
            packet_sha256=index[name], metadata_sha256=pkt["metadata_sha256"], regions=regions))
    write_new(inputs/"index.json", index)
    write_new(dest/"review-template.json", template)
    (dest/"review.md").write_text("\n".join(sheets)+"\n")


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for key in ("manifest","local","bundles","dest"):
        p.add_argument("--"+key, type=Path, required=True)
    a=p.parse_args()
    prepare(a.manifest,a.local,a.bundles,a.dest)
