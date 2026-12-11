"""Write a new compact ZIP of a completed render, packet and review without deleting inputs."""
import argparse
import json
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED

from export_annotation import digest


def retain(render, packet, review, dest):
    meta = render/"metadata.json"
    manifest = json.loads(meta.read_text())
    evidence = json.loads((packet/"packet.json").read_text())
    annotation = json.loads(review.read_text())
    if not (digest(meta) == evidence["metadata_sha256"] == annotation["metadata_sha256"]
            and digest(packet/"packet.json")==annotation["packet_sha256"]):
        raise ValueError("Review and packet must refer to the same render")
    names = {"metadata.json","visibility_counts.npy","visibility_fractions.npy","selected_views.png"}
    for view in manifest["selection"]["views"]:
        names.update(f"{directory}/view_{view:02d}.png" for directory in ("rgb","region_ids"))
    for region in manifest["selection"]["regions"]:
        names.update(image["path"] for image in region["images"])
    files = {f"render/{name}":render/name for name in sorted(names)}
    for name,checksum in evidence["hashes"].items():
        if digest(packet/name) != checksum:
            raise ValueError(f"{name}: packet changed")
        files["packet/"+name] = packet/name
    files.update({"packet/packet.json":packet/"packet.json","review.json":review})
    with ZipFile(dest,"x",compression=ZIP_DEFLATED) as archive:
        for target,path in files.items():
            archive.write(path,target)
    with ZipFile(dest) as archive:
        if archive.testzip() is not None:
            raise ValueError(f"{dest}: CRC check failed")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for key in ("render","packet","review","out"):
        p.add_argument("--"+key,required=True,type=Path)
    a=p.parse_args()
    retain(a.render,a.packet,a.review,a.out)
