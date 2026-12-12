"""Stage only the ten frozen, label-blind packets for local inference."""
import argparse
import json
import shutil
from pathlib import Path

from export_annotation import digest


def read_packet(directory, expected):
    packet_path = directory / "packet.json"
    if digest(packet_path) != expected:
        raise ValueError(f"Packet checksum mismatch: {directory}")
    packet = json.loads(packet_path.read_text())
    if set(packet["hashes"]) != {*packet["images"], "prompt.txt"}:
        raise ValueError("Incomplete checksum inventory")
    for name, checksum in packet["hashes"].items():
        if Path(name).name != name or digest(directory / name) != checksum:
            raise ValueError(f"Input mismatch: {name}")
    metadata = directory / "metadata.json"
    if digest(metadata) != packet["metadata_sha256"]:
        raise ValueError("Metadata checksum mismatch")
    return packet, json.loads(metadata.read_text())


def stage(root, dest):
    frozen = root / "research-results/semantic-overlap/k8-pilot/packets"
    local = root / "results/semantic_overlap"
    dest.mkdir(parents=True, exist_ok=False)
    index = {}
    for receipt in sorted(frozen.glob("*/packet.json")):
        name = receipt.parent.name
        work = local / "pilot/local" / name
        packet, render = work / "packet", work / "render"
        if name == "cuts_0_cow_02":
            packet, render = local / "cow_packet", local / "cow_k8_verified"
        output = dest / name
        output.mkdir()
        for filename in ["packet.json", *json.loads(receipt.read_text())["hashes"]]:
            shutil.copyfile(packet / filename, output / filename)
        shutil.copyfile(render / "metadata.json", output / "metadata.json")
        index[name] = digest(receipt)
        read_packet(output, index[name])
    if len(index) != 10:
        raise ValueError("Expected ten frozen packets")
    (dest / "index.json").write_text(json.dumps(index, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dest", type=Path)
    stage(Path(__file__).resolve().parents[2], parser.parse_args().dest)
