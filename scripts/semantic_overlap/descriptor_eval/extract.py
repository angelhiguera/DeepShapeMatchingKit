"""Export four frozen vertex fields and paired overlap logits on the validation split."""
import argparse
import hashlib
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
import yaml

from datasets.anatomical_partialsmal_dataset import AnatomicalPartialSMALDataset
from networks.echo_match_network import Echo_Match_Net
from networks.semantic_overlap_network import SemanticOverlapNet
from utils.collate_utils import custom_collate_fn
from utils.tensor_util import to_device

MANIFEST = Path("research-results/semantic-overlap/anatomical-expansion-v1/vertices/validation.json")
BASE = Path("research-results/semantic-overlap/anatomical-expanded-15200")


@torch.inference_mode()
def extract(train, weights, echo_path, out, device):
    out.mkdir(parents=True, exist_ok=True)
    if any(out.iterdir()):
        raise FileExistsError(f"Expected an empty field directory: {out}")
    cfg = yaml.safe_load(Path("options/echo_match/test/echo_match_psmal_dino.yaml").read_text())
    echo_cfg = dict(cfg["networks"]["echo_match_net"])
    echo_cfg.pop("type")
    echo = Echo_Match_Net(**echo_cfg)
    models = {"EchoMatch": echo, "E2": SemanticOverlapNet(), "E3": SemanticOverlapNet()}
    hashes = {}
    for family, model in models.items():
        path = echo_path if family == "EchoMatch" else weights / family / "step-15200.pth"
        hashes[family] = hashlib.sha256(path.read_bytes()).hexdigest()
        if family != "EchoMatch":
            assert hashes[family] == json.loads((BASE / family / "checkpoint-hashes.json").read_text())[path.name]
        checkpoint = torch.load(path, map_location="cpu")
        key = "echo_match_net" if family == "EchoMatch" else "semantic_overlap_net"
        model.load_state_dict(checkpoint["networks"][key], strict=True)
        model.to(device).eval()
    dataset = AnatomicalPartialSMALDataset(data_root=str(train), subset_manifest=MANIFEST, load_anatomy=False,
                 return_evecs=True, return_corr=True, return_dino=True, return_faces=True, num_evecs=50)
    manifest = json.loads(MANIFEST.read_text())
    with patch("utils.geometry_util.compute_operators", side_effect=RuntimeError("operator cache miss")), \
         patch("utils.dino_util.compute_shape_dino_features", side_effect=RuntimeError("DINO cache miss")):
        for i, pair in enumerate(manifest["pairs"]):
            batch = custom_collate_fn([dataset[i]])
            x, y = batch["first"], batch["second"]
            assert pair["sample_map"] == f'{y["name"][0]}_{x["name"][0]}.vts'
            raw = np.loadtxt(train / "maps" / pair["sample_map"], dtype=int)
            assert np.array_equal(np.flatnonzero(raw >= 0), y["corr"][0].numpy())
            assert np.array_equal(raw[raw >= 0], x["corr"][0].numpy())
            shapes = [to_device({k:v for k,v in s.items() if k not in ("corr","partiality_mask")}, device) for s in (x,y)]
            fields = [{"DINO":s["dino"][0], "EchoMatch":echo.feature_extractor(data=s)[0]} for s in shapes]
            for arm in ("E2","E3"):
                fx, fy, lx, ly = models[arm](*shapes)
                for data, desc, logits in zip(fields, (fx,fy), (lx,ly)):
                    data[arm] = desc[0]
                    data[arm+"_logits"] = logits.flatten()
            for s, data in zip(shapes, fields):
                dest = out / (s["name"][0] + ".npz")
                assert not dest.exists()
                np.savez(dest, **{k:v.cpu().numpy() for k,v in data.items()})
    (out / "hashes.json").write_text(json.dumps(hashes, indent=2)+"\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("train", "weights", "echo", "out"):
        p.add_argument("--"+name, type=Path, required=True)
    p.add_argument("--device", default="cuda")
    a = p.parse_args()
    extract(a.train,a.weights,a.echo,a.out,a.device)
