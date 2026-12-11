"""One disposable CUDA optimizer step on an actual, annotated, directional train pair."""
import argparse
import hashlib
import json
from pathlib import Path
import tempfile
import time
from unittest.mock import patch

import torch
import yaml

from datasets.semantic_partialsmal_dataset import SemanticPartialSMALDataset
from losses.groupwise_rnc import groupwise_rnc_loss
from models.semantic_overlap_model import overlap_target
from networks.semantic_overlap_network import SemanticOverlapNet
from utils.collate_utils import custom_collate_fn
from utils.geometry_util import hash_arrays
from utils.shape_util import read_shape
from utils.tensor_util import to_device


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run(args):
    opts = yaml.safe_load(args.config.read_text())
    opts_ds = dict(opts["datasets"]["train_dataset"])
    for key in ("type","name","data_root","annotations_root"):
        del opts_ds[key]
    manifest = json.loads(args.manifest.read_text())
    pair = next(p for p in manifest["directions"] if p["map"] == args.map and p["map"] in manifest["selected_maps"])
    a,b = pair["source"],pair["target"]
    assert a != b and args.train.name == "train"
    start = time.monotonic()
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        for folder in ("maps","shapes","dino","diffusion"):
            (root/folder).mkdir()
        for d in manifest["directions"]:
            if {d["source"],d["target"]} == {a,b}:
                path = args.train/"maps"/d["map"]
                assert digest(path) == d["sha256"]
                (root/"maps"/path.name).symlink_to(path.resolve())
        for name in (a,b):
            off = args.train/"shapes"/(name+".off")
            assert digest(off) == manifest["meshes"][name]["off_sha256"]
            (root/"shapes"/off.name).symlink_to(off.resolve())
            vertices, faces = read_shape(str(off))
            key = hash_arrays((vertices.astype("float32"),faces.astype("int64")))
            for folder in ("dino","diffusion"):
                caches = sorted((args.train/folder).glob(f"{key}_*.npz"))
                if not caches:
                    raise FileNotFoundError(f"{name}: no precomputed {folder} cache")
                for cache in caches:
                    (root/folder/cache.name).symlink_to(cache.resolve())
        dataset = SemanticPartialSMALDataset(str(root),args.annotations,**opts_ds)
        files = [Path(p).name for p in dataset.partial_corr_files]
        with patch("utils.geometry_util.compute_operators", side_effect=RuntimeError("operator cache miss")), \
             patch("utils.dino_util.compute_shape_dino_features", side_effect=RuntimeError("DINO cache miss")):
            pair_data = dataset[files.index(args.map)]
    torch.manual_seed(opts["manual_seed"])
    torch.cuda.reset_peak_memory_stats()
    net_cfg = dict(opts["networks"]["semantic_overlap_net"])
    net_cfg.pop("type")
    net = SemanticOverlapNet(**net_cfg).cuda().train()
    optim_cfg = dict(opts["train"]["optims"]["semantic_overlap_net"])
    assert optim_cfg.pop("type") == "AdamW"
    optimizer = torch.optim.AdamW(net.parameters(), **optim_cfg)
    data = to_device(custom_collate_fn([pair_data]), "cuda")
    x,y = data["first"], data["second"]
    torch.cuda.synchronize()
    step_start = time.monotonic()
    fx,fy,lx,ly = net(x,y)
    for s,f,l in ((x,fx,lx),(y,fy,ly)):
        n = s["verts"].shape[1]
        assert s["dino"].shape == (1,n,768) and s["region_ids"].shape == l.shape == (1,n)
        assert f.shape == (1,n,128) and s["text_embeddings"].shape[-1] == 512
        assert s["operators"]["evecs"].shape == (1,n,128)
    bce = sum(torch.nn.functional.binary_cross_entropy_with_logits(l,overlap_target(s,l))
              for s,l in ((x,lx),(y,ly))) / 2
    rnc = groupwise_rnc_loss(fx[0],fy[0],x["region_ids"][0],y["region_ids"][0],
                             x["text_embeddings"][0],y["text_embeddings"][0],**opts["train"]["rnc_options"])
    gradients = torch.autograd.grad(rnc,tuple(net.feature_extractor.parameters()), retain_graph=True,allow_unused=True)
    norm = torch.stack([g.norm() for g in gradients if g is not None]).norm()
    assert norm.isfinite() and norm > 0
    loss = bce + opts["train"]["rnc_weight"] * rnc
    assert loss.isfinite() and bce.isfinite() and rnc.isfinite()
    first = next(net.feature_extractor.parameters())
    initial = first.detach().clone()
    loss.backward()
    assert all(p.grad.isfinite().all() for p in net.parameters() if p.grad is not None)
    optimizer.step()
    assert not torch.equal(first,initial)
    torch.cuda.synchronize()
    elapsed = time.monotonic()-step_start
    net.eval()
    with torch.no_grad():
        clean = [{k:v for k,v in s.items() if k not in ("text_embeddings","region_ids","partiality_mask","corr")} for s in (x,y)]
        _,_,px,py = net(*clean)
        assert px.shape == lx.shape and py.shape == ly.shape and px.isfinite().all() and py.isfinite().all()
    torch.cuda.synchronize()
    report = dict(map=args.map, shapes=[s["name"][0] for s in (x,y)], vertices=[lx.numel(),ly.numel()],
                  bce=bce.item(),rnc=rnc.item(),combined=loss.item(),rnc_extractor_grad_norm=norm.item(),
                  gpu=torch.cuda.get_device_name(),torch=str(torch.__version__),peak_allocated_mib=torch.cuda.max_memory_allocated()/2**20,
                  measured_step_seconds=elapsed,total_seconds=time.monotonic()-start,inference_without_annotations=True)
    print(json.dumps(report,indent=2))
    with args.out.open("x") as f:
        json.dump(report,f,indent=2)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for key in ("train","manifest","annotations","out","config"):
        p.add_argument("--"+key,type=Path,required=True)
    p.add_argument("--map",required=True)
    run(p.parse_args())
