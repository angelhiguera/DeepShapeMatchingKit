"""Measure DINO and frozen BCE descriptors on the same pilot maps as PartField."""
import argparse
import csv
import json
from pathlib import Path
import tempfile
from unittest.mock import patch

import numpy as np
import torch
import trimesh

from feature_fields import exact_shared_vertices, measure, normalize
from export_annotation import digest
from networks.semantic_overlap_network import SemanticOverlapNet
from utils.collate_utils import custom_collate_fn
from utils.geometry_util import hash_arrays
from utils.shape_dataset_util import get_shape_operators_and_data
from utils.shape_util import read_shape
from utils.tensor_util import to_device


@torch.inference_mode()
def run(args):
    cfg=json.loads(args.manifest.read_text())
    net=SemanticOverlapNet().cuda().eval()
    state=torch.load(args.checkpoint,map_location="cpu")["networks"]["semantic_overlap_net"]
    net.load_state_dict({k.removeprefix("module."):v for k,v in state.items()})
    names=cfg["selected"]
    if args.repeated_cut:
        names=[n for n in names if any(m!=n and m.split("_")[2:]==n.split("_")[2:] for m in names)]
    representations={"dino":{},"bce":{}}
    with tempfile.TemporaryDirectory() as tmp:
        root=Path(tmp)
        for folder in ("diffusion","dino"):
            (root/folder).mkdir()
        for name in names:
            off=args.train/"shapes"/(name+".off")
            assert digest(off)==cfg["meshes"][name]["off_sha256"]
            v,f=read_shape(str(off))
            verts=torch.from_numpy(v).float()
            faces=torch.from_numpy(f).long()
            key=hash_arrays((verts.numpy(),faces.numpy()))
            for folder in ("dino","diffusion"):
                paths=list((args.train/folder).glob(f"{key}_*.npz"))
                if not paths:
                    raise FileNotFoundError(f"{name}: {folder} cache missing")
                for path in paths:
                    (root/folder/path.name).symlink_to(path.resolve())
            with patch("utils.geometry_util.compute_operators",side_effect=RuntimeError("operator cache miss")), \
                 patch("utils.dino_util.compute_shape_dino_features",side_effect=RuntimeError("DINO cache miss")):
                shape=get_shape_operators_and_data(dict(verts=verts,faces=faces),str(root),
                          dict(return_dino=True,return_evecs=True,num_evecs=50))
            bce=net.feature_extractor(data=to_device(custom_collate_fn([shape]),"cuda"))[0].cpu().numpy()
            mesh=trimesh.Trimesh(vertices=v,faces=f,process=False)
            with np.load(args.annotations/(name+".npz")) as z:
                prov=json.loads(z["provenance"].item())
                assert prov["off_sha256"]==digest(off)
                labels={r["partfield_id"]:r["label"] for r in prov["annotation"]["regions"]}
                semantic=np.array([labels.get(int(i)) or "" for i in z["vertex_partfield_ids"]])
            for rep,features in [("dino",shape["dino"].numpy()),("bce",bce)]:
                representations[rep][name]=(mesh,normalize(features),semantic)
    for rep,data in representations.items():
        rows=[]
        if args.repeated_cut:
            for a in names:
                for b in names:
                    if a==b or a.split("_")[2:]!=b.split("_")[2:]:
                        continue
                    mapping=exact_shared_vertices(data[a][0],data[b][0])
                    rows.append(dict(source=a,target=b,**measure(data[a],data[b],mapping,np.random.default_rng(1234))))
            with (args.out/(rep+"_same_identity.json")).open("x") as f:
                json.dump(rows,f,indent=2)
            continue
        for d in cfg["directions"]:
            if d["map"] not in cfg["selected_maps"]:
                continue
            path=args.train/"maps"/d["map"]
            assert digest(path)==d["sha256"]
            a,b=d["source"],d["target"]
            rows.append(dict(source=a,target=b,**measure(data[a],data[b],np.loadtxt(path,dtype=int),np.random.default_rng(1234))))
        with (args.out/(rep+"_pairs.csv")).open("x") as f:
            writer=csv.DictWriter(f,fieldnames=rows[0]);writer.writeheader();writer.writerows(rows)
    print("BCE checkpoint",digest(args.checkpoint),"torch",torch.__version__,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for key in ("manifest","train","annotations","out","checkpoint"):
        p.add_argument("--"+key,type=Path,required=True)
    p.add_argument("--repeated-cut",action="store_true")
    run(p.parse_args())
