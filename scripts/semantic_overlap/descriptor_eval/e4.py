"""Fixed-endpoint E2/E3/E4 direct matching and frozen-anchor maps, separately per seed."""
import argparse
import json
from pathlib import Path
from unittest.mock import patch

import matplotlib.pyplot as plt
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize
import numpy as np
import torch

from datasets.anatomical_partialsmal_dataset import AnatomicalPartialSMALDataset
from networks.semantic_overlap_network import SemanticOverlapNet
from scripts.semantic_overlap.descriptor_eval.report_matches import draw_mesh
from scripts.semantic_overlap.descriptor_eval.score import DIRECT, FRACTIONS, MANIFEST, ROOT, TRAIN, WORK, norm, sha, write_csv
from utils.collate_utils import custom_collate_fn
from utils.shape_util import read_shape

OUT = ROOT / "e4-fine-semantic"
CACHE = Path("results/semantic_overlap/e4-descriptors")
SEEDS = (1234,42,2027)
ARMS = ("E2","E3","E4")


def evidence(seed,arm):
    if arm=="E4":
        return OUT/str(seed)
    if seed==1234:
        return ROOT/"anatomical-expanded-15200"/arm
    return ROOT/"anatomical-repeats"/str(seed)/arm


@torch.inference_mode()
def checkpoint_scores(seed, arm, step, folder, cache=None, *, use_dino=False):
    relative=folder.relative_to(ROOT)
    checkpoint=Path("results/semantic_overlap")/relative/f"step-{step}.pth"
    assert sha(checkpoint)==json.loads((folder/"checkpoint-hashes.json").read_text())[checkpoint.name]
    net=SemanticOverlapNet(use_dino=use_dino).eval()
    state=torch.load(checkpoint,map_location="cpu",weights_only=True)
    assert state["iter"]==step
    net.load_state_dict(state["networks"]["semantic_overlap_net"])
    dataset=AnatomicalPartialSMALDataset(data_root=str(WORK/"train"),subset_manifest=MANIFEST,load_anatomy=False,
               return_evecs=True, return_corr=True, return_dino=True, return_faces=True,num_evecs=50)
    fields={}
    with patch("utils.geometry_util.compute_operators",side_effect=RuntimeError("operator cache miss")), \
         patch("utils.dino_util.compute_shape_dino_features",side_effect=RuntimeError("DINO cache miss")):
        for i in range(len(dataset)):
            for shape in custom_collate_fn([dataset[i]]).values():
                data={k:v for k,v in shape.items() if k not in ("corr","partiality_mask")}
                fields[shape["name"][0]]=norm(net.feature_extractor(data=data)[0].numpy())
    assert len(fields)==18
    anchors=json.loads((DIRECT/"visual-anchors.json").read_text()) if cache is not None else []
    rows=[]
    for pair in json.loads(MANIFEST.read_text())["pairs"]:
        for d in pair["directions"]:
            source,target=d["source"],d["target"]
            path=TRAIN/"maps"/d["map"]
            assert sha(path)==d["sha256"]
            raw=np.loadtxt(path,dtype=int)
            q=np.flatnonzero(raw>=0); gt=raw[q]
            sim=fields[source][q] @ fields[target].T
            order=np.argsort(-sim,axis=1,kind="stable")
            ranks=(order==gt[:,None]).argmax(axis=1)+1
            n=len(fields[target])
            dist=np.load(WORK/"dist"/(target+".npy"),mmap_mode="r")
            assert dist.shape==(n,n)
            row=dict(seed=seed,arm=arm,pair="|".join(pair["meshes"]),source=source,target=target,queries=len(q),
                     geodesic=float(dist[gt,order[:,0]].mean(dtype=np.float64)),exact=float((ranks==1).mean()))
            row.update({f"recall_{pct}":float((ranks<=(n*pct+99)//100).mean()) for pct in FRACTIONS})
            rows.append(row)
            for anchor in anchors:
                if anchor["source"]==source:
                    loc=int(np.searchsorted(q,anchor["query"]))
                    assert q[loc]==anchor["query"] and gt[loc]==anchor["truth"] and target==anchor["target"]
                    np.savez(cache/f"{seed}-{arm}-{source}.npz",cosine=sim[loc],rank=ranks[loc])
    assert sum(r["queries"] for r in rows)==13594
    return rows


def measure(seed,arm,*,folder=None,out=OUT,cache=CACHE):
    folder = folder if folder is not None else evidence(seed,arm)
    rows = checkpoint_scores(seed, arm, 15200, folder, cache)
    write_csv(out/f"descriptor-{seed}-{arm}.csv",rows)


def heatmap(seed,arms=ARMS,out=OUT,cache_by_arm=None):
    cache_by_arm = cache_by_arm or {arm:CACHE for arm in arms}
    anchors=json.loads((DIRECT/"visual-anchors.json").read_text())
    fig,axes=plt.subplots(len(anchors),len(arms)+1,figsize=(2.5*(len(arms)+1),9))
    for i,anchor in enumerate(anchors):
        source,target=anchor["source"],anchor["target"]
        v,f=read_shape(str(TRAIN/"shapes"/(source+".off")))
        w,g=read_shape(str(TRAIN/"shapes"/(target+".off")))
        ax=axes[i,0]; xy=draw_mesh(ax,v,f)
        ax.scatter(*xy[anchor["query"]],s=60,marker="*",color="orange",edgecolor="black")
        ax.set_title(anchor["structure"],fontsize=10)
        for j,arm in enumerate(arms,1):
            with np.load(cache_by_arm[arm]/f"{seed}-{arm}-{source}.npz") as z:
                ax=axes[i,j];xy=draw_mesh(ax,w,g,z["cosine"])
                for c,width in (("white",3),("black",.9)):
                    ax.scatter(*xy[anchor["truth"]],s=50,facecolor="none",edgecolor=c,linewidth=width)
                ax.set_title(f"{arm}   ·   GT rank {int(z['rank'])}/{len(w)}",fontsize=9)
    fig.subplots_adjust(bottom=.1,top=.95,hspace=.22,wspace=.04)
    bar=fig.colorbar(ScalarMappable(norm=Normalize(-1,1),cmap="viridis"),cax=fig.add_axes([.32,.04,.36,.016]),orientation="horizontal")
    bar.set_label(f"Cosine similarity   ·   seed {seed}")
    fig.savefig(out/f"heatmaps-{seed}.png",dpi=150)
    plt.close(fig)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--arms",nargs="+",choices=ARMS,default=ARMS)
    p.add_argument("--seeds",nargs="+",type=int,choices=SEEDS,default=SEEDS)
    p.add_argument("--heatmaps",action="store_true")
    args=p.parse_args()
    CACHE.mkdir(parents=True,exist_ok=True)
    for seed in args.seeds:
        for arm in args.arms:
            measure(seed,arm)
        if args.heatmaps:
            heatmap(seed)
