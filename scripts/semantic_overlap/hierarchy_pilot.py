"""Audit four native PartField cuts with identical cameras and frozen K=8 references."""
import argparse
import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image,ImageDraw
import trimesh

from render_multiview import render


def analyze(pilot,out):
    out.mkdir(parents=True,exist_ok=True)
    stats=[]
    for base in sorted((pilot/"bundles").iterdir()):
        name=base.name
        cow=name=="cuts_0_cow_02"
        original_render=pilot.parent/"cow_k8_verified" if cow else pilot/"local"/name/"render"
        meta=json.loads((original_render/"metadata.json").read_text())
        selected=meta["selection"]["views"]
        levels={}
        for k in (4,6,8,12):
            filename=f"{name}_0_{k:02d}.npy"
            if cow:
                path=out.parent/"cow"/filename
            else:
                path,=(out.parent/"remote/partfield/hierarchies"/name).glob("*/cluster_out/"+filename)
            levels[k]=path
        labels={k:np.load(f) for k,f in levels.items()}
        np.testing.assert_array_equal(labels[8],np.load(base/"faces.npy"))
        mesh=trimesh.load(base/"mesh.ply",process=False)
        review=json.loads((pilot/"reviews"/(name+".json")).read_text())
        names={r["partfield_id"]:r["label"] or "" for r in review["regions"]}
        sem=np.array([names[i] for i in labels[8]])
        sheet=Image.new("RGB",(4*240,3*265),"white")
        draw=ImageDraw.Draw(sheet)
        for col,k in enumerate(levels):
            lab=labels[k]
            assert lab.shape==(len(mesh.faces),) and len(np.unique(lab))==k
            if col:
                parent=labels[list(levels)[col-1]]
                assert all(len(np.unique(parent[lab==r]))==1 for r in np.unique(lab))
            with TemporaryDirectory() as tmp:
                folder=original_render if k==8 else Path(tmp)/"render"
                if k!=8:
                    render(base/"mesh.ply",levels[k],folder)
                counts=np.load(folder/"visibility_counts.npy")
                frac=counts/counts.sum(axis=0)
                usable=(frac>=0.05)&(counts>=256)
                for idx,r in enumerate(np.unique(lab)):
                    subset=lab==r
                    labelled=sem[subset]
                    areas=mesh.area_faces[subset]
                    unique=sorted(set(labelled)-{""})
                    stats.append(dict(name=name,k=k,region=int(r),faces=int(subset.sum()),
                            area_fraction=float(areas.sum()/mesh.area),qualifies_any=bool(usable[idx].any()),
                            qualifies_frozen=bool(usable[idx,selected].any()),max_foreground_fraction=float(frac[idx].max()),
                            inherited_named_area=float(areas[labelled!=""].sum()/areas.sum()),
                            distinct_k8_names=len(unique),k8_names="|".join(unique)))
                for row,v in enumerate(selected):
                    im=Image.open(folder/"rgb"/f"view_{v:02d}.png")
                    im.thumbnail((240,240))
                    sheet.paste(im,(col*240,row*265+22))
                    draw.text((col*240+5,row*265+3),f"K={k}    view {v}",fill="black")
        sheet.save(out/(name+".png"))
    with (out/"region_stats.csv").open("w") as f:
        writer=csv.DictWriter(f,fieldnames=stats[0]);writer.writeheader();writer.writerows(stats)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("pilot",type=Path);p.add_argument("out",type=Path)
    a=p.parse_args()
    analyze(a.pilot,a.out)
