"""Diagnostic partial rank correlation controlling for both surfaces' edge distances."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
from scipy.sparse.csgraph import dijkstra
from scipy.stats import rankdata

from feature_fields import graph, load_shape
from export_annotation import digest


def control(source, target, mapping):
    sm,x,_=source
    tm,y,_=target
    eligible=np.flatnonzero(mapping>=0)
    eligible=eligible[(np.linalg.norm(x[eligible],axis=1)>0)&(np.linalg.norm(y[mapping[eligible]],axis=1)>0)]
    rows=np.random.default_rng(1234).choice(eligible,min(len(eligible),256),replace=False)
    cols=mapping[rows]
    upper=np.triu_indices(len(rows),1)
    sx=(x[rows]@x[rows].T)[upper]
    sy=(y[cols]@y[cols].T)[upper]
    dx=dijkstra(graph(sm),indices=rows,directed=False)[:,rows][upper]
    dy=dijkstra(graph(tm),indices=cols,directed=False)[:,cols][upper]
    valid=np.isfinite(dx)&np.isfinite(dy)
    sx,sy,dx,dy=[rankdata(v[valid]) for v in (sx,sy,dx,dy)]
    design=np.column_stack([np.ones(len(dx)),dx,dy])
    sim=np.column_stack([sx,sy])
    residual=sim-design@np.linalg.lstsq(design,sim,rcond=None)[0]
    return dict(vertex_pairs=int(valid.sum()),gram_spearman=float(np.corrcoef(sx,sy)[0,1]),
                distance_spearman=float(np.corrcoef(dx,dy)[0,1]),
                partial_rank_correlation=float(np.corrcoef(residual.T)[0,1]))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for key in ("manifest","pilot","train","out"):
        p.add_argument("--"+key,type=Path,required=True)
    args=p.parse_args()
    m=json.loads(args.manifest.read_text())
    data={n:load_shape(args.pilot,n,"partfield",None) for n in m["selected"]}
    rows=[]
    for d in m["directions"]:
        if d["map"] in m["selected_maps"]:
            path=args.train/"maps"/d["map"]
            assert digest(path)==d["sha256"]
            rows.append(dict(map=d["map"],**control(data[d["source"]],data[d["target"]],np.loadtxt(path,dtype=int))))
    with args.out.open("w") as f:
        writer=csv.DictWriter(f,fieldnames=rows[0]);writer.writeheader();writer.writerows(rows)
