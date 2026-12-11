"""PartialSMAL training-pair retrieval, sampled relational diagnostics and query fields."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
import trimesh
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra
from scipy.stats import spearmanr
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import PolyCollection

from export_annotation import digest, verify_order


def normalize(v):
    v=np.asarray(v,dtype=np.float32)
    if not np.isfinite(v).all():
        raise ValueError("Nonfinite descriptors")
    return v / np.maximum(np.linalg.norm(v,axis=1,keepdims=True),1e-12)


def load_shape(pilot, name, representation, feature_dir):
    base=pilot/"bundles"/name
    off=base/(name+".off")
    m=trimesh.load(off,process=False)
    ply=trimesh.load(base/"mesh.ply",process=False)
    verify_order(m,ply)
    with np.load(pilot/"annotations"/(name+".npz")) as z:
        info=json.loads(z["provenance"].item())
        if digest(off)!=info["off_sha256"] or digest(base/"mesh.ply")!=info["render"]["mesh_sha256"]:
            raise ValueError("Geometry provenance changed")
        ids=z["region_ids"]
        names={r["partfield_id"]:r["label"] for r in info["annotation"]["regions"]}
        sem=np.array([names.get(int(i)) or "" for i in z["vertex_partfield_ids"]])
        if representation=="regional_text":
            features=z["text_embeddings"][np.maximum(ids,0)]
            features[ids<0]=0
        elif representation=="partfield":
            folder=pilot/"diagnostics"
            directory=folder/"cow" if name=="cuts_0_cow_02" else folder/"remote/partfield/features"
            if digest(directory/f"input_{name}_0.ply")!=digest(base/"mesh.ply"):
                raise ValueError("Processed mesh from the feature run differs from the verified PLY")
            source=np.load(directory/f"part_feat_{name}_0_batch.npy")
            if source.shape!=(len(m.faces),448):
                raise ValueError("Expected 448 values per original face")
            features=np.zeros((len(m.vertices),448))
            weighted=source*m.area_faces[:,None]
            for corn in m.faces.T:
                np.add.at(features,corn,weighted)
            # L2 normalization cancels the positive sum of incident areas.
        else:
            with np.load(feature_dir/(name+".npz")) as f:
                if f["off_sha256"].item()!=digest(off):
                    raise ValueError("Vertex descriptor source differs from OFF")
                features=f[representation]
            if features.shape!=(len(m.vertices),{"dino":768,"bce":128}[representation]):
                raise ValueError("Unexpected vertex feature dimensions")
    return m,normalize(features),sem


def graph(mesh):
    edges=mesh.edges_unique
    lengths=mesh.edges_unique_length
    a,b=edges.T
    return coo_matrix((np.tile(lengths,2),(np.r_[a,b],np.r_[b,a])),shape=(len(mesh.vertices),)*2).tocsr()


def measure(source,target,mapping,rng,limit=256):
    sm,x,snames=source
    tm,y,tnames=target
    rows=np.flatnonzero(mapping>=0)
    rows=rows[(np.linalg.norm(x[rows],axis=1)>0)&(np.linalg.norm(y[mapping[rows]],axis=1)>0)]
    rows=rng.choice(rows,min(limit,len(rows)),replace=False)
    gt=mapping[rows]
    scores=x[rows]@y.T
    valid=np.linalg.norm(y,axis=1)>0
    scores[:,~valid]=-np.inf
    pred=scores.argmax(axis=1)
    true=scores[np.arange(len(rows)),gt]
    negatives=[]
    hard=[]
    for i,correct in enumerate(gt):
        eligible=valid & (np.arange(len(valid))!=correct)
        negatives.append(scores[i,rng.choice(np.flatnonzero(eligible))])
        same=eligible & (tnames==tnames[correct]) & (tnames[correct]!="")
        if same.any():
            hard.append(float(scores[i,same].max()))
    upper=np.triu_indices(len(rows),1)
    a=(x[rows]@x[rows].T)[upper]
    b=(y[gt]@y[gt].T)[upper]
    def corr(mask):
        if mask.sum()<3 or np.ptp(a[mask])<1e-5 or np.ptp(b[mask])<1e-5:
            return None
        return float(spearmanr(a[mask],b[mask]).statistic)
    i,j=upper
    # Compare like strata on both shapes; exclude unknown names from strata.
    named=(snames[rows]!="") & (tnames[gt]!="")
    within_src=snames[rows[i]]==snames[rows[j]]
    within_tgt=tnames[gt[i]]==tnames[gt[j]]
    pairs=named[i]&named[j]
    dist=dijkstra(graph(tm),indices=gt,directed=False)[np.arange(len(gt)),pred]
    finite=np.isfinite(dist)
    region=tnames[gt]!=""
    limb=np.isin(tnames[gt],["foreleg","hind leg"])
    swapped=((tnames[gt]=="foreleg")&(tnames[pred]=="hind leg"))|((tnames[gt]=="hind leg")&(tnames[pred]=="foreleg"))
    return dict(n=len(gt),overlap=int((mapping>=0).sum()),corresponding_cosine=float(true.mean()),
                random_negative_cosine=float(np.mean(negatives)),hard_same_region_max=float(np.mean(hard)) if hard else None,
                exact_nn=float(np.mean(pred==gt)),mean_edge_geodesic_over_sqrt_area=float(dist[finite].mean()/np.sqrt(tm.area)) if finite.any() else None,
                disconnected_nn=int((~finite).sum()),target_named=int(region.sum()),
                same_target_name=float(np.mean(tnames[pred][region]==tnames[gt][region])) if region.any() else None,
                explicit_limb_swaps=int(swapped.sum()),explicit_limb_gt=int(limb.sum()),
                gram_pearson=float(np.corrcoef(a,b)[0,1]),gram_spearman=corr(np.ones(len(a),bool)),
                gram_within=corr(pairs&within_src&within_tgt),gram_between=corr(pairs&~within_src&~within_tgt))


def surface(ax,m,values,markers,meta,view):
    camera=meta["views"][view]
    direction=np.subtract(camera["position"],camera["focal_point"])
    direction/=np.linalg.norm(direction)
    basis=np.stack([np.cross(camera["up"],direction),camera["up"],direction])
    coords=m.vertices @ basis.T
    faces=m.faces
    order=np.argsort(coords[faces,2].mean(1))
    artists=PolyCollection(coords[faces[order],:2],linewidth=0,edgecolors="none",antialiased=False)
    artists.set_facecolor(plt.get_cmap("viridis")(plt.Normalize(-1,1)(values[faces].mean(1)[order])))
    ax.add_collection(artists)
    for vertex,marker,label in markers:
        ax.scatter(*coords[vertex,:2],marker=marker,s=90,facecolors="none",edgecolors={"query":"red","GT":"cyan","NN":"red"}[label],
                   linewidths=1.8,label=f"{label} {vertex}")
    ax.autoscale(); ax.set_aspect("equal"); ax.axis("off")
    if markers:
        ax.legend(loc="lower center",bbox_to_anchor=(0.5,-0.13),ncols=2,frameon=False)


def query_figure(pilot,a,b,source,target,query,mapping,path):
    sm,x,_=source
    tm,y,_=target
    def metadata(name):
        p=(pilot.parent/"cow_k8_verified" if name=="cuts_0_cow_02" else pilot/"local"/name/"render")
        return json.loads((p/"metadata.json").read_text())
    if not 0<=query<len(x) or np.linalg.norm(x[query])==0:
        raise ValueError("Query lacks a valid descriptor")
    u=x@x[query]; v=y@x[query]
    gt=int(mapping[query]); pred=int(np.where(np.linalg.norm(y,axis=1)>0,v,-np.inf).argmax())
    fig,axes=plt.subplots(1,2,figsize=(9,4),layout="constrained")
    for ax,m,values,marks,name in [(axes[0],sm,u,[(query,"o","query")],a),
            (axes[1],tm,v,([(gt,"s","GT")] if gt>=0 else [])+[(pred,"D","NN")],b)]:
        meta=metadata(name)
        surface(ax,m,values,marks,meta,meta["selection"]["views"][0])
        ax.set_title(name)
    fig.colorbar(plt.cm.ScalarMappable(norm=plt.Normalize(-1,1),cmap="viridis"),ax=axes,label="Cosine similarity")
    fig.suptitle("Projected vertex markers"+(" · query outside overlap, GT absent" if gt<0 else ""))
    fig.savefig(path,dpi=150); plt.close(fig)


def example_queries(source, mapping):
    """Use the first available GT query near each labelled patch's spatial center."""
    mesh,features,labels=source
    valid=np.linalg.norm(features,axis=1)>0
    queries={}
    for name in ("head","neck","torso","foreleg","hind leg","tail","outside_overlap"):
        mask=(mapping<0) if name=="outside_overlap" else ((labels==name)&(mapping>=0))
        choices=np.flatnonzero(valid&mask)
        if len(choices):
            pts=mesh.vertices[choices]
            queries[name]=int(choices[np.argmin(np.linalg.norm(pts-pts.mean(axis=0),axis=1))])
    return queries


def exact_shared_vertices(source,target):
    """Match only unique, identical stored positions, for cuts of the same identity."""
    sv=[tuple(v) for v in source.vertices]
    tv=[tuple(v) for v in target.vertices]
    from collections import Counter
    sc,tc=Counter(sv),Counter(tv)
    lookup={v:i for i,v in enumerate(tv) if tc[v]==1}
    return np.array([lookup.get(v,-1) if sc[v]==1 else -1 for v in sv])


def run(args):
    m=json.loads(args.manifest.read_text())
    data={n:load_shape(args.pilot,n,args.representation,args.features) for n in m["selected"]}
    rows=[]
    for d in m["directions"]:
        a,b=d["source"],d["target"]
        if d["map"] not in m["selected_maps"]:
            continue
        path=args.train/"maps"/d["map"]
        if digest(path)!=d["sha256"]:
            raise ValueError(path)
        mapping=np.loadtxt(path,dtype=int)
        row=measure(data[a],data[b],mapping,np.random.default_rng(1234))
        rows.append(dict(source=a,target=b,**row))
        if a==args.source and (not args.target or b==args.target):
            x=data[a][1]
            if args.query is None:
                candidates=np.flatnonzero((mapping>=0)&(np.linalg.norm(x,axis=1)>0))
                q=int(candidates[len(candidates)//2])
            else:
                q=args.query
            queries=example_queries(data[a],mapping) if args.examples else {"query":q}
            for label,vertex in queries.items():
                filename=f"{args.representation}_{a}_{b}_{label}_{vertex}.png".replace(" ","_")
                query_figure(args.pilot,a,b,data[a],data[b],vertex,mapping,args.out/filename)
    if args.same_cut:
        same=[]
        for a in sorted(data):
            for b in sorted(data):
                if a==b or a.split("_")[2:]!=b.split("_")[2:]:
                    continue
                mesh=data[a][0];target=data[b][0]
                mapping=exact_shared_vertices(mesh,target)
                faces=mapping[mesh.faces]
                target_faces={tuple(sorted(f)) for f in target.faces}
                shared=sum(tuple(sorted(f)) in target_faces for f in faces if min(f)>=0)
                if shared==0:
                    continue
                same.append(dict(source=a,target=b,unique_common_positions=int((mapping>=0).sum()),
                            shared_triangles=int(shared),**measure(data[a],data[b],mapping,np.random.default_rng(1234))))
        if same:
            with (args.out/(args.representation+"_same_identity.json")).open("w") as f:
                json.dump(same,f,indent=2)
    with (args.out/(args.representation+"_pairs.csv")).open("w") as f:
        writer=csv.DictWriter(f,fieldnames=rows[0]);writer.writeheader();writer.writerows(rows)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for key in ("manifest","pilot","train","out"):
        p.add_argument("--"+key,type=Path,required=True)
    p.add_argument("--features",type=Path)
    p.add_argument("--representation",choices=["partfield","dino","bce","regional_text"],required=True)
    p.add_argument("--source",default="cuts_0_cow_02");p.add_argument("--target")
    p.add_argument("--examples",action="store_true"); p.add_argument("--same-cut",action="store_true")
    p.add_argument("--query",type=int)
    args=p.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    run(args)
