"""Generate paired correspondence reports and shared-anchor similarity maps."""
from pathlib import Path
import csv
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import PolyCollection
from matplotlib.colors import Normalize
from matplotlib.cm import ScalarMappable
import numpy as np

from scripts.semantic_overlap.descriptor_eval.score import DIRECT, RESTRICTED, TRAIN, WORK, FAMILIES, FRACTIONS, MANIFEST, norm
from scripts.semantic_overlap.report_expanded_rnc import table
from utils.shape_util import read_shape


def read(folder):
    with (folder/"aggregate.csv").open() as f:
        return {(r["method"],r["percent"]):r for r in csv.DictReader(f)}


def draw_mesh(ax, vertices, faces, values=None):
    xy=vertices[:,[0,1]]*[1,-1]
    pts=vertices[faces]
    normals=np.cross(pts[:,1]-pts[:,0],pts[:,2]-pts[:,0])
    order=np.argsort(pts[:,:,2].mean(axis=1))
    if values is None:
        z=np.abs(normals[:,2])/np.maximum(np.linalg.norm(normals,axis=1),1e-12)
        colors=plt.cm.Greys(.20+.30*z)
    else:
        colors=plt.cm.viridis(Normalize(-1,1)(values[faces].mean(axis=1)))
    ax.add_collection(PolyCollection(xy[faces][order],facecolors=colors[order],linewidths=0,rasterized=True))
    ax.autoscale_view()
    ax.set_aspect("equal")
    ax.axis("off")
    return xy


def heatmaps():
    # Boxes identified on the unlabeled partial silhouettes. Alternate localizing successes and misses.
    boxes=[("cuts_14_lion_05","Head",(.78,1.,.28,.85),True),
           ("cuts_23_cow_03","Distal limb",(0,.38,0,.24),False),
           ("cuts_7_cow_03","Torso",(.22,.64,.27,.85),True),
           ("cuts_13_dog_07","Hindquarters",(.65,.85,.67,.95),False)]
    manifest=json.loads(MANIFEST.read_text())
    directions={d["source"]:d for p in manifest["pairs"] for d in p["directions"]}
    fig,axes=plt.subplots(len(boxes),5,figsize=(13,9))
    receipts=[]
    for row,(source,label,box,success) in enumerate(boxes):
        target=directions[source]["target"]
        v,f=read_shape(str(TRAIN/"shapes"/(source+".off")))
        w,g=read_shape(str(TRAIN/"shapes"/(target+".off")))
        with np.load(WORK/(source+"_"+target+"-ranks.npz")) as ranks:
            q,gt=ranks["queries"],ranks["gt"]
            xy=v[q][:,[0,1]]*[1,-1]
            allxy=v[:,[0,1]]*[1,-1]
            xy=(xy-allxy.min(axis=0))/np.ptp(allxy,axis=0)
            x0,x1,y0,y1=box
            inside=np.flatnonzero((xy[:,0]>=x0)&(xy[:,0]<=x1)&(xy[:,1]>=y0)&(xy[:,1]<=y1))
            assert len(inside), (source,box)
            ranked=inside[np.argsort(ranks["E3"][inside],kind="stable")]
            index=ranked[0] if success else ranked[-1]
            anchor=int(q[index]); truth=int(gt[index])
            rank={fam:int(ranks[fam][index]) for fam in FAMILIES}
        ax=axes[row,0]
        xy=draw_mesh(ax,v,f)
        ax.scatter(*xy[anchor],s=65,marker="*",c="orange",edgecolor="black",linewidth=.75)
        ax.text(.5,-.025,label,transform=ax.transAxes,ha="center",fontsize=10)
        if row==0: ax.set_title("Query vertex")
        receipt=dict(source=source,target=target,structure=label,query=anchor,truth=truth,target_vertices=len(w),ranks=rank)
        receipts.append(receipt)
        with np.load(WORK/"fields"/(source+".npz")) as a,np.load(WORK/"fields"/(target+".npz")) as b:
            for j,fam in enumerate(FAMILIES,1):
                sim=(norm(a[fam][anchor:anchor+1]) @ norm(b[fam]).T)[0]
                ax=axes[row,j]
                xy=draw_mesh(ax,w,g,sim)
                ax.scatter(*xy[truth],s=47,facecolor="none",edgecolor="white",linewidth=2.8)
                ax.scatter(*xy[truth],s=47,facecolor="none",edgecolor="black",linewidth=.8)
                ax.text(.5,-.025,f"GT rank {rank[fam]:,} / {len(w):,}",transform=ax.transAxes,ha="center",fontsize=8)
                if row==0: ax.set_title(fam)
    fig.subplots_adjust(left=.025,right=.985,top=.95,bottom=.11,hspace=.22,wspace=.04)
    cb=fig.colorbar(ScalarMappable(norm=Normalize(-1,1),cmap="viridis"),cax=fig.add_axes([.32,.04,.36,.016]),orientation="horizontal")
    cb.set_label("Cosine similarity   ·   ring marks ground-truth target")
    fig.savefig(DIRECT/"similarity-heatmaps.png",dpi=160)
    plt.close(fig)
    (DIRECT/"visual-anchors.json").write_text(json.dumps(receipts,indent=2)+"\n")


def reports():
    direct,restricted=read(DIRECT),read(RESTRICTED)
    methods=list(FAMILIES)
    fig,ax=plt.subplots(figsize=(6,4))
    for f in methods:
        ax.plot(FRACTIONS,[float(direct[f,str(k)]["retention"])*100 for k in FRACTIONS],marker="o",label=f)
    ax.set_xscale("log");ax.set_xticks(FRACTIONS,labels=[str(k) for k in FRACTIONS])
    ax.set(xlabel="Target vertices retained (%)",ylabel="Ground-truth recall (%)",ylim=(0,102))
    ax.grid(alpha=.22);ax.legend();fig.tight_layout();fig.savefig(DIRECT/"recall.png",dpi=155);plt.close(fig)
    report=["# Do anatomical descriptors localize the matching vertex?",
            "The four frozen descriptor families retrieve from the full target mesh. Direct error uses the first neighbor. Recall measures how often the true target survives a given candidate budget. Values below pool all mapped source queries across both directions of the nine validation pairs.",
            table(["Descriptor","Normalized geodesic error","Exact NN",*[str(k)+"% recall" for k in FRACTIONS]],[
               [f,f'{float(direct[f,"100"]["geodesic_error"]):.5f}',f'{float(direct[f,"100"]["exact_nn"]):.2%}',*[f'{float(direct[f,str(k)]["retention"]):.2%}' for k in FRACTIONS]] for f in methods]),
            "Across 13,594 queries, E3 improved retention over E2 at each candidate budget below 100%. Direct error fell on six of nine pairs. Top-10% retention rose on five of nine. Exact first-neighbor accuracy remained below 0.5% for both overlap models. The evidence supports better coarse localization for E3 on this split. The published EchoMatch descriptor gives substantially more precise matches.",
            "![Recall by candidate budget](recall.png)", "## Shared-anchor similarity maps",
            "The star marks the source vertex. The ring marks its ground-truth target in each projection. Face color is the mean of its three vertices’ cosine similarities on the same scale across all panels. The ranks use all target vertices in 3D.",
            "![Similarity across four descriptors](similarity-heatmaps.png)",
            "The four anatomical locations were identified visually on the unlabeled silhouettes. Within each indicated local area, the examples were selected to show relatively good and poor E3 ranks. These illustrations are outcome-selected. The aggregate statistics include every mapped query.",
            "[Directional results](per-direction.csv) · [Per-pair results](per-pair.csv) · [Anchor IDs and ranks](visual-anchors.json) · [Protocol](protocol.md)"]
    (DIRECT/"README.md").write_text("\n\n".join(report)+"\n")
    fig,axes=plt.subplots(1,2,figsize=(9,3.8))
    for ax,metric,title in zip(axes,("geodesic_error","retention"),("Mean normalized geodesic error","Ground-truth retention")):
        for family,color in (("E2","#285d8a"),("E3","#ba5628")):
            ax.plot(FRACTIONS,[float(restricted[family+" descriptors",str(k)][metric]) for k in FRACTIONS],
                    color=color,marker="o",label=family+" descriptors")
            ax.axhline(float(restricted[family+" overlap","threshold"][metric]),color=color,ls=":",label=family+" overlap")
        ax.axhline(float(restricted["EchoMatch","all"][metric]),color="black",ls="--",label="Unrestricted")
        ax.set_xscale("log");ax.set_xticks(FRACTIONS,labels=[str(k) for k in FRACTIONS]);ax.grid(alpha=.2)
        ax.set(xlabel="Query-specific target budget (%)",title=title)
    fig.legend(*axes[0].get_legend_handles_labels(),loc="upper center",ncol=3,fontsize=8,frameon=False)
    fig.tight_layout(rect=(0,0,1,.88));fig.savefig(RESTRICTED/"candidate-curves.png",dpi=150);plt.close(fig)
    rows=list(restricted.values())
    report=["# Can candidate restrictions improve frozen EchoMatch?",
            "Every condition uses the same frozen EchoMatch descriptors for the final nearest neighbor and the same mapped source vertices for scoring.",
            table(["Candidate rule","Budget","Normalized geodesic error","GT retained","Mean size","Target fraction","Empty queries"],[
              [r["method"],r["percent"],f'{float(r["geodesic_error"]):.5f}',f'{float(r["retention"]):.2%}',f'{float(r["candidates"]):.1f}',f'{float(r["candidate_fraction"]):.2%}',r["empty_queries"]] for r in rows]),
            "Unrestricted EchoMatch had the lowest aggregate error. E3's query-specific candidates gave lower error than E2's at every restrictive budget. Even at 50%, E3 excluded about 7% of true targets and slightly increased error relative to unrestricted matching. Global E3 overlap retained more truths than global E2 overlap but had higher error. All global sets were nonempty.",
            "![Candidate restriction curves](candidate-curves.png)",
            "[Per-pair results](per-pair.csv) · [Directional results](per-direction.csv) · [Protocol and checkpoint provenance](protocol.md)"]
    (RESTRICTED/"README.md").write_text("\n\n".join(report)+"\n")


if __name__=="__main__":
    heatmaps()
    reports()
