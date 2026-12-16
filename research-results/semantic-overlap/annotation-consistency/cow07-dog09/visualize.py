"""Audit and draw the frozen cow07–dog09 sample. Run from the repository root."""
import csv
from collections import Counter
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import PolyCollection
from matplotlib.colors import to_rgb
from matplotlib.patches import Patch
import numpy as np
import trimesh

from scripts.semantic_overlap.prepare_anatomical_subset import CATEGORIES, digest, read, verify_order, vertex_labels

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[1]
UPSTREAM = Path("results/semantic_overlap/upstream-partialsmal/PARTIALSMAL/train")
DATA = Path("results/semantic_overlap/descriptor-eval/train")
NAMES = ("cuts_13_cow_07", "cuts_21_dog_09")
GRAY, OVERLAP, CUT = "#bfc9cd", "#1a8061", "#459baf"
COLORS = ("#d9822b", "#9d7657", "#308daa", "#a871b5", "#3471ac", "#5a9e71", "#cb487a")
MARKERS = ("#0072b2", "#cf531c", "#643596", "#007b5e", "#c22f6d")


def load():
    path = ROOT / "anatomical-expansion-v2/vertices/fitting.json"
    assert digest(path) == "b7a4cbda5ee0505382a89dd67299f0fc27315b7ac27c58067a46f46138458854"
    manifest = read(path)
    pair, = (p for p in manifest["pairs"] if tuple(p["meshes"]) == NAMES)
    records = read(ROOT / "anatomical-expansion-v1/coverage.json")["meshes"]
    meshes, maps = {}, {}
    for name in NAMES:
        info = manifest["meshes"][name]
        bundle = Path("results/semantic_overlap/pilot/bundles") / name
        file = DATA / "shapes" / (name + ".off")
        assert digest(file) == digest(UPSTREAM / "shapes" / file.name) == info["off_sha256"]
        mesh = trimesh.load(file, process=False)
        segmented = trimesh.load(bundle / "mesh.ply", process=False)
        verify_order(mesh, segmented)
        record = records[name]
        ann = Path(record["annotation"])
        assert digest(ann) == info["annotation_sha256"]
        annotations = read(ann)
        meta = Path(record["metadata"])
        assert digest(meta) == annotations["metadata_sha256"]
        meta = read(meta)
        assert meta["mesh_sha256"] == digest(bundle / "mesh.ply")
        assert meta["labels_sha256"] == digest(bundle / "faces.npy")
        face_ids = np.load(bundle / "faces.npy", allow_pickle=False)
        region, ids = vertex_labels(segmented, face_ids, annotations["regions"], meta["selection"]["regions"])
        archive = path.parent / (name + ".npz")
        assert digest(archive) == info["archive_sha256"]
        with np.load(archive, allow_pickle=False) as frozen:
            np.testing.assert_array_equal(region, frozen["vertex_partfield_ids"])
            np.testing.assert_array_equal(ids, frozen["anatomical_ids"])
        meshes[name] = dict(v=mesh.vertices, f=mesh.faces, ids=ids, regions=annotations["regions"], face_ids=face_ids)
    for d in pair["directions"]:
        a, b = d["source"], d["target"]
        file = DATA / "maps" / d["map"]
        assert file.name == f"{a}_{b}.vts" and digest(file) == digest(UPSTREAM / "maps" / file.name) == d["sha256"]
        m = np.loadtxt(file, dtype=int)
        assert m.shape == (len(meshes[a]["v"]),) and np.all((m >= -1) & (m < len(meshes[b]["v"])))
        maps[a] = m
    return meshes, maps


def context(name):
    # Recover the exact observed triangles for rendering only. Canonicalize cyclic order,
    # retaining winding. Never use these display coordinates as correspondence indices.
    identity = name.split("_", 2)[2]
    paths = sorted((UPSTREAM / "shapes").glob("cuts_*_" + identity + ".off"))
    assert len(paths) == 26
    points, seen, chosen = {}, Counter(), {}
    for path in paths:
        mesh = trimesh.load(path, process=False)
        ids = np.array([points.setdefault(tuple(v), len(points)) for v in mesh.vertices])
        for i, (a,b,c) in enumerate(ids[mesh.faces]):
            face = min((a,b,c),(b,c,a),(c,a,b))
            seen[face] += 1
            if path.stem == name:
                chosen[face] = i
    assert all(seen[f] >= 2 for f in chosen)
    faces = list(seen)
    return np.array(list(points)), np.array(faces), np.array([chosen.get(f, -1) for f in faces])


def basis(yaw, pitch):
    a,b = np.deg2rad([yaw,pitch])
    return np.array([[np.cos(a),0,np.sin(a)], [np.sin(a)*np.sin(b),-np.cos(b),-np.cos(a)*np.sin(b)],
                     [np.sin(a)*np.cos(b),np.sin(b),-np.cos(a)*np.cos(b)]])


def paint(ax, vertices, faces, colors, pose):
    p = (vertices - vertices.mean(axis=0)) @ basis(*pose).T
    tri = p[faces]
    normals = np.cross(tri[:,1] - tri[:,0], tri[:,2] - tri[:,0])
    normals /= np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-16)
    light = .72 + .28*np.abs(normals @ np.array([-.28,.48,.83]))
    fc = np.broadcast_to(colors, (len(tri),3)) * light[:,None]
    order = np.argsort(tri[:,:,2].mean(axis=1), kind="stable")
    ax.add_collection(PolyCollection(tri[order,:,:2], facecolors=fc[order], edgecolors="face", linewidths=.28))
    ax.autoscale_view(); ax.set_aspect("equal"); ax.margins(.08); ax.axis("off")
    return p[:,:2]


def layout(rows, title, caption):
    fig,axes = plt.subplots(rows,2,figsize=(11, .8+rows*2.9),squeeze=False)
    fig.subplots_adjust(left=.035,right=.965,top=1-.86/fig.get_figheight(),bottom=.04,wspace=.04,hspace=.30)
    fig.text(.035,.985,title,va="top",fontsize=17,weight="bold")
    fig.text(.035,.985-.32/fig.get_figheight(),caption,va="top",fontsize=10,color="#384855")
    return fig,axes


def save(fig, name):
    fig.savefig(OUT / (name+".png"),dpi=160,facecolor="white");plt.close(fig)


def context_sheet(meshes):
    fig, axes = layout(3, "The cuts in whole-animal context",
                       "First two rows: teal = retained cut; gray = surface recovered from other cuts of this animal.")
    for k,name in enumerate(NAMES):
        v,f,source_face = context(name)
        selected = source_face >= 0
        for row,pose in enumerate(POSES[k]):
            paint(axes[row,k],v,f,np.where(selected[:,None],to_rgb(CUT),to_rgb(GRAY)),pose)
            axes[row,k].set_title(name + ("   ·   view 1" if row==0 else "   ·   reverse view"),fontsize=11)
        m = meshes[name]
        category = ("head","tail")[k]
        region_ids = [r["partfield_id"] for r in m["regions"] if r["primary"] == category and r["confidence"] == "high"]
        highlight = selected.copy()
        highlight[selected] = np.isin(m["face_ids"][source_face[selected]], region_ids)
        color = COLORS[CATEGORIES.index(category)]
        paint(axes[2,k],v,f,np.where(highlight[:,None],to_rgb(color),to_rgb(GRAY)),POSES[k][0])
        axes[2,k].set_title(f"Original “{category}” region on the reconstructed animal",fontsize=11)
    save(fig,"whole-animal-context")


POSES = [[(12,9),(192,-9)],[(-132,8),(48,-8)]]


def overview(meshes, maps):
    # All original PartField regions shown, including mixed or lower-confidence labels.
    for view in (0, 1):
        fig, axes = layout(2, "Original anatomical annotations and ground-truth overlap",
                           "Top: original face regions and annotation descriptions. Bottom: green = mapped vertex, gray = unmapped.")
        fig.subplots_adjust(bottom=.22)
        for k,name in enumerate(NAMES):
            m = meshes[name]
            pose = POSES[k][view]
            legend = []
            colors = np.zeros((len(m["f"]),3))
            mixed = {("torso","neck"): "#68a0a9", ("head","neck"): "#c3a36a",
                     ("neck","torso"): "#9b9180", ("foreleg","torso"): "#8297b7"}
            for r in m["regions"]:
                if r["relation"] == "composition":
                    color = mixed[(r["primary"],*r["secondary"])]
                elif r["primary"] is None:
                    color = GRAY
                else:
                    color = COLORS[CATEGORIES.index(r["primary"])]
                colors[m["face_ids"]==r["partfield_id"]] = to_rgb(color)
                text = " + ".join([r["primary"] or "unknown", *r["secondary"]])
                legend.append(Patch(color=color,label=f'{r["partfield_id"]}  {text} ({r["confidence"]})'))
            paint(axes[0,k],m["v"],m["f"],colors,pose)
            axes[0,k].set_title(name,fontsize=12)
            # Partition each original triangle into three vertex-owned sectors for the binary mask.
            tri = m["v"][m["f"]]
            center = tri.mean(axis=1)
            points, masks = [], []
            for j in range(3):
                corner = tri[:,j]
                for neighbor in ((j+1)%3,(j-1)%3):
                    points.append(np.stack([corner,(corner+tri[:,neighbor])/2,center],axis=1))
                    masks.append(maps[name][m["f"][:,j]]>=0)
            v = np.concatenate(points).reshape(-1,3)
            colors = np.where(np.concatenate(masks)[:,None],to_rgb(OVERLAP),to_rgb(GRAY))
            paint(axes[1,k],v,np.arange(len(v)).reshape(-1,3),colors,pose)
            axes[1,k].set_title(f"{(maps[name]>=0).sum():,} / {len(maps[name]):,} source vertices mapped",fontsize=10)
            fig.legend(handles=legend,loc="lower left",bbox_to_anchor=(.03+.49*k,.018),ncol=2,
                       fontsize=8,frameon=False,columnspacing=.8,handlelength=1)
        save(fig,f"partial-annotations-overlap-{view+1}")


def spread(candidates, xyz, other_xyz, mapping, count, exclude):
    # Normalized joint XYZ gives both endpoints equal influence on spatial sampling.
    candidates = np.array([i for i in candidates if (i,mapping[i]) not in exclude])
    points = np.column_stack([p/np.linalg.norm(np.ptp(p,axis=0)) for p in (xyz[candidates],other_xyz[mapping[candidates]])])
    nearest = np.sum((points-points.mean(axis=0))**2,axis=1)
    result = []
    for _ in range(count):
        j = int(np.argmax(nearest))
        assert np.isfinite(nearest[j])
        result.append(candidates[j])
        nearest = np.minimum(nearest,np.sum((points-points[j])**2,axis=1))
        nearest[mapping[candidates]==mapping[candidates[j]]] = -np.inf
    return result


def pins(ax, xy, numbers):
    # Displace labels, keeping the anchor dots precisely at their projected vertex.
    offsets = [(9,9),(-10,10),(10,-10),(-12,-12),(0,18),(0,-18),(21,0),(-21,0)]
    coords = ax.transData.transform(xy)
    used = []
    for i, (pt,n) in enumerate(zip(xy,numbers,strict=True)):
        color = MARKERS[i]
        ax.scatter(*pt,s=23,c=color,edgecolor="white",linewidth=.7,zorder=4)
        scores = []
        for offset in offsets:
            q = coords[i] + np.array(offset)*ax.figure.dpi/72
            others = used + list(np.delete(coords,i,axis=0))
            scores.append(min(np.linalg.norm(q-o) for o in others))
        off = offsets[int(np.argmax(scores))]
        used.append(coords[i]+np.array(off)*ax.figure.dpi/72)
        ax.annotate(str(n),xy=pt,xytext=off,textcoords="offset points",ha="center",va="center",zorder=5,
                    color="white",fontsize=8,weight="bold",bbox=dict(boxstyle="round,pad=.22",fc=color,ec="white",lw=.6),
                    arrowprops=dict(arrowstyle="-",color=color,lw=1,shrinkA=0,shrinkB=1))


def examples(meshes, maps):
    used = set()
    rows = []
    for direction,src in enumerate(NAMES):
        dst = NAMES[1-direction]
        m = maps[src]
        valid = np.flatnonzero(m>=0)
        left,right = meshes[src]["ids"][valid],meshes[dst]["ids"][m[valid]]
        assert not np.any((left==right)&(left>=0))
        fig, axes = layout(3, "Mapped vertices   ·   " + ("Cow → dog" if direction==0 else "Dog → cow"),
                           "Match the same number and color across each row. Pins show projected endpoints, including those on the far surface.")
        picks, types = [], []
        for c1,c2,count in (("head","tail",10),("foreleg","hind leg",5)):
            a,b = (c1,c2) if direction==0 else (c2,c1)
            pool = valid[(left==CATEGORIES.index(a)) & (right==CATEGORIES.index(b))]
            indices = spread(pool,meshes[src]["v"],meshes[dst]["v"],m,count,used)
            for i in indices:
                j = m[i]
                used.add((j,i))
                rows.append(dict(id=len(rows)+1,source=src,source_vertex=int(i),source_label=a,
                                 target=dst,target_vertex=int(j),target_label=b))
            picks.extend(indices)
            types.extend([(a,b)]*count)
        for g in range(3):
            display = picks[5*g:5*g+5]
            for k,(name,indices,label) in enumerate(zip((src,dst),(display,m[display]),types[g*5],strict=True)):
                ax = axes[g,k]
                mesh = meshes[name]
                pose = POSES[NAMES.index(name)][g%2]
                xy = paint(ax,mesh["v"],mesh["f"],np.array(to_rgb("#bfc8ca")),pose)
                ax.set_title(f"{name}   ·   {label}",fontsize=11)
                ax.apply_aspect()
                pins(ax,xy[indices],range(1+15*direction+5*g,6+15*direction+5*g))
        save(fig,("cow-to-dog","dog-to-cow")[direction])
    with (OUT/"mapped-examples.csv").open("w",newline="") as stream:
        writer=csv.DictWriter(stream,fieldnames=rows[0],lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    meshes, maps = load()
    context_sheet(meshes)
    overview(meshes, maps)
    examples(meshes, maps)
