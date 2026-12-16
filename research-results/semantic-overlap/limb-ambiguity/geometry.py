"""Geometry-only review of the original limb vertex sets; no overlap data are loaded."""

from pathlib import Path
import runpy

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import PolyCollection
from matplotlib.colors import to_rgb
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
import trimesh

from scripts.semantic_overlap.prepare_anatomical_subset import CATEGORIES, digest, read

OUT = Path(__file__).resolve().parent
ROOT = OUT.parent
# The previous audit's exact oriented-face reconstruction and orthographic renderer.
proxy = runpy.run_path(str(ROOT / "annotation-consistency/cow07-dog09/visualize.py"))
GROUPS = (
    ("cuts_9_lion_05", "cuts_13_dog_07", "foreleg"),
    ("cuts_13_dog_07", "cuts_9_lion_05", "foreleg"),
    ("cuts_13_dog_07", "cuts_9_lion_05", "hind leg"),
    ("cuts_20_cow_03", "cuts_18_wolf_03", "foreleg"),
    ("cuts_18_wolf_03", "cuts_20_cow_03", "foreleg"),
    ("cuts_3_wolf_03", "cuts_24_cow_03", "hind leg"),
    ("cuts_24_cow_03", "cuts_3_wolf_03", "hind leg"),
)
GRAY = "#c9ced1"


def load(name):
    path = ROOT / "anatomical-expansion-v1/vertices/validation.json"
    assert (
        digest(path)
        == "9df7e33ab996a7c2c8128c50511d3188e5d4aed09c3bc9e9fb2291ad31c51d3c"
    )
    info = read(path)["meshes"][name]
    off = proxy["UPSTREAM"] / "shapes" / (name + ".off")
    archive = path.parent / (name + ".npz")
    assert (
        digest(off) == info["off_sha256"] and digest(archive) == info["archive_sha256"]
    )
    mesh = trimesh.load(off, process=False)
    with np.load(archive) as data:
        ids = data["anatomical_ids"]
    assert ids.shape == (len(mesh.vertices),)
    v, f, cut = proxy["context"](name)
    # Match physical surface triangles to the partial's corner ordering exactly.
    selected = cut >= 0
    partial = mesh.vertices[mesh.faces[cut[selected]]]
    whole = v[f[selected]]
    local = np.empty((len(whole), 3), int)
    for i in range(3):
        match = np.all(whole[:, i, None, :] == partial, axis=2)
        assert np.all(match.sum(1) == 1)
        local[:, i] = mesh.faces[cut[selected], match.argmax(1)]
    coords = v[:, [0, 2]]
    _, vec = np.linalg.eigh(np.cov(coords.T))
    yaw = np.degrees(np.arctan2(vec[1, -1], vec[0, -1]))
    return dict(
        v=np.asarray(mesh.vertices),
        f=np.asarray(mesh.faces),
        ids=ids,
        whole=v,
        faces=f,
        selected=selected,
        local=local,
        yaw=yaw,
    )


def components(m, category):
    verts = np.flatnonzero(m["ids"] == CATEGORIES.index(category))
    edges = m["f"][:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2)
    graph = coo_matrix(
        (np.ones(len(edges)), edges.T), shape=(len(m["ids"]),) * 2
    ).tocsr()
    _, cc = connected_components(graph[verts][:, verts], directed=False)
    return [
        verts[cc == i]
        for i in sorted(set(cc), key=lambda i: (-(cc == i).sum(), verts[cc == i][0]))
    ]


def surface(ax, m, vertex_colors, pose, whole=False, probability=False):
    if whole:
        v, f = m["whole"], m["faces"]
        rgb = np.tile(to_rgb(GRAY), (len(f), 3, 1))
        rgb[m["selected"]] = vertex_colors[m["local"]]
    else:
        v, f = m["v"], m["f"]
        rgb = vertex_colors[f]
    # Subdivide mixed faces into sectors belonging to each original vertex.
    mixed = np.any(rgb != rgb[:, :1], axis=(1, 2))
    tri = v[f[mixed]]
    pieces = [v[f[~mixed]]]
    colors = [rgb[~mixed, 0]]
    center = tri.mean(axis=1)
    for j in range(3):
        for other in ((j + 1) % 3, (j - 1) % 3):
            pieces.append(
                np.stack([tri[:, j], (tri[:, j] + tri[:, other]) / 2, center], axis=1)
            )
            colors.append(rgb[mixed, j])
    coords = np.concatenate(pieces).reshape(-1, 3)
    faces = np.arange(len(coords)).reshape(-1, 3)
    palette = np.concatenate(colors)
    if probability:
        proj = (coords - coords.mean(axis=0)) @ proxy["basis"](*pose).T
        tri = proj[faces]
        order = np.argsort(tri[:, :, 2].mean(axis=1), kind="stable")
        ax.add_collection(
            PolyCollection(
                tri[order, :, :2],
                facecolors=palette[order],
                edgecolors="face",
                linewidths=0.22,
            )
        )
        ax.autoscale_view()
        ax.set_aspect("equal")
        ax.margins(0.08)
        ax.axis("off")
    else:
        proxy["paint"](ax, coords, faces, palette, pose)


# Geometry-only decisions from side, reverse, ventral and axial whole-animal views.
# Each component is identified by its minimum original vertex ID and vertex count.
# h increases towards the ground. Above the visually chosen attachment plane the
# original label is kept, but the vertex is unresolved for anatomical comparisons.
REVIEW = {
    ("cuts_9_lion_05", "foreleg"): (0.62, [(13, 453)]),
    ("cuts_13_dog_07", "foreleg"): (0.60, [(47, 357), (33, 255)]),
    ("cuts_13_dog_07", "hind leg"): (0.50, [(50, 409), (77, 275)]),
    ("cuts_20_cow_03", "foreleg"): (0.62, [(205, 324), (203, 302)]),
    ("cuts_18_wolf_03", "foreleg"): (0.65, [(12, 329), (174, 154)]),
    ("cuts_3_wolf_03", "hind leg"): (0.60, [(38, 436)]),
    ("cuts_24_cow_03", "hind leg"): (0.55, [(49, 380), (51, 214)]),
    ("cuts_9_lion_05", "hind leg"): (0, [(169, 130)]),  # target-only, distal paw
}
LIMB_COLORS = {"A": "#158174", "B": "#7455aa", "attachment": "#e6a233"}
LABEL_COLORS = proxy["COLORS"]


def assignments(m, name, category):
    threshold, expected = REVIEW[name, category]
    parts = components(m, category)
    assert [(int(p.min()), len(p)) for p in parts] == expected
    h = (m["v"][:, 1] - m["whole"][:, 1].min()) / np.ptp(m["whole"][:, 1])
    status = np.full(len(h), "", dtype="<U10")
    for limb, idx in zip("AB", parts):
        status[idx] = np.where(h[idx] >= threshold, limb, "attachment")
    return status


def context_sheet(meshes, src, tgt, cat, dest):
    fig, axes = plt.subplots(3, 2, figsize=(10, 8))
    fig.subplots_adjust(left=0.02, right=0.98, top=0.88, bottom=0.02, hspace=0.10)
    fig.suptitle(
        "Physical limb review   ·   " + cat, fontsize=17, fontweight="bold", y=0.98
    )
    fig.text(
        0.5,
        0.925,
        "Teal = limb A     ·     Violet = limb B     ·     Amber = uncertain attachment     ·     Gray = outside group",
        ha="center",
        fontsize=10,
    )
    for col, name in enumerate((src, tgt)):
        m = meshes[name]
        status = assignments(m, name, cat)
        colors = np.tile(to_rgb(GRAY), (len(status), 1))
        for limb, color in LIMB_COLORS.items():
            colors[status == limb] = to_rgb(color)
        for ax, (az, el) in zip(axes[:, col], [(0, 10), (180, -12), (10, 77)]):
            surface(ax, m, colors, (m["yaw"] + az, el), whole=True)
        axes[0, col].set_title(name, fontsize=11)
    fig.savefig(dest, dpi=135)
    plt.close(fig)
