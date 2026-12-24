"""Render selected matches and signed changes on the original PartialSMAL meshes."""

import argparse
import csv
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.cm import ScalarMappable
from matplotlib.collections import PolyCollection
from matplotlib.colors import SymLogNorm, to_rgb
from matplotlib.patches import Patch
import numpy as np
from PIL import Image, ImageOps
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from scripts.diagnose_oracle_pck import RESULTS, DIAGNOSTICS


VIEWS = [
    ("Side A", (0.14, -0.15, 1)),
    ("Side B", (-0.14, -0.15, -1)),
    ("From above", (0.08, -1, 0.10)),
]
OVERLAP, OUTSIDE = "#91c5c6", "#655c70"
NEUTRAL, MISSING = "#c6cfd6", "#5a626b"
HEAT_NORM = SymLogNorm(linthresh=0.01, vmin=-1.5, vmax=1.5, base=10)
HEAT_CMAP = plt.get_cmap("RdBu")
MARKERS = [
    ("query", "o", "#1670eb", 80),
    ("point", "s", "#e23539", 120),
    ("restricted", "o", "#18af59", 100),
    ("gt", "*", "#ffe64c", 72),
]


def read_mesh(root, name):
    with (root / "shapes" / f"{name}.off").open() as stream:
        assert stream.readline().strip() == "OFF"
        nv, nf, _ = map(int, stream.readline().split())
        verts = np.loadtxt(stream, max_rows=nv)
        faces = np.loadtxt(stream, dtype=int, max_rows=nf)
    assert (faces[:, 0] == 3).all()
    return verts, faces[:, 1:]


def project(verts, view):
    camera = np.array(view, dtype=float)
    camera /= np.linalg.norm(camera)
    right = np.cross([0, -1, 0], camera)
    if abs(camera[1]) > 0.9:
        right = np.array([1.0, 0.0, 0.0]) - camera * camera[0]
    right /= np.linalg.norm(right)
    up = np.cross(camera, right)
    return verts @ np.stack((right, up, camera)).T


def visible(mesh, vertex, view):
    """Test whether any projected triangle lies in front of this vertex."""
    verts, faces = mesh
    coords = project(verts, view)
    a, b, c = coords[faces].transpose(1, 0, 2)
    u, v, w = b - a, c - a, coords[vertex] - a
    det = u[:, 0] * v[:, 1] - u[:, 1] * v[:, 0]
    valid = np.abs(det) > 1e-12
    det = np.where(valid, det, 1)
    s = (w[:, 0] * v[:, 1] - w[:, 1] * v[:, 0]) / det
    t = (u[:, 0] * w[:, 1] - u[:, 1] * w[:, 0]) / det
    inside = valid & (s >= 0) & (t >= 0) & (s + t <= 1)
    return not np.any(inside & (s * u[:, 2] + t * v[:, 2] > w[:, 2] + 1e-8))


def draw(ax, mesh, view, colors, markers=()):
    verts, faces = mesh
    projected = project(verts, view)
    triangles = projected[faces]
    # Paint the three vertex cells in each triangle without smoothing across mask boundaries.
    order = np.argsort(triangles[:, :, 2].mean(axis=1))
    tri = triangles[order]
    xy = tri[:, :, :2]
    mids = (xy + np.roll(xy, -1, axis=1)) / 2
    centers = np.broadcast_to(xy.mean(axis=1, keepdims=True), xy.shape)
    cells = np.stack((xy, mids, centers, np.roll(mids, 1, axis=1)), axis=2)
    normal = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    light = np.abs(normal @ np.array([-0.27, 0.38, 0.88])) / np.maximum(
        1e-12, np.linalg.norm(normal, axis=1)
    )
    shaded = colors[faces[order]] * (0.76 + 0.24 * light[:, None, None])
    ax.add_collection(
        PolyCollection(
            cells.reshape(-1, 4, 2),
            facecolors=shaded.reshape(-1, 3),
            edgecolors="face",
            linewidths=0.18,
            antialiaseds=True,
        )
    )
    for vertex, symbol, color, size in markers:
        px, py = projected[vertex, :2]
        if visible(mesh, vertex, view):
            ax.scatter(
                px,
                py,
                marker=symbol,
                s=size,
                facecolor=color,
                edgecolor="#242329",
                linewidth=0.85,
                zorder=5,
            )
        else:
            ax.scatter(
                px,
                py,
                marker=symbol,
                s=size,
                facecolor="none",
                edgecolor=color,
                linewidth=1.5,
                zorder=5,
            )
    low, high = projected[:, :2].min(axis=0), projected[:, :2].max(axis=0)
    pad = 0.055 * (high - low).max()
    ax.set(xlim=(low[0] - pad, high[0] + pad), ylim=(low[1] - pad, high[1] + pad), aspect="equal")
    ax.axis("off")


def case_figure(root, case):
    y, x = case["source_y"], case["target_x"]
    meshes = [read_mesh(root, s) for s in (y, x)]
    mask = np.loadtxt(root / "maps" / f"{x}_{y}.vts", dtype=int) >= 0
    q, point, restricted, gt = [int(case[key]) for key in ("query", "point", "restricted", "gt")]
    assert mask[gt] and mask[restricted] and mask[point] == bool(int(case["point_in_mask"]))
    query_colors = np.tile(to_rgb(NEUTRAL), (len(meshes[0][0]), 1))
    target_colors = np.where(mask[:, None], to_rgb(OVERLAP), to_rgb(OUTSIDE))
    # Choose one supplementary common view to expose markers hidden in the standard views.
    points = [(meshes[0], q), *((meshes[1], v) for v in (point, restricted, gt))]
    hidden = [(m, v) for m, v in points if not any(visible(m, v, cam) for _, cam in VIEWS)]
    extra = ("From below", (-0.08, 1, -0.10))
    if hidden:
        candidates = [extra[1]] + [
            (np.cos(a) * np.cos(e), np.sin(e), np.sin(a) * np.cos(e))
            for e in np.deg2rad([-60, -30, 0, 30, 60])
            for a in np.deg2rad(np.arange(0, 360, 30))
        ]
        camera = max(candidates, key=lambda cam: sum(visible(m, v, cam) for m, v in hidden))
        extra = ("Detail view", camera)
    views = [*VIEWS, extra]
    fig, axes = plt.subplots(2, 4, figsize=(13.5, 6.2))
    fig.subplots_adjust(left=0.025, right=0.975, bottom=0.105, top=0.79, wspace=0.06, hspace=0.30)
    e0, e1, change = [
        float(case[key]) for key in ("point_error", "restricted_error", "improvement")
    ]
    fig.text(0.035, 0.955, f"{case['case'].upper()}    {y}  →  {x}", fontsize=16, weight="bold")
    fig.text(
        0.035,
        0.895,
        f"Geodesic error   {e0:.6f}  →  {e1:.6f}       Signed improvement   {change:+.6f}",
        fontsize=12,
    )
    plots = [
        (meshes[0], query_colors, [q], MARKERS[:1]),
        (meshes[1], target_colors, [point, restricted, gt], MARKERS[1:]),
    ]
    for row, (mesh, colors, ids, styles) in enumerate(plots):
        markers = [(v, symbol, color, size) for v, (_, symbol, color, size) in zip(ids, styles)]
        for col, (label, camera) in enumerate(views):
            ax = axes[row, col]
            draw(ax, mesh, camera, colors, markers)
            ax.set_title(
                f'{"Y · source" if row == 0 else "X · target"}  /  {label}',
                fontsize=10,
                color="#414957",
            )
    fig.text(
        0.5,
        0.085,
        "Filled marker = visible surface   ·   Outline = behind surface",
        ha="center",
        fontsize=9,
    )
    handles = [
        plt.Line2D(
            [],
            [],
            linestyle="",
            marker=s,
            markerfacecolor=c,
            markeredgecolor="#252629",
            markersize=10,
            label=f"{label} {idx}",
        )
        for (_, s, c, _), label, idx in zip(
            MARKERS, ["Query", "NN", "Restricted NN", "GT"], [q, point, restricted, gt]
        )
    ]
    handles += [
        Patch(color=OVERLAP, label="X overlap"),
        Patch(color=OUTSIDE, label="X non-overlap"),
    ]
    fig.legend(
        handles=handles,
        loc="lower center",
        ncol=6,
        frameon=False,
        bbox_to_anchor=(0.5, 0.008),
        fontsize=10,
    )
    path = DIAGNOSTICS / f"{case['case']}.png"
    fig.savefig(path, dpi=145)
    plt.close(fig)
    return path


def largest_gain_patch(faces, values):
    positive = values > 0
    edges = np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]])
    edges = edges[positive[edges].all(axis=1)]
    graph = coo_matrix((np.ones(len(edges)), edges.T), shape=(len(values), len(values))).tocsr()
    _, labels = connected_components(graph[positive][:, positive], directed=False)
    return int(np.bincount(labels).max())


def heatmaps(root, archive):
    offsets = archive["offsets"]
    delta = archive["point"].astype(float) - archive["point_oracle_restricted"]
    eligible = archive["gt_target_in_mask"]
    totals = np.add.reduceat(np.where(eligible, delta, 0.0), offsets[:-1])
    rows, paths = [], []
    for rank, i in enumerate(np.argsort(-totals, kind="stable")[:3], start=1):
        y, x = archive["directions"][i]
        mesh = read_mesh(root, y)
        span = slice(*offsets[i : i + 2])
        keep = eligible[span]
        values = np.full(len(mesh[0]), np.nan)
        values[archive["source_vertex"][span][keep]] = delta[span][keep]
        colors = HEAT_CMAP(HEAT_NORM(values))[:, :3].copy()
        colors[~np.isfinite(values)] = to_rgb(MISSING)
        row = dict(
            rank=rank,
            source_y=y,
            target_x=x,
            eligible=int(keep.sum()),
            excluded=int((~keep).sum()),
            improved=int((values > 0).sum()),
            worsened=int((values < 0).sum()),
            tied=int((values == 0).sum()),
            largest_connected_improved_patch=largest_gain_patch(mesh[1], values),
            signed_sum=float(totals[i]),
        )
        rows.append(row)
        fig, axes = plt.subplots(1, 4, figsize=(12, 3.8))
        fig.subplots_adjust(left=0.015, right=0.985, top=0.75, bottom=0.22, wspace=0.06)
        fig.text(0.025, 0.92, f"{rank}    {y}  →  {x}", fontsize=16, weight="bold")
        fig.text(
            0.025,
            0.83,
            f"Source Y   ·   Net error reduction {totals[i]:.4f}   ·   {row['eligible']:,} eligible queries",
            fontsize=11,
        )
        for ax, (label, camera) in zip(axes, VIEWS + [("From below", (-0.08, 1, -0.10))]):
            draw(ax, mesh, camera, colors)
            ax.set_title(label, fontsize=10)
        bar = fig.colorbar(
            ScalarMappable(norm=HEAT_NORM, cmap=HEAT_CMAP),
            cax=fig.add_axes([0.12, 0.13, 0.55, 0.033]),
            orientation="horizontal",
            ticks=[-1, -0.1, -0.01, 0, 0.01, 0.1, 1],
        )
        bar.set_ticklabels(["−1", "−0.1", "−0.01", "0", "0.01", "0.1", "1"])
        bar.set_label("Signed improvement   (NN error − restricted NN error)", fontsize=9)
        fig.legend(
            handles=[Patch(color=MISSING, label="Outside diagnostic set")],
            loc="lower right",
            bbox_to_anchor=(0.98, 0.08),
            frameon=False,
        )
        path = DIAGNOSTICS / f"heat-{rank:02}.png"
        fig.savefig(path, dpi=150)
        plt.close(fig)
        paths.append(path)
    with (DIAGNOSTICS / "heatmaps.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    return paths


def sheet(paths, columns, name):
    tiles = []
    for path in paths:
        with Image.open(path) as im:
            tiles.append(ImageOps.expand(im.convert("RGB"), border=3, fill="#d7dce0"))
    width, height = tiles[0].size
    canvas = Image.new(
        "RGB", (columns * width, ((len(tiles) + columns - 1) // columns) * height), "white"
    )
    for i, tile in enumerate(tiles):
        canvas.paste(tile, ((i % columns) * width, (i // columns) * height))
    canvas.save(DIAGNOSTICS / name, quality=91, subsampling=0)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("--heat-only", action="store_true")
    args = parser.parse_args()
    DIAGNOSTICS.mkdir(parents=True, exist_ok=True)
    with np.load(RESULTS / "geodesic_errors.npz") as archive:
        sheet(heatmaps(args.dataset, archive), 1, "contact-heatmaps.jpg")
    if not args.heat_only:
        with (DIAGNOSTICS / "cases.csv").open() as stream:
            cases = list(csv.DictReader(stream))
        for start in range(0, len(cases), 4):
            group = cases[start : start + 4]
            sheet(
                [case_figure(args.dataset, c) for c in group],
                2,
                f"contact-{group[0]['case']}-to-{group[-1]['case']}.jpg",
            )
