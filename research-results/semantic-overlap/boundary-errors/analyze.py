"""Error by signed mesh-graph distance on the original reserved overlap evaluation."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components, dijkstra

from scripts.semantic_overlap.descriptor_eval.score import write_csv
from scripts.semantic_overlap.export_overlap_viewer import STEP, validation_pairs, verified_predictions

OUT = Path(__file__).resolve().parent
SEEDS = (1234, 42, 2027)
MODELS = ("E2", "E5")
BINS = ("boundary", "Q1", "Q2", "Q3", "Q4", "unreachable")
CLASSES = ("negative", "positive")


def mesh_distances(vertices, faces, gt):
    xyz = np.asarray(vertices, dtype=np.float64)
    tri = xyz[faces]
    area = np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1).sum() / 2
    assert np.isfinite(area) and area > 0
    edges = np.unique(np.sort(faces[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2), axis=1), axis=0)
    a, b = edges.T
    weights = np.linalg.norm(xyz[a] - xyz[b], axis=1)
    graph = coo_matrix((np.tile(weights, 2), (np.r_[a, b], np.r_[b, a])), shape=(len(gt), len(gt))).tocsr()
    boundary = np.unique(edges[gt[a] != gt[b]])
    _, component = connected_components(graph, directed=False)
    distance = np.full(len(gt), np.inf)
    if boundary.size:
        distance = dijkstra(graph, indices=boundary, min_only=True) / np.sqrt(area)
    np.testing.assert_array_equal(np.isfinite(distance), np.isin(component, component[boundary]))
    return np.where(gt, distance, -distance), component, boundary, area


def population(pairs):
    meshes, coverage = {}, []
    for key, batch in pairs.items():
        for shape in batch.values():
            source = shape["name"][0]
            gt = shape["partiality_mask"].flatten().numpy().astype(bool)
            distance, comp, boundary, area = mesh_distances(shape["verts"][0].numpy(), shape["faces"][0].numpy(), gt)
            # Zero length edges could place another vertex at distance zero; check this dataset.
            np.testing.assert_array_equal(np.flatnonzero(distance == 0), boundary)
            meshes[key, source] = (gt, distance, comp)
            for c in np.unique(comp):
                members = comp == c
                coverage.append(dict(pair="|".join(key), source=source, component=int(c), mesh_area=area,
                                     vertices=int(members.sum()), gt_negative=int((members & ~gt).sum()),
                                     gt_positive=int((members & gt).sum()), boundary_vertices=int((members & (distance == 0)).sum()),
                                     reachable=bool(np.isfinite(distance[members][0]))))
    distances = np.concatenate([m[1] for m in meshes.values()])
    assert len(meshes) == 18 and len(distances) == 44698
    interior = np.abs(distances[np.isfinite(distances) & (distances != 0)])
    cuts = np.quantile(interior, [.25, .50, .75], method="linear")
    gt = np.concatenate([m[0] for m in meshes.values()])
    # 0 = endpoint, 1..4 = interior magnitude quartiles, 5 = unreachable.
    magnitude = np.abs(distances)
    bins = 1 + np.searchsorted(cuts, magnitude, side="left")
    bins[magnitude == 0] = 0
    bins[~np.isfinite(magnitude)] = 5
    return meshes, coverage, cuts, gt, distances, bins


def plot(summary):
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.5), sharey=True)
    for cls, ax, title in zip(CLASSES, axes, ("GT non-overlap · false positives", "GT overlap · false negatives")):
        for model, color, marker in zip(MODELS, ("#21699b", "#bb511e"), ("o", "s")):
            rows = sorted((r for r in summary if r["gt"] == cls and r["model"] == model
                           and r["bin"] != "unreachable" and r["vertices"]), key=lambda r: r["median_signed_distance"])
            x = [r["median_signed_distance"] for r in rows]
            y = np.array([r["mean_error_pct"] for r in rows])
            sd = np.array([r["sd_error_pp"] for r in rows])
            ax.fill_between(x, y - sd, y + sd, color=color, alpha=.17, linewidth=0)
            ax.plot(x, y, color=color, marker=marker, markersize=5, label=model)
        ax.set_title(title, fontsize=11, loc="left")
        ax.axvline(0, color="#67736f", linestyle=":", lw=1, zorder=0)
        ax.grid(axis="y", alpha=.2)
        ax.spines[["right", "top"]].set_visible(False)
    extent = max(abs(r["median_signed_distance"]) for r in summary if r["median_signed_distance"] != "") * 1.06
    axes[0].set_xlim(-extent, .016 * extent)
    axes[1].set_xlim(-.016 * extent, extent)
    axes[0].set_ylabel("Incorrectly classified vertices (%)")
    axes[0].set_ylim(bottom=0)
    axes[0].legend(frameon=False, loc="upper left")
    fig.subplots_adjust(left=.085, right=.985, top=.89, bottom=.23, wspace=.10)
    fig.supxlabel("Signed distance to GT overlap boundary / √mesh area", y=.075, fontsize=11)
    fig.text(.5, .018, "Points at within-bin medians · separate boundary endpoints at zero · shading shows ±1 seed SD",
             ha="center", fontsize=9, color="#495752")
    fig.savefig(OUT / "signed-distance-errors.png", dpi=180)
    plt.close(fig)


def main():
    pairs = validation_pairs()
    meshes, coverage, cuts, gt, distances, bins = population(pairs)
    metadata = []
    limits = [0, *cuts, np.max(np.abs(distances[np.isfinite(distances)]))]
    for cls, label in enumerate(CLASSES):
        for j, name in enumerate(BINS):
            members = (gt == cls) & (bins == j)
            lo, hi = ("", "") if j == 5 else ((0, 0) if j == 0 else (limits[j - 1], limits[j]))
            metadata.append(dict(gt=label, bin=name, abs_lower=lo, abs_upper=hi, vertices=int(members.sum()),
                                 median_signed_distance=float(np.median(distances[members])) if j < 5 and members.any() else ""))
    assert sum(r["vertices"] for r in metadata) == len(gt)

    rows, isolated, checkpoints = [], [], []
    for model in MODELS:
        for seed in SEEDS:
            predictions, digest = verified_predictions(pairs, model, seed)
            errors = np.concatenate([(predictions[k][0] > .5) != mesh[0] for k, mesh in meshes.items()])
            checkpoints.append(dict(model=model, seed=seed, step=STEP, sha256=digest))
            total = 0
            for r in metadata:
                members = (gt == (r["gt"] == "positive")) & (bins == BINS.index(r["bin"]))
                count = int(errors[members].sum())
                total += count
                rows.append(dict(model=model, seed=seed, **r, errors=count,
                                 error_pct=100 * count / r["vertices"] if r["vertices"] else ""))
            assert total == errors.sum()
            for k, (labels, dist, components) in meshes.items():
                for c in np.unique(components[~np.isfinite(dist)]):
                    members = components == c
                    assert np.unique(labels[members]).size == 1
                    errors_c = int(np.count_nonzero((predictions[k][0][members] > .5) != labels[members]))
                    isolated.append(dict(pair="|".join(k[0]), source=k[1], component=int(c), model=model, seed=seed,
                                         gt=CLASSES[int(labels[members][0])], vertices=int(members.sum()),
                                         errors=errors_c, error_pct=100 * errors_c / members.sum()))
    summary = []
    for model in MODELS:
        for r in metadata:
            values = [s["error_pct"] for s in rows if (s["model"], s["gt"], s["bin"]) == (model, r["gt"], r["bin"])]
            assert len(values) == len(SEEDS)
            summary.append(dict(model=model, **r, mean_error_pct=np.mean(values) if r["vertices"] else "",
                                sd_error_pp=np.std(values, ddof=1) if r["vertices"] else ""))
    write_csv(OUT / "component-coverage.csv", coverage)
    write_csv(OUT / "per-seed.csv", rows)
    write_csv(OUT / "summary.csv", summary)
    write_csv(OUT / "checkpoints.csv", checkpoints)
    if isolated:
        write_csv(OUT / "unreachable-components.csv", isolated)
    plot(summary)


if __name__ == "__main__":
    main()
