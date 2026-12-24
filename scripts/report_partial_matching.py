"""Recompute the partial-matching tables and plots from archived predictions and errors."""

import csv
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from metrics.overlap_metric import pck_p2p_values


ROOT = Path("research-results/dino-wacc0-partial-matching")
GROUPS = [
    ("direct_extraction", "Direct descriptor NN", "direct", ["A", "B", "C", "D"]),
    ("fmap_extraction", "Functional-map NN", "fmap", ["A", "B", "C", "D"]),
    ("fmap_estimation", "Functional-map estimation", "fmap", ["D", "E1", "E2", "E3"]),
]
LABELS = {
    "A": "All X, all Y",
    "B": "All X, GT Y",
    "C": "GT X, all Y",
    "D": "GT X, GT Y",
    "E1": "Mask X descriptors",
    "E2": "Mask Y descriptors",
    "E3": "Mask both descriptors",
}


def write_csv(name, rows):
    with (ROOT / name).open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def measure(errors, prediction, gt_source):
    """Score one full Y map using dense NN errors in GT-source order, before rejection."""
    if prediction.shape != gt_source.shape or np.any(prediction < -1):
        raise ValueError("Invalid source-indexed partial map")
    predicted = prediction != -1
    tp = np.count_nonzero(predicted & gt_source)
    fp = np.count_nonzero(predicted & ~gt_source)
    fn = np.count_nonzero(~predicted & gt_source)
    tn = np.count_nonzero(~predicted & ~gt_source)
    if len(errors) != tp + fn or not np.isfinite(errors).all():
        raise ValueError("Missing or non-finite error on a GT correspondence")
    union = tp + fp + fn
    thresholds, geom, geom_auc = pck_p2p_values(errors)
    accepted_errors = errors[predicted[gt_source]]
    failures = np.full(fp + fn, np.inf, dtype=errors.dtype)
    _, partial, partial_auc = pck_p2p_values(np.concatenate([accepted_errors, failures]))
    row = dict(
        source_vertices=len(prediction),
        gt_queries=len(errors),
        tp=tp,
        fp=fp,
        fn=fn,
        tn=tn,
        acceptance_iou=tp / union,
        mean_geodesic_error=errors.mean(dtype=np.float64),
        geometry_auc=geom_auc,
        partial_auc=partial_auc,
    )
    return row, (thresholds, geom, partial)


def report():
    with np.load(ROOT / "errors.npz") as file:
        err = dict(file)
    with np.load(ROOT / "maps.npz") as file:
        maps = dict(file)
    directions = err["directions"]
    np.testing.assert_array_equal(maps["directions"], directions)
    gt_indices = np.concatenate(
        [
            offset + err["source_vertex"][start:end]
            for offset, start, end in zip(
                maps["offsets"][:-1], err["offsets"][:-1], err["offsets"][1:]
            )
        ]
    )
    gt = np.zeros(maps["offsets"][-1], dtype=bool)
    gt[gt_indices] = True
    assert gt.sum() == 120931
    groups = defaultdict(list)
    for i, (y, x) in enumerate(directions):
        groups[tuple(sorted((y, x)))].append(i)
    assert len(groups) == 50 and all(
        len(ids) == 2 and np.array_equal(directions[ids[0]], directions[ids[1]][::-1])
        for ids in groups.values()
    )

    keys = [k for k in maps if k not in ("directions", "offsets")]
    summaries, curves, curve_rows, pair_rows = {}, {}, [], []
    for key in keys:
        matcher, variant = key.split("_")
        row, (thresholds, geom, partial) = measure(err[key], maps[key], gt)
        r = gt.mean()
        if variant in ("A", "C"):
            assert row["tp"] + row["fp"] == gt.size
            np.testing.assert_allclose(partial, geom * r, rtol=0, atol=1e-14)
            np.testing.assert_allclose(
                row["partial_auc"], row["geometry_auc"] * r, rtol=0, atol=1e-14
            )
        else:
            assert row["acceptance_iou"] == 1
            np.testing.assert_array_equal(partial, geom)
        summaries[key] = dict(matcher=matcher, variant=variant, **row)
        curves[key] = (geom, partial)
        curve_rows.extend(
            dict(matcher=matcher, variant=variant, threshold=t, geometry_pck=g, partial_pck=p)
            for t, g, p in zip(thresholds, geom, partial)
        )
    for matcher in ("direct", "fmap"):
        for original, rejected in [("A", "B"), ("C", "D")]:
            left, right = matcher + "_" + original, matcher + "_" + rejected
            np.testing.assert_array_equal(maps[left][gt_indices], maps[right][gt_indices])
            np.testing.assert_array_equal(err[left], err[right])
            np.testing.assert_array_equal(curves[left][0], curves[right][0])
    for key, mean in [
        ("direct_A", "0.047518"),
        ("direct_C", "0.040989"),
        ("fmap_A", "0.0771"),
        ("fmap_C", "0.0615"),
        ("fmap_E2", "0.0621"),
    ]:
        assert format(summaries[key]["mean_geodesic_error"], f".{len(mean)-2}f") == mean
    assert round(summaries["direct_A"]["geometry_auc"], 6) == 0.942814
    assert round(summaries["direct_C"]["geometry_auc"], 6) == 0.949064

    for (x, y), ids in sorted(groups.items()):
        es = [slice(*err["offsets"][i : i + 2]) for i in ids]
        ps = [slice(*maps["offsets"][i : i + 2]) for i in ids]
        source = np.concatenate([gt[s] for s in ps])
        pair = {}
        for key in keys:
            e = np.concatenate([err[key][s] for s in es])
            p = np.concatenate([maps[key][s] for s in ps])
            row, _ = measure(e, p, source)
            matcher, variant = key.split("_")
            pair[key] = dict(shape_1=x, shape_2=y, matcher=matcher, variant=variant, **row)
        add_reductions(pair)
        pair_rows.extend(pair.values())
    add_reductions(summaries)
    write_csv("summary.csv", list(summaries.values()))
    write_csv("per_pair.csv", pair_rows)
    write_csv("curves.csv", curve_rows)
    for basename, title, matcher, variants in GROUPS:
        fig, ax = plt.subplots(figsize=(7, 4.4), layout="constrained")
        for v, color, line in zip(
            variants, ["#355a89", "#b44d21", "#52813d", "#763f7d"], ["-", "--", "-.", ":"]
        ):
            key = matcher + "_" + v
            label = (
                "Unmasked descriptors" if basename == "fmap_estimation" and v == "D" else LABELS[v]
            )
            ax.plot(
                thresholds,
                curves[key][1] * 100,
                color=color,
                linestyle=line,
                linewidth=2,
                label=f"{v}  {label}  ({100*summaries[key]['partial_auc']:.2f})",
            )
        ax.set(
            title=f"PartialSMAL · {title}",
            xlabel="Geodesic distance threshold",
            ylabel="Partial PCK (% of source overlap union)",
            ylim=(0, 101),
        )
        ax.grid(alpha=0.22)
        ax.legend(loc="lower right", title="Full-grid partial AUC × 100", fontsize=9)
        for limit, suffix in [(1, ""), (0.1, "_zoom")]:
            ax.set_xlim(0, limit)
            fig.savefig(ROOT / (basename + suffix + ".png"), dpi=180)
        plt.close(fig)


def add_reductions(rows):
    for key, row in rows.items():
        row["mean_error_reduction_pct_vs_fmap_D"] = (
            100 * (1 - row["mean_geodesic_error"] / rows["fmap_D"]["mean_geodesic_error"])
            if key in ("fmap_D", "fmap_E1", "fmap_E2", "fmap_E3")
            else ""
        )


if __name__ == "__main__":
    report()
