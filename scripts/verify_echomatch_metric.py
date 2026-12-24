"""Compare the partial metric with the outputs of an unmodified upstream test.py run."""

import argparse
import csv
import pickle
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from scripts.report_partial_matching import measure


OUTPUT = Path("research-results/echomatch-metric-verification")
ORACLES = Path("research-results/dino-wacc0-partial-matching")


def verify(upstream, maps_dir):
    def load(name):
        with (upstream / (name + ".pkl")).open("rb") as stream:
            return pickle.load(stream)

    # The upstream loader iterates these files in lexical order, without shuffling.
    files = sorted(maps_dir.glob("*.vts"))
    sources, predictions, dense_errors, hits_input = [], [], [], []
    ties = dict(x=0, y_gt=0, y_non_gt=0)
    ious_x, ious_y = [], []
    for path, nn, sx, sy, err, original_filtered in zip(
        files,
        load("p2p"),
        load("overlap_score12"),
        load("overlap_score21"),
        load("geo_errors"),
        load("filtered_geo_errors"),
        strict=True,
    ):
        fields = path.stem.split("_")
        y, x = "_".join(fields[:4]), "_".join(fields[4:])
        gt = np.loadtxt(path, dtype=int) >= 0
        reverse = np.loadtxt(maps_dir / f"{x}_{y}.vts", dtype=int) >= 0
        assert nn.shape == sy.shape == gt.shape and sx.shape == reverse.shape
        assert np.all((nn >= 0) & (nn < len(reverse))) and len(err) == gt.sum()
        accepted = sy > 0.5
        pred = np.where(accepted, nn, -1)
        tp_err = err[accepted[gt]]
        np.testing.assert_array_equal(tp_err, original_filtered[np.isfinite(original_filtered)])
        # Upstream filters TPs with > but counts FP/FN with >=.
        assert np.count_nonzero(np.isposinf(original_filtered)) == np.count_nonzero(
            (sy >= 0.5) != gt
        )
        sources.append(gt)
        predictions.append(pred)
        dense_errors.append(err)
        hits_input.append(tp_err)
        ties["x"] += np.count_nonzero(sx == 0.5)
        ties["y_gt"] += np.count_nonzero((sy == 0.5) & gt)
        ties["y_non_gt"] += np.count_nonzero((sy == 0.5) & ~gt)
        for scores, mask, sink in [(sx, reverse, ious_x), (sy, gt, ious_y)]:
            pred_mask = scores > 0.5
            sink.append((pred_mask & mask).sum() / (pred_mask | mask).sum())
    np.testing.assert_array_equal(ious_x, load("iou1"))
    np.testing.assert_array_equal(ious_y, load("iou2"))
    gt = np.concatenate(sources)
    prediction = np.concatenate(predictions)
    err = np.concatenate(dense_errors)
    assert len(files) == 100 and gt.sum() == len(err) == 120931
    stats, (grid, geometry, partial) = measure(err, prediction, gt)
    accepted_errors = np.concatenate(hits_input)
    union = np.count_nonzero((prediction != -1) | gt)
    explicit = np.array([np.count_nonzero(accepted_errors <= t) / union for t in grid])
    np.testing.assert_array_equal(partial, explicit)
    explicit_auc = np.trapz(explicit, grid)
    original = np.load(upstream / "pck_all.npy")
    original_auc = np.trapz(original, grid)
    native_geometry = np.load(upstream / "pck.npy")
    native_grid = np.linspace(0, 0.25, len(native_geometry))
    np.testing.assert_array_equal(native_geometry, [np.mean(err <= t) for t in native_grid])
    stats.update(
        directions=len(files),
        miou_x=np.mean(ious_x),
        miou_y=np.mean(ious_y),
        upstream_native_geometry_auc=np.trapz(
            native_geometry, np.linspace(0, 1, len(native_geometry))
        ),
        upstream_overlap_auc=original_auc,
        explicit_union_auc=explicit_auc,
        abs_auc_diff=abs(original_auc - stats["partial_auc"]),
        max_pck_diff=np.max(np.abs(original - partial)),
        max_array_vs_formula_diff=np.max(np.abs(partial - explicit)),
        scores_equal_half_x=ties["x"],
        scores_equal_half_y_gt=ties["y_gt"],
        scores_equal_half_y_non_gt=ties["y_non_gt"],
        figure5_auc_times_100=81.27,
        abs_diff_to_figure5_times_100=abs(100 * original_auc - 81.27),
    )
    OUTPUT.mkdir(parents=True, exist_ok=True)
    with (OUTPUT / "summary.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, stats.keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerow(stats)
    series = dict(
        threshold=grid,
        published_geometry=geometry,
        upstream_overlap=original,
        partial_error_array=partial,
        partial_explicit_union=explicit,
    )
    with (ORACLES / "curves.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    for variant in "ABD":
        selected = [r for r in rows if r["matcher"] == "direct" and r["variant"] == variant]
        np.testing.assert_array_equal([float(r["threshold"]) for r in selected], grid)
        series["wacc0_" + variant] = np.array([float(r["partial_pck"]) for r in selected])
    with (OUTPUT / "curves.csv").open("w", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(series)
        writer.writerows(zip(*series.values(), strict=True))
    np.savetxt(
        OUTPUT / "upstream_native_geometry.csv",
        np.column_stack([native_grid, native_geometry]),
        delimiter=",",
        header="threshold,pck",
        comments="",
    )
    fig, ax = plt.subplots(figsize=(7.1, 4.6), layout="constrained")
    styles = [
        ("upstream_overlap", "Published · predicted source overlap", "#00786b", "-"),
        ("wacc0_A", "A · w_acc=0, accept all", "#586372", ":"),
        ("wacc0_B", "B · w_acc=0, GT source", "#925385", "--"),
        ("wacc0_D", "D · w_acc=0, GT source and target", "#ae561e", "-."),
    ]
    for key, label, color, style in styles:
        pck = series[key]
        ax.plot(
            grid,
            pck * 100,
            color=color,
            ls=style,
            lw=2.2,
            label=f"{label}  ({100*np.trapz(pck,grid):.2f})",
        )
    ax.set(
        title="PartialSMAL · Direct nearest-neighbor matching",
        xlabel="Geodesic distance threshold",
        ylabel="Partial PCK (% of source overlap union)",
        xlim=(0, 1),
        ylim=(0, 101),
    )
    ax.grid(alpha=0.22)
    ax.legend(loc="lower right", title="Overlap policy (AUC × 100)")
    fig.savefig(OUTPUT / "comparison.png", dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("upstream_results", type=Path)
    parser.add_argument("--maps", type=Path, default=Path("../data/PARTIALSMAL/test/maps"))
    args = parser.parse_args()
    verify(args.upstream_results, args.maps)
