"""Correspondence-weighted summaries of the six direct matching variants."""

import csv
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


VARIANTS = "ABCDEF"


def mask_counts(mask_x, mask_y, corr_x, corr_y):
    return dict(correspondences=len(corr_y), target_candidates=int(mask_x.sum()),
                source_queries=int(mask_y.sum()),
                gt_targets_excluded=int(np.count_nonzero(~mask_x[corr_x].astype(bool))),
                gt_queries_excluded=int(np.count_nonzero(~mask_y[corr_y].astype(bool))))


def write_csv(path, rows):
    with open(path, 'w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys(), lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


def pooled(rows, variant):
    return np.average([r[variant] for r in rows], weights=[r['correspondences'] for r in rows])


def write_report(folder, directions):
    folder = Path(folder)
    groups = defaultdict(list)
    for row in directions:
        groups[tuple(sorted((row['source_y'], row['target_x'])))].append(row)

    pairs = []
    for (a, b), rows in sorted(groups.items()):
        if len(rows) != 2 or {r['source_y'] for r in rows} != {a, b}:
            raise ValueError(f"Expected both directions for {a} and {b}")
        pairs.append(dict(shape_a=a, shape_b=b, correspondences=sum(r['correspondences'] for r in rows),
                          **{v: pooled(rows, v) for v in VARIANTS}))
    write_csv(folder / 'directions.csv', directions)
    write_csv(folder / 'pairs.csv', pairs)

    means = {v: pooled(directions, v) for v in VARIANTS}
    summary = []
    reference = {'A': '0.0475', 'B': '0.0410'}
    for v, mean in means.items():
        row = dict(variant=v, mean_geodesic_error=mean)
        for base in 'AB':
            row[f'reduction_pct_vs_{base}'] = 100 * (1 - mean / means[base])
            diff = np.array([p[v] - p[base] for p in pairs])
            for label, count in [('improved', diff < 0), ('worsened', diff > 0), ('tied', diff == 0)]:
                row[f'pairs_{label}_vs_{base}'] = int(count.sum())
        row['original_reported'] = reference.get(v, '')
        row['reproduced_at_reported_precision'] = (f'{mean:.4f}' == reference[v]) if v in reference else ''
        summary.append(row)
    write_csv(folder / 'summary.csv', summary)

    fig, ax = plt.subplots(figsize=(8, 4))
    labels = ['A\nNN', 'B\nNN X', 'C\nDual', 'D\nDual X', 'E\nDual Y', 'F\nDual X+Y']
    ax.bar(labels, list(means.values()), color=['#536678'] * 2 + ['#177677'] * 4)
    ax.set_ylabel('Mean geodesic error')
    ax.set_title('PartialSMAL official test · direct correspondence')
    fig.tight_layout()
    fig.savefig(folder / 'comparison.png', dpi=180)
    plt.close(fig)
