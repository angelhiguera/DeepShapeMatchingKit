# Do anatomical descriptors localize the matching vertex?

The four frozen descriptor families retrieve from the full target mesh. Direct error uses the first neighbor. Recall measures how often the true target survives a given candidate budget. Values below pool all mapped source queries across both directions of the nine validation pairs.

| Descriptor | Normalized geodesic error | Exact NN | 1% recall | 5% recall | 10% recall | 25% recall | 50% recall | 100% recall |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| DINO | 0.42954 | 0.85% | 11.84% | 33.96% | 50.04% | 73.55% | 89.34% | 100.00% |
| EchoMatch | 0.02451 | 25.31% | 92.61% | 99.23% | 99.79% | 99.95% | 100.00% | 100.00% |
| E2 | 0.30756 | 0.37% | 7.80% | 30.70% | 48.87% | 74.17% | 90.57% | 100.00% |
| E3 | 0.24741 | 0.46% | 11.51% | 37.25% | 54.77% | 79.84% | 93.03% | 100.00% |

Across 13,594 queries, E3 improved retention over E2 at each candidate budget below 100%. Direct error fell on six of nine pairs. Top-10% retention rose on five of nine. Exact first-neighbor accuracy remained below 0.5% for both overlap models. The evidence supports better coarse localization for E3 on this split. The published EchoMatch descriptor gives substantially more precise matches.

![Recall by candidate budget](recall.png)

## Shared-anchor similarity maps

The star marks the source vertex. The ring marks its ground-truth target in each projection. Face color is the mean of its three vertices’ cosine similarities on the same scale across all panels. The ranks use all target vertices in 3D.

![Similarity across four descriptors](similarity-heatmaps.png)

The four anatomical locations were identified visually on the unlabeled silhouettes. Within each indicated local area, the examples were selected to show relatively good and poor E3 ranks. These illustrations are outcome-selected. The aggregate statistics include every mapped query.

[Directional results](per-direction.csv) · [Per-pair results](per-pair.csv) · [Anchor IDs and ranks](visual-anchors.json) · [Protocol](protocol.md)
