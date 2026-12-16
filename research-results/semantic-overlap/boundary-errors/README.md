# How far do overlap errors extend from the ground-truth boundary?

Both models have their highest error rates at boundary endpoints. On the non-overlap side, false positives fall steadily with distance, reaching 1.87% for E2 and 2.58% for E5 in the farthest quartile. On the overlap side, misses persist well into the interior. False negatives rise again in Q3 and remain at 15.03% for E2 and 13.97% for E5 in Q4.

E5 has a lower mean false-negative rate in every bin. At boundary endpoints this accompanies a higher false-positive rate (44.95% versus 40.18%). Both models retain the same broad distance pattern. The roughly one-point difference in far-interior misses is small relative to the seed variation. These are descriptive results for three training seeds on the same nine pairs.

![False-positive and false-negative rates versus signed mesh-graph distance for E2 and E5](signed-distance-errors.png)

| Absolute normalized distance | GT negatives | E2 false positives | E5 false positives | GT positives | E2 false negatives | E5 false negatives |
|---|---:|---:|---:|---:|---:|---:|
| Boundary endpoints (0) | 1,188 | 40.18 ± 4.51 | 44.95 ± 1.94 | 1,218 | 53.75 ± 5.46 | 49.26 ± 1.03 |
| Q1 (0, 0.1268] | 5,591 | 27.43 ± 2.47 | 29.47 ± 3.10 | 4,982 | 37.82 ± 7.39 | 34.96 ± 0.38 |
| Q2 (0.1268, 0.2680] | 6,950 | 13.86 ± 4.58 | 13.75 ± 1.29 | 3,623 | 20.84 ± 6.76 | 16.22 ± 1.28 |
| Q3 (0.2680, 0.4443] | 9,119 | 7.77 ± 3.21 | 6.56 ± 0.78 | 1,454 | 30.74 ± 7.41 | 27.21 ± 8.46 |
| Q4 (0.4443, 1.1496] | 8,256 | 1.87 ± 0.11 | 2.58 ± 0.17 | 2,317 | 15.03 ± 9.66 | 13.97 ± 5.80 |
| Unreachable | 0 | — | — | 0 | — | — |

Rates are percentages, reported as mean ± sample SD across seeds 1234, 42 and 2027. Limits in the table are rounded. Each run pools error counts and vertex counts within a GT class and bin across all directions. Thus meshes contribute in proportion to the vertices they supply to that bin. Q3 on the overlap side, for example, has only 1,454 vertices. Spatially neighboring vertices and the two directions of a pair share information. The seed SD measures training variability on this fixed cohort, with no vertex-level independence assumption or statistical significance claim. [Full-precision bin limits and summaries](summary.csv) · [Per-seed counts and rates](per-seed.csv)

## Population and distances

All nine reserved pairs contribute both directions, including the same-identity pair and vertices without anatomical annotations. Each source mesh uses its partner-specific frozen binary overlap mask. Both endpoints of every original triangle edge crossing between opposite labels are boundary vertices. The evaluator assigns each unique undirected mesh edge its Euclidean length and runs multi-source Dijkstra from all boundary vertices. It divides each shortest-path length by the square root of the total triangle surface area of that directional mesh. Paths follow the mesh edges in the original geometry. A vertex with no path to a boundary receives infinite distance and a separate coverage and error row for its class.

Distances on GT negatives receive a minus sign. GT positives receive a plus sign. Endpoints enter separate negative-class and positive-class zero bins. Before evaluating any model, the script pools finite, nonzero absolute distances across both classes and all directions, then computes their quartiles with linear interpolation. Both classes use the same cuts. The figure places each point at its class-specific median signed distance in the bin. The 18 directional meshes each have one connected component with reachable boundary vertices. The unreachable error rates are undefined because both denominators are zero. [Component-level coverage](component-coverage.csv)

## Reproduction and verification

Run from the repository root in the shape-matching evaluation environment with the frozen validation caches and original checkpoints available.

```bash
PYTHONPATH=. OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 VECLIB_MAXIMUM_THREADS=2 \
  python research-results/semantic-overlap/boundary-errors/analyze.py
```

The analysis calls the viewer's shared pair loader and CPU inference functions. All six original 15,200-update checkpoint hashes, model IDs, seeds and saved update numbers were verified against the historical records. The strict positive threshold is logit > 0, equivalent here to the exported sigmoid probability > 0.5. Every rerun reproduced its archived directional IoU and predicted-positive fraction exactly, with binary cross-entropy within the viewer's tolerance. A separate shortest-path calculation from the viewer's exported geometry, boundary edges and seed-1234 probabilities reproduced the vertex and error counts for every bin and class for both models. [Analysis script](analyze.py) · [Checkpoint hashes](checkpoints.csv) · [Original viewer protocol](../overlap-error-viewer/README.md)
