# Region recognition and fine-grained vertex retrieval

On eight cross-identity validation pairs, E5 recognized the ground-truth target region more often than BCE-only E2 and also had higher mean within-region Recall@10% at both checkpoints. This comparison gives no evidence that adding anatomical supervision cost vertex discrimination relative to E2. Within E5, the two abilities did move in opposite directions over training. From 2,500 to 15,200 updates, correct-region predictions rose from 72.05% to 77.04%, while within-region recall fell from 25.22% to 23.29%. DINO had the highest within-region recall (36.71%) and the lowest correct-region rate (57.36%).

## Outcomes on the same 8,480 queries

Entries are percentages. E2 and E5 show the mean ± sample standard deviation over seeds 1234, 42 and 2027. DINO supplies one fixed measurement. The first four outcome columns partition the queries. Within-region recall is the sum of “both correct” and “within only.”

| Updates | Model | Both correct | Region only | Within only | Neither | Within-region Recall@10% |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Fixed | DINO | 22.09 | 35.27 | 14.62 | 28.02 | 36.71 |
| 2,500 | E2 | 13.24 ± 0.56 | 49.15 ± 2.12 | 7.76 ± 1.77 | 29.85 ± 2.04 | 20.99 ± 1.76 |
| 2,500 | E5 | 16.97 ± 2.57 | 55.09 ± 2.98 | 8.25 ± 0.82 | 19.70 ± 1.67 | 25.22 ± 2.28 |
| 15,200 | E2 | 14.11 ± 1.07 | 50.07 ± 5.11 | 7.35 ± 0.60 | 28.47 ± 5.31 | 21.45 ± 1.33 |
| 15,200 | E5 | 17.54 ± 3.11 | 59.50 ± 1.98 | 5.75 ± 0.58 | 17.21 ± 2.27 | 23.29 ± 2.58 |

![Four outcomes at 2,500 updates](outcomes-2500.png)

![Four outcomes at 15,200 updates](outcomes-15200.png)

## Complementarity

| Updates | DINO alone, both correct | E5 alone, both correct | E5 region + DINO within, both correct |
| ---: | ---: | ---: | ---: |
| 2,500 | 22.09% | 16.97% ± 2.57 | 27.46% ± 0.46 |
| 15,200 | 22.09% | 17.54% ± 3.11 | 29.35% ± 1.54 |

The joint calculation pairs each E5 seed’s region decision with DINO’s within-region retrieval on the identical query. It beat both standalone joint rates for each seed at each checkpoint. At 15,200 the combined gain was 7.26 percentage points over DINO alone and 11.81 over E5 alone. This is a diagnostic of complementary information on reliably annotated targets. Using it for retrieval would require target region labels at inference.

## Coverage and scoring

The frozen validation split contains nine pairs and 13,594 mapped source vertex occurrences across both directions. Excluding one same-identity pair (species and animal number shared) left 13,114 mapped occurrences. Of those, 8,706 mapped to a target vertex with a reliable category label. Requiring at least one other reliably annotated category in the target removed 226 more, leaving **8,480 queries in 15 directions across all eight cross-identity pairs**. Of the retained queries, **3,029 had no reliable source label**. Every eligible occurrence has equal weight. The results describe five reserved identities and include uncertainty in the frozen visual annotations. Seed SDs describe variation on this fixed population. [Direction-level coverage](coverage.csv)

For each source descriptor we use its mapped target vertex’s annotation as the ground-truth category. Each candidate category is scored by its mean cosine across all reliably annotated target vertices of that category. Descriptors are individually unit-normalized in float64. An exact tie for the highest category score counts as an incorrect region prediction. Independently of that prediction, we rank all reliably labelled target vertices of the true category by descending cosine, breaking exact ties by increasing original vertex index. A within-region hit places the mapped target in the first ceil(category vertex count / 10) positions. Each category pool includes all its annotated vertices on the target mesh, including disconnected parts and vertices outside mapped overlap.

## Reproduction

Run from the repository root in the shape-matching environment. The evaluator reads only the reserved validation inventory and original E2/E5 weights. It checks the frozen manifest, geometry, both directional maps, annotation files, vertex archives, validation caches and all 12 checkpoint hashes, confirms stored update numbers and extracts the pre-attention descriptors in CPU inference mode. An independent calculation using archived DINO and endpoint E2 fields (seed 1234) reproduced both decisions for every query.

```bash
OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 VECLIB_MAXIMUM_THREADS=2 MPLBACKEND=Agg \
  python -m scripts.semantic_overlap.descriptor_eval.within_region
```

[Per-seed results and checkpoint hashes](per-seed.csv) · [Means and sample SDs](summary.csv) · [Query-level outcomes](query-outcomes.npz) · [Previous anatomical retrieval protocol](../anatomical-similarity/README.md)

The NPZ stores source and mapped target indices in a common order. Slice them with consecutive `offsets` for the corresponding source–target pair in `direction_names`. Each representation array gives two Boolean columns in that same order, region correct and within-region hit. The intersection of E5’s first column and DINO’s second column reproduces the combined result.
