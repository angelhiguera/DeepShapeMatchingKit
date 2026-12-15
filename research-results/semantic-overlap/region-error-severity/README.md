# How far are region prediction errors from the true anatomy?

At the original 15,200-update endpoint, E5 recognized the correct region for 77.04% of eligible validation queries, compared with 64.18% for BCE-only E2 and 57.36% for DINO. **When E5 was wrong, 81.84% of its predictions were immediate neighbors of the true region** in the anatomical graph. This share was 54.75% for E2 and 54.48% for DINO. E5 had a higher share of adjacent errors than both comparisons for each of the three seeds. Distance-three predictions accounted for 4.43% of E5 errors, 16.52% of E2 errors and 21.60% of DINO errors.

![Anatomical graph distance distribution on all eligible queries and on incorrect predictions](region-error-distances.png)

Each query has equal weight within a run. Bars show percentages for fixed DINO and mean percentages for E2 and E5 across seeds 1234, 42 and 2027. Whiskers show one sample standard deviation across seeds.

| Population | Model | Distance 0 | Distance 1 | Distance 2 | Distance 3 | Distance 4 |
|---|---|---:|---:|---:|---:|---:|
| All queries | DINO | 57.36% | 23.23% | 10.20% | 9.21% | 0% |
| All queries | E2 | 64.18% | 19.33% | 10.33% | 6.16% | 0% |
| All queries | E5 | 77.04% | 18.71% | 3.24% | 1.01% | 0% |
| Wrong region only | DINO | — | 54.48% | 23.92% | 21.60% | 0% |
| Wrong region only | E2 | — | 54.75% | 28.73% | 16.52% | 0% |
| Wrong region only | E5 | — | 81.84% | 13.73% | 4.43% | 0% |

**Exact prediction ties** occurred on 0 of 8,480 queries in each of the seven evaluations. The all-query denominator includes ties. A tie counts as an incorrect decision in the original experiment and has no single predicted category, so it receives no distance and is excluded from directed confusions and conditional percentages. DINO made 3,616 region errors. In seed order 1234, 42 and 2027, E2 made 2,972, 2,591 and 3,549 errors, and E5 made 2,108, 1,673 and 2,060. Conditional percentages use each run’s own error count before averaging across seeds.

## Most frequent directed confusions

Each cell gives the true → predicted category and its percentage of that model’s errors. The three pairs per model are ranked by total count across its runs. Percentages are means of the per-run shares. E5’s most frequent confusion, hindquarters → tail, accounted for nearly a quarter of its errors.

| Model | First | Second | Third |
|---|---|---|---|
| DINO | head → neck (19.58%) | hindquarters → torso (14.88%) | hind leg → torso (10.79%) |
| E2 | torso → hind leg (13.65%) | head → neck (11.70%) | hindquarters → tail (10.98%) |
| E5 | hindquarters → tail (24.15%) | foreleg → torso (14.55%) | hindquarters → torso (7.24%) |

## Population and reproduction

The analysis uses exactly the 8,480 saved query occurrences in 15 eligible directions across eight cross-identity validation pairs. Each mapped target vertex has a reliable category and its mesh has at least one annotated alternative. The source vertex can be unlabeled. Each prediction maximizes mean cosine similarity over the reliably annotated vertices of each candidate target category, using individually normalized pre-attention descriptors. Distance counts unit edges along a shortest path in the full seven-category anatomical graph, including intermediate categories with no annotation on that target. The resulting distances describe category-level mistakes on the annotated validation population. They do not measure vertex localization error or physical separation on a mesh. [Frozen population and coverage](../within-region-retrieval/README.md) · [Graph definition](../../../scripts/semantic_overlap/anatomy.py)

Run from the repository root with the original local checkpoints, validation data and cached descriptors in the project evaluation environment.

```bash
OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 VECLIB_MAXIMUM_THREADS=2 MPLBACKEND=Agg \
  python -m scripts.semantic_overlap.descriptor_eval.region_error_severity
```

The evaluator verifies the frozen population archive and all six historical checkpoint hashes, checks direction order, offsets and vertex indices, and reproduces every archived region-correct decision before summarizing. [Analysis script](../../../scripts/semantic_overlap/descriptor_eval/region_error_severity.py) · [Per-seed distance counts, percentages and hashes](distances-per-seed.csv) · [Distance means and SDs](distances-summary.csv) · [Per-seed directed confusions](confusions-per-seed.csv) · [Top confusions with SDs](top-confusions.csv)
