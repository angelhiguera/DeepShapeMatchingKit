# Does E5 guidance improve fixed-budget DINO candidate retrieval?

Yes, on these 8,480 annotated validation queries. Prioritizing the E5-predicted region raised mean Recall@K by 7.14 percentage points over prioritizing all annotated vertices. Pooling that region with its immediate anatomical neighbors raised it by 10.41 points. Both gains held for each seed at the same candidate budget. The comparison with B isolates the additional benefit of E5 guidance after accounting for the fact that every ground-truth target in this cohort is annotated.

| DINO ranking | Seed 1234 | Seed 42 | Seed 2027 | Micro Recall@K (%) | Δ vs A (pp) | Δ vs B (pp) |
|---|---:|---:|---:|---:|---:|---:|
| A · all vertices | — | — | — | 49.41 | 0.00 | −5.80 |
| B · annotated first | — | — | — | 55.21 | +5.80 | 0.00 |
| C · predicted region first | 60.73% | 65.07% | 61.25% | 62.35 ± 2.37 | +12.94 ± 2.37 | +7.14 ± 2.37 |
| D · predicted region and neighbors first | 64.20% | 67.44% | 65.22% | 65.62 ± 1.66 | +16.21 ± 1.66 | +10.41 ± 1.66 |

A and B are fixed baselines, evaluated once, with 4,190 and 4,682 hits respectively. Each query occurrence has equal weight. For C and D, aggregate values give the mean and sample SD across the three original E5 seeds. Each paired difference is 100 times the mean of the query-level hit indicator minus the corresponding baseline hit indicator. The SD describes seed variation on this fixed cohort. The experiment measures whether the mapped vertex enters the candidate list. Its scope is candidate retrieval on this annotated population with reliable target labels available. Final matching accuracy and overlap performance require separate evaluation. [Per-seed hit counts and paired differences](per-seed.csv) · [Aggregate results](summary.csv)

## Query population and checks

The nine reserved validation pairs contain eight cross-identity pairs with 13,114 mapped source occurrences. Of these, 8,706 had a reliably annotated target correspondence. Requiring at least one annotated alternative category removed 226, leaving 8,480 queries in 15 directions. This includes 3,029 eligible queries without a reliable source annotation. We verified direction order, offsets, source indices and mapped target indices against the frozen within-region archive. We also verified the original endpoint region-correct decisions for every query and seed, using the prior tie convention for that check. [Frozen cohort](../within-region-retrieval/README.md) · [Per-direction coverage, target sizes and budgets](coverage.csv)

K ranged from 173 to 315 target vertices. Each method returned exactly K distinct candidates for every query. **Zero of 8,480 queries had |L| ≤ K**, the case in which B, C and D necessarily include every reliably annotated vertex. There were **zero exact ties** for E5's highest category score in each seed.

## Ranking rules

For each direction, Y contains every vertex of the target mesh, L contains its reliably annotated vertices, and U contains all other vertices. K is the ceiling of |Y| / 10. Within every tier, the evaluator sorts by decreasing DINO cosine similarity to the source vertex, breaking exact ties by increasing original target index. DINO and pre-attention E5 use the existing descriptor normalization, which converts individual vertex descriptors to float64 and normalizes them to unit length.

E5 scores each present target category by the mean cosine to its reliably annotated members, computed by dotting the normalized source descriptor with their mean normalized descriptor. The mean is used at its original length. The first maximal category in fixed order wins any exact tie. The order is head, neck, torso, hindquarters, foreleg, hind leg, tail. P contains the annotated vertices of the predicted category. P+ also includes the annotated vertices of its immediate neighbors. The undirected graph has edges head–neck, neck–torso, torso–hindquarters, hindquarters–tail, torso–foreleg and hindquarters–hind leg. Missing target categories contribute no vertices and create no new edges. [Fixed graph](../../../scripts/semantic_overlap/anatomy.py)

- **A** sorts Y as a single set.
- **B** sorts L, then U.
- **C** sorts P, then the remaining vertices in L, then U.
- **D** sorts P+ as one pooled set, then the remaining vertices in L, then U. A neighbor vertex can precede a vertex of the predicted category on DINO similarity.

Each method takes the first K vertices. Only after constructing the list does the evaluator check whether it contains the mapped target. Category selection uses the query descriptor and annotated target descriptors. Source annotations and the mapped target's identity and category play no part in constructing the tiers.

## Reproduction

Run from the repository root in the existing shape-matching evaluation environment with the frozen validation caches and original weights available.

```bash
OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 VECLIB_MAXIMUM_THREADS=2 \
  python -m scripts.semantic_overlap.descriptor_eval.fixed_budget_retrieval
```

The evaluator verifies the frozen outcome archive (SHA-256 `4ead84f7dbe84e3140a024dabe8d7ac50145600bccc24e45b74e9ba3037e6a0f`), validation manifest, maps, meshes, annotations and cached inputs. It loads the original files at `results/semantic_overlap/e5-full-anatomical/<seed>/step-15200.pth` in CPU inference mode, verifying the arm, seed, original training budget, saved update and SHA-256 against the historical run records. [Exact checkpoint hashes and tie counts](checkpoints.csv) · [Evaluator](../../../scripts/semantic_overlap/descriptor_eval/fixed_budget_retrieval.py)

The aligned archive contains direction names and offsets, source and mapped target vertex indices, fixed Boolean hit vectors A and B, and seed-specific hit vectors `C_<seed>` and `D_<seed>`. The `category_<seed>` and `tie_<seed>` vectors record each E5 prediction and its tie flag in the same order. [Aligned per-query outcomes](query-outcomes.npz)
