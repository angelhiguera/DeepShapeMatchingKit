# Does anatomical supervision transfer to unseen PartialSMAL species?

E5 had the highest anatomical retrieval accuracy on cougar, hippo and horse. Across eligible official test pairs, E5 reached **85.63%**, compared with **74.08% for DINO** and **66.04% for BCE-only E2**. The paired E5 − E2 gain was **19.59 ± 3.14 percentage points** on test and **23.02 points** on reserved validation.

The advantage depended on what had to be retrieved. DINO led within the correct anatomical region, with **46.22% Recall@10%** on test. E5 reached **29.07%** and E2 reached **30.63%**. When E5 supplied the region decision and DINO supplied the within-region ranking, **38.48%** of mapped queries succeeded on both tasks, compared with **29.47%** for DINO alone and **23.39%** for E5 alone. These three rates were computed on the same queries. [Aligned test outcomes](test/query-outcomes.npz) · [Paired differences by seed](paired-per-seed.csv)

![Validation and test category accuracy and within-region vertex recall](descriptor-comparison.png)

## Validation and test at 15,200 updates

Cells show **validation → official test**. Percentages use the original metric denominators. E2 and E5 are means across the three original seeds. DINO is one fixed measurement. The linked tables give test-minus-validation differences and sample SDs. [All endpoint comparisons](validation-vs-test.csv) · [Per-seed test scores and denominators](test/per-seed.csv) · [Mean and sample SD](summary.csv)

| Measurement | DINO | E2 | E5 |
|---|---:|---:|---:|
| Anatomical retrieval accuracy, category- and pair-balanced (%) | 70.29 → 74.08 | 61.11 → 66.04 | 84.13 → 85.63 |
| Region correct, within-region hit (%) | 22.09 → 29.47 | 14.11 → 21.57 | 17.54 → 23.39 |
| Region correct, within-region miss (%) | 35.27 → 36.22 | 50.07 → 50.87 | 59.50 → 58.15 |
| Region incorrect, within-region hit (%) | 14.62 → 16.75 | 7.35 → 9.06 | 5.75 → 5.68 |
| Region incorrect, within-region miss (%) | 28.02 → 17.57 | 28.47 → 18.50 | 17.21 → 12.78 |
| Within-region Recall@10% (%) | 36.71 → 46.22 | 21.45 → 30.63 | 23.29 → 29.07 |
| Correct GT target region on mapped queries (%) | 57.36 → 65.69 | 64.18 → 72.44 | 77.04 → 81.54 |
| One-hop errors among incorrect unique region predictions (%) | 54.48 → 40.55 | 54.75 → 47.54 | 81.84 → 59.63 |
| Within-region overlap AUROC | — | .686 → .723 | .710 → .728 |

E5’s within-region recall difference against E2 changed from **+1.84** points on validation to **−1.57 ± 1.60** on test. The E5-region/DINO-within joint success rose from **29.35%** on validation to **38.48 ± 0.38%** on test. Within-region overlap discrimination showed a smaller paired E5 advantage, **+0.0044 ± 0.0019 AUROC** on test versus **+0.0244** on validation. The test foreleg AUROCs were .579 for E2 and .570 for E5 across 14 groups. Hind-leg AUROCs were .703 and .709 across 12 groups. No test neck group met the overlap AUROC criteria. [Group scores by seed](test/overlap-groups.csv) · [Counts by category and species](test/overlap-category-coverage.csv)

### Fixed candidate budget

Each method returned exactly K = ceil(number of target vertices / 10). DINO’s cosine ranking is used within every tier. The test budget ranged from **198 to 328** across eligible directions. Zero eligible queries had at most K annotated targets in either split.

| Ranking | Validation Recall@K (%) | Test Recall@K (%) | Test Δ vs all targets (pp) | Test Δ vs annotated first (pp) |
|---|---:|---:|---:|---:|
| A · all targets | 49.41 | 61.04 | 0.00 | −4.16 |
| B · annotated first | 55.21 | 65.20 | +4.16 | 0.00 |
| C · E5 region first | 62.35 | 65.74 ± 0.40 | +4.70 | +0.55 |
| D · E5 region and one-hop neighbors first | 65.62 | 67.69 ± 0.32 | +6.65 | +2.49 |

The annotated-first baseline accounts for the fact that every eligible GT target is annotated. Relative to that baseline, pooling the predicted region with its graph neighbors gained **2.49 ± 0.32 points** on test versus **10.41 points** on validation. The gain concerns candidate inclusion at a fixed budget with target annotations available. [Paired summaries](paired-summary.csv) · [Budgets and coverage by direction](test/coverage.csv)

### Anatomical distance and consistency

| Model | Test distance 0 / 1 / 2 / 3 / 4, % of all mapped retrieval queries | Test distance 1 / 2 / 3 / 4, % of unique errors |
|---|---|---|
| DINO | 65.69 / 13.91 / 9.73 / 9.13 / 1.53 | 40.55 / 28.37 / 26.61 / 4.47 |
| E2 | 72.44 / 13.13 / 8.97 / 6.16 / 0.54 | 47.54 / 32.73 / 17.79 / 1.94 |
| E5 | 81.54 / 11.01 / 5.33 / 1.38 / 0.74 | 59.63 / 28.89 / 7.48 / 4.00 |

There were zero exact top-category ties across the evaluated representations on either split. A larger share of E5’s test errors fell one hop away than E2’s, although E5 also had a larger four-hop share among its remaining errors. E5’s most frequent directed confusions were hind leg → torso (15.3% of unique errors), head → neck (14.4%) and hind leg → hindquarters (12.4%). The leading confusions for E2 and DINO were hind leg → tail (13.5%) and head → neck (17.4%), respectively. [Ranked confusions by model and species](test/confusions-ranked.csv) · [Counts and denominators by seed](test/confusions-per-seed.csv)

Both endpoints had reliable annotations on **58,426 / 120,931** mapped test correspondences (48.31%), compared with **5,663 / 13,594** on validation (41.66%). Conditional on two reliable endpoints, the test percentages at distances 0 through 4 were **91.61 / 7.37 / 1.00 / 0.02 / 0.00**. Validation gave **92.04 / 7.42 / 0.55 / 0.00 / 0.00**. The most common test mismatches, counting both label orders, were hindquarters–hind leg (1,476), neck–torso (1,126) and torso–foreleg (871). Disagreement alone cannot determine which endpoint, if either, carries an incorrect label. [All mismatches](test/consistency-mismatches.csv) · [Directional counts](test/consistency-counts.csv)

## Species and coverage

Species means use the **source species** in each direction. For anatomical retrieval accuracy, eligible directions are still averaged within pair before averaging pairs in that species subset. A cross-species pair can therefore contribute to two species rows. Overall values are computed directly with the original weights.

| Source species | Balanced accuracy DINO / E2 / E5 (%) | Within-region recall DINO / E2 / E5 (%) | Fixed budget D − B (pp) | Overlap AUROC E2 / E5 | Agreement among reliably labeled endpoints (%) |
|---|---|---|---:|---|---:|
| Cougar | 72.09 / 64.23 / 87.37 | 54.51 / 32.83 / 32.39 | +4.21 | .769 / .788 | 93.59 |
| Hippo | 73.47 / 64.48 / 84.31 | 37.58 / 29.30 / 25.30 | +1.03 | .649 / .671 | 91.27 |
| Horse | 72.57 / 72.63 / 84.79 | 49.27 / 30.63 / 30.54 | +2.84 | .753 / .737 | 90.65 |

| Source population | Reliable / unique vertices | Balanced-accuracy pairs / directions / vertex queries | Mapped retrieval queries | Overlap groups (positive / negative vertices) |
|---|---:|---:|---:|---:|
| Validation | 30,822 / 44,698 | 6 / 11 / 9,811 | 8,480 | 21 (5,379 / 3,270) |
| Official test | 163,190 / 227,335 | 40 / 73 / 79,533 | 79,880 | 88 (37,347 / 16,693) |
| Cougar | 31,040 / 42,209 | 14 / 14 / 19,099 | 17,470 | 20 (8,897 / 3,323) |
| Hippo | 51,554 / 80,730 | 28 / 28 / 24,000 | 28,660 | 28 (11,741 / 5,027) |
| Horse | 80,596 / 104,396 | 31 / 31 / 36,434 | 33,750 | 40 (16,709 / 8,343) |

All 50 official test pairs were considered in both directions. Of 120,931 mapped query occurrences, 82,974 had an annotated GT target. Requiring at least two annotated target categories left 79,880 queries in 87 directions, including 23,476 without a reliable source annotation. The balanced accuracy population instead requires an eligible source label also present on the target. Cougar neck has zero eligible annotated vertices. Missing labels leave categories unavailable and do not establish anatomical absence. [Test coverage](test/coverage-summary.csv) · [Validation coverage](validation/coverage-summary.csv) · [Frozen categories by species](../official-test-anatomical/coverage.json)

## Protocol and reproduction

Only the original E2/E5 endpoint at 15,200 updates for seeds 1234, 42 and 2027 was used. The six checkpoint hashes were verified against historical receipts. Both splits used frozen DINO inputs, pre-attention DiffusionNet outputs for retrieval, and raw logits from the complete pair-conditioned network for overlap. Inference received geometry and DINO inputs without anatomical labels. The evaluator checked the frozen split manifests, mesh, map, vertex archive, annotation and feature-cache hashes. [Checkpoints](checkpoints.csv) · [Frozen test annotation commit](https://github.com/angelhiguera/DeepShapeMatchingKit/commit/a9c124d4684de59bd6993e4b24f8da1758534ed7)

- **Anatomical similarity.** Across different identities, normalize individual descriptors in float64. Predict the present target category with the largest mean cosine. Exact top ties are incorrect. Balance eligible source categories within direction, average eligible directions within pair, then weight pairs equally. [Original protocol](../anatomical-similarity/README.md)
- **Within-region retrieval and error severity.** Use the same mapped cross-identity queries for all models. Require an annotated GT target and an annotated alternative category. A within-region hit places the GT vertex in the first ceil(region size / 10) vertices of its true target region. Equal similarities favor smaller original vertex indices. Each query occurrence receives equal weight. For severity, use shortest paths on the original seven-node graph, report ties separately and condition the error distribution on unique wrong predictions. [Retrieval](../within-region-retrieval/README.md) · [Severity](../region-error-severity/README.md)
- **Fixed-budget retrieval.** Use the identical mapped retrieval cohort. A ranks all target vertices. B prioritizes reliable targets. C prioritizes the E5-predicted category, then other reliable targets, then unlabeled targets. D pools the predicted category and its present one-hop neighbors into a single first tier. Missing categories never contract the graph. Exact category ties use the first category in the frozen order. Stable DINO sorting within tiers favors smaller target indices on ties. [Original protocol](../fixed-budget-retrieval/README.md)
- **Within-region overlap.** Include every direction, including same-identity validation pairs. A source category needs a reliable target occurrence and both GT overlap classes among its reliable source vertices. Compute AUROC within each group using raw logits and half credit for ties, then weight groups equally. An empty subset has no AUROC. [Original protocol](../within-region-overlap/README.md)
- **Annotation consistency.** Across all directions, select mapped correspondences with reliable labels at both endpoints. Count graph distances with equal weight per mapped occurrence. [Original protocol](../annotation-consistency/README.md)

From the repository root, use the historical shape-matching environment and cached validation/test datasets:

```bash
export PYTHONPATH=. OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 VECLIB_MAXIMUM_THREADS=2
out=research-results/semantic-overlap/official-test-anatomical-diagnostics
python "$out/evaluate.py" validation test
python "$out/report.py"
python "$out/verify.py"
```

The verifier reproduced validation balanced accuracy for every model and seed, all mapped query identities and within-region decisions, all fixed-budget hits, graph-distance counts and confusions, all eligible group AUROCs and the annotation consistency results. It independently rederived the archived test query indices from the frozen maps and labels. The per-query archive records offsets, direction names, source and GT vertex IDs, true and predicted categories, the four-case decision flags and fixed-budget hits. In the seed tables, percentages and their differences use percent and percentage points, respectively. AUROC and its differences use the 0–1 scale. Fixed references appear once, and all SDs describe sample variation across the three seeds. [Verification receipt](verification.json) · [Evaluator](evaluate.py) · [Aggregation](report.py)

The official split had prior exposure through the historical pilot, overlap evaluation and correspondence retrieval evaluations. The anatomical annotations were frozen before these diagnostics and made from individual partials without maps, masks or model predictions; their anatomical correctness has not been independently validated. The endpoint and scoring protocols were fixed in advance for this analysis. Validation and test differ in species, cut geometry and annotation coverage. Split differences and three-seed SDs are descriptive, and repeated pairs and vertices are dependent. These results concern the annotated populations and do not identify physical limb instances. [Prior overlap evaluation](../official-test/README.md) · [Prior retrieval evaluation](../official-test-retrieval/README.md) · [Annotation protocol and limitations](../official-test-anatomical/README.md)
