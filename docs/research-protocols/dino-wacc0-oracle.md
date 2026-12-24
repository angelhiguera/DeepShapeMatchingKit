# Ground-truth overlap oracle on PartialSMAL

## Research question

Does access to perfect overlap information improve
matching accuracy when keeping the learned features
and the EchoMatch architecture unchanged?

## Training

We use the original EchoMatch architecture from commit
c4236ff769c7b3b2cfc3a4ee26252ff8ea2f7eea.

The overlap prediction module is retained, but its
loss weight is set to zero.

- DINO input features: 768 dimensions
- Learned descriptors: 128 dimensions
- Functional map size: 50 x 50
- Functional map loss weight: 1
- Overlap loss weight: 0
- Self and cross InfoNCE weights: 0.1
- Pruning strategy: f2_only
- Seed: 1234
- Training epochs: 198
- Training iterations: 60,192
- Evaluated checkpoint: 60,000 iterations

GT overlap is used during training to mask Y's
descriptors before computing the functional map.

Training job: 29353256.

## Inference experiments

All variants use exactly the same trained checkpoint
and learned descriptors.

We evaluate four configurations:

### A. Baseline

No overlap information is used to compute matching.

### B. GT feature pruning

Y's descriptors outside the GT overlap are set to
zero before computing the functional map.

### C. GT candidate restriction

The nearest-neighbor search from Y to X is restricted
to vertices belonging to the GT overlap region of X.

This is evaluated for both direct descriptor matching
and functional map-based matching.

### D. GT pruning and candidate restriction

Both B and C are applied.

The GT overlap masks are obtained from the test
dataset, not from the overlap prediction module.

## Results

Mean geodesic error on PartialSMAL:

| Inference configuration | Pointwise | FMap |
|---|---:|---:|
| Baseline | 0.0475 | 0.0771 |
| GT feature pruning | 0.0475 | 0.0769 |
| GT candidate restriction | 0.0410 | 0.0615 |
| GT pruning + restriction | 0.0410 | 0.0621 |

Candidate restriction reduces the geodesic error by:

- Direct pointwise matching: 13.68%
- Functional map-based matching: 20.23%

All variants are evaluated on the same ground-truth
correspondences. Candidate restriction does not
change the evaluation set.

## Interpretation

GT feature pruning alone does not substantially
improve matching accuracy.

However, using GT overlap to restrict the candidate
correspondences consistently improves the results
for both matching approaches in this experiment.

These results demonstrate the potential benefit of
perfect overlap information at the correspondence
selection stage. They do not establish that improved
overlap prediction necessarily improves functional
map estimation itself.

The experiment evaluates matching accuracy, not
the rejection of unmatched query vertices.

## Reproduction

Training:

    python train.py \
      --opt options/echo_match/train/echo_match_psmal_dino.yaml \
      --override options/echo_match/overrides/wacc0.yaml

Evaluation:

    python test.py \
      --opt options/echo_match/test/echo_match_psmal_dino.yaml \
      --override options/echo_match/overrides/wacc0_oracle.yaml

The evaluation requires the trained 60000.pth
checkpoint at the path specified in the override.

## Geometry-only PCK for direct matching

We compare the original `point` and `point_oracle_restricted` maps on the
official test set. For each annotated Y vertex, both variants measure the
target-mesh geodesic distance from its prediction to the same annotated X
vertex. Only the NN candidate set changes. Every annotation contributes one
observation to each pooled curve, including annotations whose target lies
outside the reverse-direction X mask.

Figure 5 in EchoMatch includes overlap-prediction mistakes as infinite
geodesic errors. This checkpoint was trained with zero weight on overlap
supervision. Here the denominator contains only annotated correspondences,
and the overlap head contributes no penalties. The resulting AUC measures
matching geometry and should be compared within this experiment.
[EchoMatch, Figure 5 and §5.4](https://xieyizheng.com/media/papers/echomatch/echo_match_paper.pdf#page=6)

At each threshold `t = k / 100`, for integers `k = 0, …, 99`, PCK is the
fraction of individual errors less than or equal to `t`. EchoMatch integrates
these fractions by the trapezoidal rule on the actual thresholds. Thus the
last sample is 0.99 and a perfect curve has area 0.99. Both plots label the
full-grid AUC multiplied by 100. The zoom uses the same samples through 0.10.

Marvin job `29668441` used one A40 and the 60,000-update checkpoint with
SHA-256 `e32ad53516aaa870652e47b60fff3b53f3bb13c76d616ca98009a0879ec6ae8d`.
Both error arrays cover the same 120,931 annotations in all 100 directions.
Checking the archived source and target indices against the official test maps
confirmed that all 161 annotations outside the reverse overlap mask were retained.

| Direct matcher | Mean geodesic error | Geometry-only AUC | PCK at 0.05 | PCK at 0.10 |
| --- | ---: | ---: | ---: | ---: |
| `point` | 0.047518 | 0.942814 | 77.45% | 93.38% |
| `point_oracle_restricted` | 0.040989 | 0.949064 | 78.87% | 94.50% |

Restricting candidates to the GT overlap of X reduced the pooled mean error
by 13.74% using unrounded errors (the earlier 13.68% used four-decimal means).
The gain in full-grid AUC was 0.006250. At a geodesic threshold of 0.05,
the restriction brought another 1.42 percentage points of correspondences
within tolerance.

![Geometry-only PCK across the EchoMatch threshold grid](../../research-results/dino-wacc0-oracle-pck/pck.png)

![The same curves at thresholds from 0 to 0.10](../../research-results/dino-wacc0-oracle-pck/pck_zoom.png)

To reproduce from the repository root with the original checkpoint and test
caches on Marvin, run:

```sh
MPLBACKEND=Agg python -m scripts.evaluate_oracle_pck
```

The [individual error archive](../../research-results/dino-wacc0-oracle-pck/geodesic_errors.npz)
stores both error arrays in the same order. For row `i` of `directions`
(source Y, target X), slice all arrays with `offsets[i]:offsets[i+1]`.
`source_vertex` and `gt_target_vertex` give original mesh indices.
`gt_target_in_mask` records reverse-mask membership for that annotation.
The [curve CSV](../../research-results/dino-wacc0-oracle-pck/pck.csv) stores
fractions, and the [summary](../../research-results/dino-wacc0-oracle-pck/summary.csv)
stores unscaled AUC.

## Partial matching with privileged overlap

This experiment asks three separate questions. Does refusing a match on an
unmatched source vertex improve partial matching? Does restricting the target
search improve the geometry of an accepted match? Once both extraction masks
are fixed, does masking the descriptors supplied to the functional-map solver
improve its estimate?

Marvin job `29670093` used the SHA-256-verified 60,000-update checkpoint above
on one A40. The feature extractor ran once per shape in each direction in
evaluation mode. The official cached descriptors, spectral operators and
target geodesic distances were used throughout. The evaluation bypasses the
overlap prediction head. All conclusions below concern GT oracles on this
checkpoint.

### Scoring partial maps

A map has one entry per vertex of Y. A nonnegative entry is an original vertex
index on X, and −1 rejects the query. A true positive (TP) accepts a source
with a GT correspondence, regardless of its target error. Geometry-only PCK
counts how many of the 120,931 annotated queries have target geodesic error
at most the threshold and divides by 120,931. All methods accepted every
annotated query. Partial PCK uses the same numerator and divides by the
number of sources in the union of predicted and GT overlap, TP + FP + FN.
False positives and false negatives therefore contribute infinite error to
partial PCK. True negatives contribute nothing. Mean geodesic error always
refers to the actual errors on the annotated queries.

Both curves pool observations from all 100 directions before applying the
EchoMatch grid and trapezoidal integration described above. Each per-pair
CSV row pools the two directions of one unordered pair. The primary metrics
weight individual observations, so larger pairs can contribute more.

### Experiment 1 · Source rejection and target restriction

A accepts every Y and searches all X. B uses the same search and rejects
non-overlapping Y. C accepts every Y and searches only overlapping X.
D combines the X restriction with GT source rejection. The direct matcher
uses the original L2-normalized descriptors. The spectral matcher fits one
unmasked functional map and searches in its original spectral embeddings.
Restricted NN indices are mapped back to the original X vertex numbering.

| Variant | Direct mean error | Direct geometry AUC | Direct partial AUC | FMap mean error | FMap geometry AUC | FMap partial AUC |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| A | 0.047518 | 0.942814 | 0.449000 | 0.077090 | 0.913077 | 0.434838 |
| B | 0.047518 | 0.942814 | 0.942814 | 0.077090 | 0.913077 | 0.913077 |
| C | 0.040989 | 0.949064 | 0.451976 | 0.061507 | 0.928504 | 0.442185 |
| D | 0.040989 | 0.949064 | 0.949064 | 0.061507 | 0.928504 | 0.928504 |

| Source acceptance policy | TP | FP | FN | TN | Source IoU |
| --- | ---: | ---: | ---: | ---: | ---: |
| Accept all (A, C) | 120,931 | 133,001 | 0 | 0 | 0.476234 |
| GT overlap (B, D and all E variants) | 120,931 | 0 | 0 | 133,001 | 1.000000 |

**Source rejection.** A → B changes only the denominator. The pooled overlap
proportion is `r = 120931 / 253932 = 0.4762337948742183`. Accepting all Y
forces partial PCK to equal geometry-only PCK times this proportion. We
verified this identity at all 100 thresholds and for the integrated AUC for
both A and C, for each matcher. A/B and C/D had identical target indices on
every GT query, identical individual errors, and identical geometry-only
curves. With GT rejection, partial PCK equals geometry-only PCK.

**Target restriction.** At fixed source acceptance (A → C or B → D), pooled
geometry error fell by 13.74% for direct NN and 20.21% for spectral NN.
With perfect acceptance, the partial AUC increases were 0.006250 and
0.015427, respectively. All 161 annotations whose true X vertex was
unavailable under target restriction contributed their actual errors.

**Combined intervention.** A → D raised partial AUC by 0.500064 for direct
NN and 0.493666 for spectral NN. The much larger A → B contribution comes
from correctly rejecting 133,001 unmatched queries. The smaller B → D
contribution comes from changed target predictions on the same accepted queries.

![Direct NN partial PCK](../../research-results/dino-wacc0-partial-matching/direct_extraction.png)
[Direct NN, thresholds 0–0.10](../../research-results/dino-wacc0-partial-matching/direct_extraction_zoom.png)

![Functional-map NN partial PCK](../../research-results/dino-wacc0-partial-matching/fmap_extraction.png)
[Functional-map NN, thresholds 0–0.10](../../research-results/dino-wacc0-partial-matching/fmap_extraction_zoom.png)

### Experiment 2 · Masking descriptors before functional-map estimation

Every row uses D's target candidates and accepted queries. E1 zeros the raw
learned descriptor rows outside overlap on X, E2 on Y, and E3 on both
meshes. Masking precedes the original mass-weighted spectral projection.
Each fit uses the full meshes, eigenfunctions, eigenvalues, solver and
regularization from the original experiment. Since acceptance is perfect,
the geometry and partial curves coincide at every threshold.

| Solver input | Mean geodesic error | Geometry and partial AUC | Relative error reduction vs D |
| --- | ---: | ---: | ---: |
| D · Original descriptors | 0.061507 | 0.928504 | 0.000% |
| E1 · Mask X | 0.061577 | 0.928440 | −0.114% |
| E2 · Mask Y | 0.062092 | 0.927916 | −0.951% |
| E3 · Mask X and Y | 0.062142 | 0.927863 | −1.032% |

D had the lowest pooled error. E2 reproduced the historical Y-pruned,
target-restricted value of 0.0621 at its reported precision. In this
controlled comparison, zeroing descriptor rows in the fit added no pooled
accuracy benefit beyond using overlap during pointwise extraction.

![Descriptor-masking comparison](../../research-results/dino-wacc0-partial-matching/fmap_estimation.png)
[Descriptor masking, thresholds 0–0.10](../../research-results/dino-wacc0-partial-matching/fmap_estimation_zoom.png)

Marvin reporting job `29670124` checked the invariants and historical
means. No candidate set was empty. Both direct error arrays reproduced
the previous archive exactly. We independently compared the saved map
acceptances against the official forward maps and checked restricted
destinations against the reverse maps in all 100 directions. Recounting
threshold hits from the error archive reproduced all 2,200 curve values
and all 22 AUCs. Pooling the 50 unordered-pair rows recovered the global
acceptance counts and geometry means for each variant.

### Reproducing and reading the outputs

From the repository root with the original test caches and checkpoint, run:

```sh
MPLBACKEND=Agg python -m scripts.evaluate_partial_matching
MPLBACKEND=Agg python -m scripts.report_partial_matching
```

The [map archive](../../research-results/dino-wacc0-partial-matching/maps.npz)
stores all source vertices. The [error archive](../../research-results/dino-wacc0-partial-matching/errors.npz)
stores the annotated queries. Both have a `directions` array of (Y, X) names.
For direction `i`, use the slice `offsets[i]:offsets[i+1]` from the archive
being read. Keys such as `direct_A` and `fmap_E2` identify the variant.
The error archive includes the original source and GT target vertex indices
and the reverse-mask membership of each GT target. Functional-map D is shared
between experiments. The reporting command regenerates the tables and plots
from these archives without inference.

[Summary and acceptance counts](../../research-results/dino-wacc0-partial-matching/summary.csv) ·
[Per-pair metrics](../../research-results/dino-wacc0-partial-matching/per_pair.csv) ·
[Both PCK curves at every threshold](../../research-results/dino-wacc0-partial-matching/curves.csv)

## Verification against the published EchoMatch baseline

**Our Partial PCK matched the authors’ evaluator at every Figure 5 threshold
on the published PartialSMAL DINO checkpoint.** Marvin job `29686886` ran
the unmodified `test.py` from the authors’ initial EchoMatch release,
`ecad048af3c6d76201d81e8c998aa621e6a11422`, on one A40. Its test config
loads `checkpoints/echo_match/echo_match_psmal_dino.pth`, SHA-256
`acbe75fd2091980fb9628f4458b118287af5639e11f05023c1af42a69849fe59`.
We used the official test data and cached DINO features, the released overlap
predictor, and its original direct descriptor NN point maps from Y to X.
[Authors’ evaluation revision](https://github.com/vikiehm/echo-match/tree/ecad048af3c6d76201d81e8c998aa621e6a11422)

| Published checkpoint, 100 directions | Result |
| --- | ---: |
| Mean target geodesic error on all 120,931 annotated queries | 0.049341177 |
| Mean mask IoU on X / Y (directional IoUs averaged separately) | 0.847479 / 0.847479 |
| Geometry-only AUC on thresholds 0.00–0.99 | 0.940832127 |
| Native geometry-only AUC on the release’s 40-point 0–0.25 grid, normalized by grid width | 0.829980924 |
| Original overlap-aware AUC on thresholds 0.00–0.99 | 0.8127911383979263 |
| Our infinite-error AUC / explicit union AUC | 0.8127911383979263 / 0.8127911383979263 |
| Absolute AUC difference / maximum absolute PCK difference from original | 0 / 0 |

**False-negative verification.** The metric replay consumed the original
run’s saved NN maps, overlap scores and dense geodesic errors in dataset
order. We marked sources with scores at most 0.5 as −1. Geometry-only scoring
uses the dense NN errors on all GT queries, including subsequently rejected
queries. Partial scoring keeps those errors only for accepted GT sources and
adds one infinity for each FP and FN. No geodesic lookup uses a rejection
sentinel. Across 253,932 source vertices we counted 109,248 TP, 6,766 FP,
11,683 FN and 126,235 TN. The pooled source acceptance IoU was 0.855525.

We independently divided the number of true-positive errors at or below
each threshold by the pooled union size of 127,697. This gave the same 100
values as the infinite-error array and the original saved `pck_all.npy`.
All three AUCs integrate those fractions by the trapezoidal rule from 0.00
through 0.99. The release filters correct accepts with `score > 0.5` but
counts mismatches with `score >= 0.5`. We found zero exact ties on X and
zero on both GT-positive and GT-negative vertices of Y. That difference in
comparators had no effect here. Exact 0.5 scores on another dataset can
make the release disagree with strict-threshold union counting.

**Paper comparison.** Figure 5 prints 81.27 for PartialSMAL. The unmodified
release produced 81.27911384 (AUC × 100), an absolute difference of
0.00911384 on that scale. It rounds to 81.28 at two decimals. A separate
run of DeepShapeMatchingKit upstream revision
`15d14bbc957bd06e355e78c9b2b4bd955d0c2eeb` (job `29686834`) produced
byte-identical NN maps, X/Y scores, geodesic errors and overlap-aware PCK.
The metric replay and the score-threshold convention account for none of
the paper-label gap. Truncation would yield 81.27, but the paper does not
establish how its legend was formatted or supply the original per-vertex
predictions to identify the cause. The zero curve difference reported above
is measured against the release’s numerical output.
[Paper, Figure 5 and §5.4](https://xieyizheng.com/media/papers/echomatch/echo_match_paper_reduced.pdf#page=6)

![Direct NN partial PCK for the published predictor and three w_acc=0 extraction policies](../../research-results/echomatch-metric-verification/comparison.png)

The plotted AUC × 100 values are 81.28 for the published predictor, 44.90
for w_acc=0 A (accept all), 94.28 for B (GT Y), and 94.91 for D (GT Y and
X). The published curve uses learned overlap and different model weights.
Only the A/B/D curves share the oracle checkpoint.

To reproduce, run `python test.py --opt options/echo_match/test/echo_match_psmal_dino.yaml`
at the authors’ revision with the official test caches. From this experiment
branch, run the following against that run’s result directory and the same
test maps. This step reads the saved predictions and existing A/B/D curves.

```sh
MPLBACKEND=Agg python -m scripts.verify_echomatch_metric \
  /path/to/echo-match/results/echo_match/echo_match_psmal_dino50_ \
  --maps ../data/PARTIALSMAL/test/maps
```

[Verification summary](../../research-results/echomatch-metric-verification/summary.csv) ·
[Geometry, overlap-aware and oracle curves on the Figure 5 grid](../../research-results/echomatch-metric-verification/curves.csv) ·
[Release-native geometry-only curve](../../research-results/echomatch-metric-verification/upstream_native_geometry.csv)
