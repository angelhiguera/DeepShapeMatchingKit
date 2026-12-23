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
