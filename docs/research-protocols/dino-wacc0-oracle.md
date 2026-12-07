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
