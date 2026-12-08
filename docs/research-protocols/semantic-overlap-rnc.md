# Semantic supervision for overlap prediction (experiment 1)

## Question and control

Does group-wise language-guided supervision improve overlap prediction on PartialSMAL?
Compare the same DINO + DiffusionNet + bidirectional cross-attention + MLP network
with BCE alone and BCE plus group-wise RnC. Keep data, initialization, training
budget and evaluation fixed. This is a DPFM-inspired overlap-only network, not an
exact reproduction of DPFM or UniMatch.

## Source and adaptation

[UniMatch](https://arxiv.org/html/2602.19112v1), equations (4)-(6), uses
language embedding ranks across semantic regions. The supplementary material
describes PartField (eight parts for animals), front/back mask renders, GPT-5
part naming and FG-CLIP text embeddings. We retain the existing per-vertex
768-dimensional DINO input instead of introducing SD-DINO or new matching losses.

The auxiliary loss is applied to descriptors **before** cross-attention.
For each source vertex and target region, its numerator sums exponentiated
feature similarities over all vertices in the region. The denominator includes
all target regions with language similarity less than or equal to that of
the reference region. The loss is averaged over regions and source anchors.
The implementation uses logsumexp for numerical stability.

Adaptation choices: cosine feature similarity and cosine language-distance
ranking, initial temperature 0.1, near-tie tolerance 1e-6 and symmetric averaging
of both shape directions. These are not claimed to be the authors' exact
hyperparameters. Group sums (not means) intentionally preserve the published
formula and thus may favor larger regions. Chunking limits the size of
individual similarity computations but does not eliminate quadratic
pairwise work or guarantee bounded backward memory.

## Proposed annotation contract

For each annotated training mesh, store:
- region_ids: int64 [N], original vertex order; -1 denotes unlabelled vertices;
- text_embeddings: float32 [K,L], one row per local region;
- provenance: mesh identifier, segmentation and text encoder version, labels.

Local region IDs need not agree across shapes. Unlabelled vertices are excluded
only from the RnC auxiliary loss, not from the BCE overlap loss. A mesh with no
valid annotation raises an explicit error in the RnC implementation. Semantic
annotations must never be required by the network's inference forward method.

## Status

- Implemented: loss, pair-conditioned overlap head, network wrapper.
- CPU component tests: brute-force comparison, finite gradients, permutation
  invariance, semantic rank and tie handling, bidirectional head shapes and gradients.
- Pending: dataset annotation loader/preprocessing, training and evaluation
  entrypoints, real mesh integration tests, GPU profiling, actual experiments.
- Evaluate overlap IoU, balanced accuracy, precision and recall on held-out
  shapes; keep the test set out of hyperparameter selection. Optionally compare
  downstream matching with the previously trained matching checkpoint fixed.

Run component tests from the repository root:

    python tests/test_semantic_overlap_components.py
