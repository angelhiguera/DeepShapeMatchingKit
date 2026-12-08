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

## Annotation contract

For each annotated training mesh, store:
- region_ids: int64 [N], original vertex order; -1 denotes unlabelled vertices;
- text_embeddings: float32 [K,L], one row per local region;
- provenance: mesh identifier, segmentation and text encoder version, labels.

Local region IDs need not agree across shapes. Unlabelled vertices are excluded
only from the RnC auxiliary loss, not from the BCE overlap loss. A mesh with no
valid annotation raises an explicit error in the RnC implementation. Semantic
annotations must never be required by the network's inference forward method.
The optional loader reads one NPZ per training mesh, named <shape_name>.npz,
from ../data/PARTIALSMAL/semantic_annotations/train. Only region_ids and
text_embeddings are consumed; retain provenance separately. Vertex ordering
must be preserved by the preprocessing; shape length validation alone cannot
prove vertex identity.

## Status

- Implemented: loss, pair-conditioned overlap head, network wrapper, overlap-only model integrated with the existing trainer, optional annotation loader, BCE and BCE+RnC train/test configurations.
- CPU component tests passed on Marvin (Python 3.10.8, PyTorch 2.3.0+cu121, 3/3): brute-force comparison, finite gradients, permutation
  invariance, semantic rank and tie handling, bidirectional head shapes and gradients.
- Pending: generating semantic annotations, real mesh integration tests, GPU profiling, actual experiments.
- Evaluate overlap IoU, balanced accuracy, precision and recall on held-out
  shapes; keep the test set out of hyperparameter selection. Optionally compare
  downstream matching with the previously trained matching checkpoint fixed.

Run component tests from the repository root:

    python tests/test_semantic_overlap_components.py

## Training and evaluation

BCE is the average of unweighted binary cross-entropy with logits over the
two directional overlap masks. RnC adds a weighted auxiliary loss only
during training. The starting RnC weight is 0.1 (an unvalidated choice).

Both configurations use seed 1234, batch size 1, 50 epochs (15,200 iterations
for 304 training pairs), AdamW (learning rate 0.001, weight decay 0.01),
StepLR (25 epochs, gamma 0.5). These are our initial fixed-budget settings.
Only the final training-set diagnostic is run; it is not held-out validation.
The final checkpoint is evaluated separately on the official test split.
Do not tune hyperparameters or select checkpoints using that test split.
If tuning is necessary, establish a separate training-derived validation split
with disjoint underlying shape identities first.

From the repository root:

    python train.py --opt options/semantic_overlap/train/semantic_overlap_psmal_bce.yaml
    test -s experiments/semantic_overlap/semantic_overlap_psmal_bce/models/final.pth
    python test.py --opt options/semantic_overlap/test/semantic_overlap_psmal_bce.yaml

For RnC, replace bce by rnc in those commands after generating the annotations.
Both test configurations omit annotations entirely.

Metrics: macro-average over directional masks (two per listed pair), threshold
probability > 0.5; positive-class IoU, balanced accuracy (mean recall over
classes present in GT), precision and recall. Undefined precision or recall
is set to zero; empty prediction and GT has IoU 1. No GT mask is used as
a network input; it is used only for loss and evaluation.

No functional map or InfoNCE loss is used by this experiment. Downstream
matching is a separate, pending evaluation with the old matching model fixed.
