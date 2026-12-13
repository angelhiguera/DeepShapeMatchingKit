# Frozen descriptor protocol

The question is whether overlap-trained DiffusionNet descriptors retain the corresponding vertex in a small local search set. E2 and E3 use the seed-1234 step-15,200 checkpoints from the [fixed-budget experiment](../anatomical-expanded-15200/README.md). Their frozen per-vertex representations are the outputs of the feature extractor before pair cross-attention, exactly where anatomical RnC was applied. The comparison uses the original cached DINO vertex features and the published PartialSMAL DINO EchoMatch feature extractor. All networks run in evaluation mode with gradients disabled. Overlap logits are exported separately for the [candidate restriction experiment](../anatomical-echomatch/protocol.md). Extraction checks the frozen geometry and map hashes. It removes correspondence and mask metadata before passing geometry and cached features to the networks.

Each of the nine pairs contributes both original directed maps. A map named `source_target.vts` contains one zero-based target vertex index per source vertex, with −1 marking an unmapped query. This is the repository's `second → first` convention. For each primary map the export checks the raw valid indices and values against both correspondence arrays returned by the existing loader. Scoring independently loads both directions. The original source-to-target orientation is preserved, including many-to-one targets. All methods use every mapped source vertex and the entire target mesh as the initial search space. No anatomical annotations enter inference or scoring.

For each family, unit-normalized descriptors are compared using double-precision cosine similarity. Higher scores rank first, with original target index breaking exact ties. The unrestricted EchoMatch result is checked against the repository's Euclidean `nn_query(target, source)` applied to the same unit vectors. For candidate budgets of 1, 5, 10, 25, 50 and 100 percent, K is rounded upwards independently on each target. Recall@K is the fraction of scored source queries whose ground-truth target has rank at most K.

The target geodesic matrix uses the repository’s mesh edge shortest-path implementation. We divide distances by the square root of the target partial mesh’s surface area. The original evaluator indexes this matrix by ground-truth and predicted vertices. All 18 meshes have connected geometry and finite distances. The headline error is a mean over queries, matching the original evaluator’s concatenation of per-query errors. The same weighting applies within each undirected pair. The normalized values depend on this area convention and the validation cohort.

The published EchoMatch training protocol uses the official PartialSMAL training inventory, which contains these validation identities. Its role and provenance are documented in the [matcher protocol](../anatomical-echomatch/protocol.md). E2 and E3 excluded all five validation identities from fitting. These descriptor comparisons use a single training seed and nine pairs. Anatomical naming in the illustrative figures is visual, and the expanded training annotations have no independent anatomical accuracy verification.

The local CPU export reproduced the original A40 thresholded overlap IoU on all 36 arm-by-mask checks. [Endpoint parity](endpoint-parity.csv) · [Frozen checkpoint hashes](checkpoint-hashes.json)

## Reproduction

Run from the repository root in the existing shape-matching environment. The local execution used the frozen official training meshes and maps, the existing DINO and diffusion operator caches for the 18 validation meshes, and the original local checkpoint copies. `train` below is the directory containing the shapes, maps and those caches. The working directory for intermediate fields and distances is ignored by Git.

```bash
work=results/semantic_overlap/descriptor-eval
mkdir -p "$work/dist"
python -m scripts.semantic_overlap.descriptor_eval.extract \
  --train "$work/train" --weights results/semantic_overlap/anatomical-expanded-15200 \
  --echo checkpoints/echo_match/echo_match_psmal_dino.pth --out "$work/fields" --device cpu
python -m scripts.semantic_overlap.descriptor_eval.score distances
python -m scripts.semantic_overlap.descriptor_eval.score score
python -m scripts.semantic_overlap.descriptor_eval.report_matches
```

The score script reads maps and geometry from the existing local `results/semantic_overlap/upstream-partialsmal/PARTIALSMAL/train` mirror. The extraction output directory must be empty on a fresh run.
