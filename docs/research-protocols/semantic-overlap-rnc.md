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

## Local partial-mesh rendering pilot

From the repository root, render to a fresh directory. On macOS VTK requires
access to a working OpenGL context even for offscreen rendering.

```sh
demo="$HOME/shape-rendering/exp_results"
mesh="$demo/partfield_features/partialsmal_demo/input_cuts_0_cow_02_0.ply"
labels="$demo/clustering/partialsmal_demo/cluster_out/cuts_0_cow_02_0_08.npy"
"$HOME/shape-rendering/.venv/bin/python" scripts/semantic_overlap/render_multiview.py \
  --mesh "$mesh" --labels "$labels" --out results/semantic_overlap/cow_k8_verified \
  --up-axis=-y --size 768 --max-views 3 --min-pixels 256 --min-fraction 0.05
```

The previous cow sheet used positive Y up. Negative Y places the hooves below
the torso in the lateral views. This is a dataset coordinate convention
validated on one partial mesh. Arbitrarily rotated inputs need a known up axis.
Each orthographic camera centers the projected bounds with a 10% span allowance.
The manifest records focal points, parallel scales, positions and up vectors.

Following the foreground-area criterion in UniMatch section 6.1, a region
qualifies at 5% of the projected object, with an additional 256-pixel floor at
the pilot resolution. The greedy selector first maximizes newly qualified
regions, then the sum of improvements in each region's best qualified pixel
count relative to its best count across all candidates. Enumeration order
breaks ties. The budget permits additional views that improve existing evidence.
If nothing qualifies it retains one global view and marks all regions uncovered.
The pixel floor is configurable when changing resolution. [UniMatch](https://arxiv.org/html/2602.19112v1#A1.SS1)

On cuts_0_cow_02_0 (2,807 vertices, 5,352 faces) the selector chose views
15, 22 and 14 among 26 candidates. View 15 covered seven regions. View 22
added PartField ID 3586 with 2,085 pixels (5.98% of foreground). View 14
improved detail for several already covered regions. The oblique view 22 is
nearly edge-on to the partial surface and is best read alongside the lateral
context. All eight regions had qualifying evidence. All 24 selected-view
highlights had visible pixels. The exact ID masks and RGB silhouettes agreed
in all 26 views, with clear borders. An independent orthographic triangle
intersection check agreed with the mask region at 2,049 sampled foreground
pixels. This checks PartField PLY indexing only.

Use selected_views.png for global context and metadata.json to look up each
target image, camera, coverage flag and original ID. The RGBs and highlights
are full resolution. Background mask value is zero. Positive mask values index
the manifest's region array starting at one. Use the region naming prompt in
[scripts/semantic_overlap/annotation_prompt.md](../../scripts/semantic_overlap/annotation_prompt.md).

## Exporting a reviewed training annotation

Run the following in a Python environment with NumPy, trimesh, torch and the
FG-CLIP-compatible transformers release. Supply the original dataset OFF and
the reviewed response with caller provenance. Set FGCLIP_REVISION to the full
commit SHA of the original FG-CLIP base checkpoint shared by the experiment.

```sh
python scripts/semantic_overlap/export_annotation.py --off "$ORIGINAL_OFF" \
  --ply "$mesh" --labels "$labels" --metadata results/semantic_overlap/cow_k8_verified/metadata.json \
  --annotation "$REVIEWED_JSON" --encoder-revision "$FGCLIP_REVISION" --out "$ANNOTATIONS_TRAIN"
```

The exporter checks the input hashes and requires corresponding vertex rows
(up to translation and a uniform positive scale, tolerance 1e-6 of maximum
extent) and identical triangle index rows. Other transforms or reorderings need
a verified mapping before transfer. At each original OFF vertex, incident face
areas vote by PartField ID. A tie selects the smallest original ID. Vertices
with zero incident area or an unnamed winning region receive -1. Compact rows
follow sorted original IDs, even when two names coincide. Unnamed rows are zero
and have no associated labelled vertices. FG-CLIP encodes short names using
its 77-token short-caption path and L2-normalized float32 vectors.
[FG-CLIP model card](https://huggingface.co/qihoo360/fg-clip-base/blob/main/README.md)

Each shape-name NPZ includes the loader's two arrays, original per-face IDs,
the original ID for every embedding row, and JSON provenance. The cow pilot below exercises the complete path.

## Reviewed cow annotation and integration result

The local OFF is `~/shape-rendering/cuts_0_cow_02.off`. All 2,807 vertex rows
match the PLY after translation and positive uniform scaling (PLY/OFF scale
1.833287, maximum normalized coordinate discrepancy 2.94e-8). All 5,352
triangle index triples match elementwise, including corner order. The
training loader independently read the OFF via Open3D and returned the same
vertex positions (after float32 conversion) and exactly the same faces.

UniMatch uses GPT-5 on masked renders, omits masks below 5% of object pixels,
and aggregates the view predictions back onto the surface. Its supplement
describes front and back views and eight candidate parts for animals. Here
PartField operates directly on the partial mesh. We retain eight regions and
the 5% threshold, add an absolute pixel floor, and select up to three cameras.
Small visible masks remain available as context. Each named region needs a
qualifying view. One response combines evidence across views by original
PartField ID, so no projection or vote over inferred 2D names is needed.
This pilot used Codex visual inspection and user review in chat. No service
key was set in the checked OpenAI, Azure OpenAI, Anthropic or Gemini environment
variables. The optional API path has not been live-tested.
[UniMatch, sections 3.1 and 6.1–6.2](https://arxiv.org/html/2602.19112v1)

| Original PartField ID | Reviewed label | Original faces | Assigned vertices |
|---:|---|---:|---:|
| 369 | torso | 499 | 275 |
| 1562 | tail | 680 | 350 |
| 2567 | head | 1,278 | 690 |
| 3555 | hindquarters | 773 | 398 |
| 3586 | ear | 464 | 236 |
| 4002 | hind leg | 754 | 376 |
| 4335 | foreleg | 567 | 287 |
| 5074 | hind leg | 337 | 195 |

The original clustering commit is unknown. The manifest identifies the exact
face-label array and PLY by SHA-256. The NPZ contains the unmodified
`face_partfield_ids`, area-voted `vertex_partfield_ids`, sorted `partfield_ids`,
training `region_ids`, and `text_embeddings`. All vertices have labels.
The repeated hind-leg name gives the two distinct embedding rows the same vector.

From the project root, prepare or import an annotation with the following
commands. The packet contains prompt.txt, one global sheet, eight highlight
sheets for this cow, and hashes. For manual ChatGPT annotation, attach all PNGs
and paste prompt.txt. Supply the provenance of the actual review. For API
annotation, the optional `query` subcommand accepts the same metadata and
packet plus `--model` and `--response`. Its response remains a draft until import.

```sh
run=results/semantic_overlap
meta="$run/cow_k8_verified/metadata.json"
renderpy="$HOME/shape-rendering/.venv/bin/python"
interface=scripts/semantic_overlap/annotate_regions.py
"$renderpy" "$interface" prepare --metadata "$meta" --packet "$run/cow_packet"
"$renderpy" "$interface" import --metadata "$meta" --packet "$run/cow_packet" \
  --response "$run/cow_response.json" --annotator "$REVIEWER" \
  --segmentation-version "$PARTFIELD_PROVENANCE" --out "$run/cow_reviewed.json"
```

The local encoder environment uses Python 3.11, torch 2.15.0, torchvision
0.29.2, transformers 4.46.3 and einops 0.8.2. The checkpoint revision is
`454d76372c2cf5eb48fa0d871fd0534481484d97` and the model.safetensors SHA-256 is
`e42fdf108f56292277be193a5531a63d7b817541dbd6c250f8294b3fc76d8ab1`.
Export ran offline after downloading that snapshot. The resulting 8 × 512
float32 embedding matrix has unit-norm rows.

```sh
encoder="$run/encoder-env/bin/python"
off="$HOME/shape-rendering/cuts_0_cow_02.off"
ann="$run/semantic_annotations/train"
HF_HOME="$PWD/$run/fgclip" HF_HUB_OFFLINE=1 "$encoder" scripts/semantic_overlap/export_annotation.py \
  --off "$off" --ply "$mesh" --labels "$labels" --metadata "$meta" \
  --annotation "$run/cow_reviewed.json" --encoder-revision 454d76372c2cf5eb48fa0d871fd0534481484d97 --out "$ann"
PYTHONPATH=. "$encoder" scripts/semantic_overlap/verify_annotation.py \
  --off "$off" --archive "$ann/cuts_0_cow_02.npz" --ply "$mesh" --labels "$labels"
```

On this Mac the Open3D wheel required
`DYLD_FALLBACK_LIBRARY_PATH=/opt/anaconda3/pkgs/libusb-1.0.29-hbc156a2_0/lib`
for the verification command. The check builds a temporary identity map for
one real cow, reads both sides through SemanticPartialSMALDataset and compares
the loaded tensors to the source files. With seeded 16-channel random vertex
descriptors across all 2,807 vertices, symmetric Group-wise RnC returned
1.519881. Backpropagation gave finite gradient norms of 0.002778 and
0.002724. This is an integration check. Generalization across shapes and
the effect on overlap prediction remain open experimental questions.

Exported pilot NPZ SHA-256:
`b9bfe2bed3201003001a2a4515c63dfde30e86d26073fc679ecd5fb7b7026cf0`.

## Ten-mesh training pilot, 8 December 2026

The public PartialSMAL training checkout was pinned at
`589b7710d0187583b413acb78e36b70bbf0051ef`. Its cow OFF matched the original
Marvin download byte for byte. The selector verified the lengths and index
ranges of all 304 directional maps, both directions of 152 pairs, 754 available
OFFs and 255 referenced meshes. The [manifest](manifests/partialsmal-pilot.json)
records file hashes, species, cut identifiers, mesh sizes and directional
overlap. Re-running the selector produced byte-identical JSON.
[PartialSMAL source](https://github.com/vikiehm/gc-ppsm/tree/589b7710d0187583b413acb78e36b70bbf0051ef/PARTIALSMAL/train)

The selector adds whole pairs, prioritizing the reviewed cow, distinct species,
vertex-count terciles, cut identifiers, directional overlap bins and then
additional internal pairs. Lexicographic pair order breaks ties. Mesh size and
map overlap are proxies for different aspects of partiality. Neither estimates
the fraction of a complete animal present. The ten selected training shapes
span all five species referenced by training maps, all three size bins and five distinct pairs. Directional overlap ranges from 8.45% to 76.76%.

| Training pair | Vertices |
|---|---|
| cuts_0_cow_02 × cuts_22_dog_05 | 2,807 × 2,676 |
| cuts_10_wolf_01 × cuts_18_fox_04 | 2,426 × 2,432 |
| cuts_11_lion_04 × cuts_8_fox_02 | 2,888 × 2,176 |
| cuts_12_cow_04 × cuts_7_dog_05 | 1,989 × 3,395 |
| cuts_13_cow_07 × cuts_21_dog_09 | 2,883 × 2,348 |

### Running and resuming

Set the paths below from the Mac project root. For a new pilot deployment use
a new experiment directory. Keep generated meshes, tensors, renders, reports
and environments in the ignored results area. The checked-in manifest can
also be regenerated directly against the official train folder on Marvin.

```bash
run=results/semantic_overlap
pilot="$run/pilot"
scripts=scripts/semantic_overlap
manifest=docs/research-protocols/manifests/partialsmal-pilot.json
renderpy="$HOME/shape-rendering/.venv/bin/python"
"$renderpy" "$scripts/select_pilot.py" --train "$run/upstream-partialsmal/PARTIALSMAL/train" \
    --out "$manifest" --budget 10

host=s23ahigu_hpc@marvin
sock="/tmp/semantic-pilot-marvin-$(id -u).sock"
remote=/lustre/scratch/data/s23ahigu_hpc-echomatch/semantic-pilot-v1
transport="ssh -S $sock"
# For a fresh pilot directory; an existing completed run can be read directly.
ssh -S "$sock" "$host" "mkdir -p '$remote/tools'"
rsync --ignore-existing -a -e "$transport" "$scripts/partfield_batch.py" "$scripts/export_annotation.py" \
    "$scripts/partfield_pilot.sbatch" "$manifest" "$host:$remote/tools/"
ssh -S "$sock" "$host" "cd '$remote/tools' && sbatch partfield_pilot.sbatch '$remote/partfield' '$remote/tools/partialsmal-pilot.json'"
# Once the small pilot job completes:
mkdir -p "$pilot/bundles" "$pilot/reviews" "$pilot/annotations"
rsync -a --ignore-existing -e "$transport" "$host:$remote/partfield/bundles/" "$pilot/bundles/"
bash "$scripts/pilot_mac.sh" prepare
# Import each reviewed response through annotate_regions.py import as above.
bash "$scripts/pilot_mac.sh" export
bash "$scripts/pilot_mac.sh" audit
```

The Marvin wrapper reuses the installed demo configuration and checkpoint,
leaves preprocessing/remeshing off, batches mesh inference, and runs adjacency
option 0 agglomeration through level 12. It verifies the indexed OBJ conversion,
processed PLY geometry, finite 448-column feature arrays and all 12 clustering
levels. Only original OFFs, processed PLYs, level-8 face labels and provenance
enter the transfer directory. Per-stage errors and timings are recorded in
events.jsonl and the SLURM output. A fresh attempt can reuse valid features
and hash-checked completed bundles. Configuration or source mismatches require
a separate output directory. The original cow uses its existing verified
bundle and NPZ. Its 2026-12-08 afternoon run predates recording the checkpoint
hash, so its original provenance retains that uncertainty.

The Mac batch checks bundle hashes against the manifest and performs an
independent ordered OFF/PLY check. Render and packet receipts include hashes
of inputs, code and outputs. A second prepare pass validated the receipts and
reused the evidence. The export path validates the reviewed packet hash, keeps
one FG-CLIP model loaded across shapes, and stamps numerical geometry check
results into new NPZs. Both raw face and raw vertex segmentations survive
masking of uncertain vertices for training. A full completeness audit iterates
all mesh references with `pilot_mac.sh audit --all-required`; a pilot audit
checks only selected shapes. A separate manifest budget of 255 can enumerate
the full training inventory for a future approved run.

For a compact evidence archive, run `retain_evidence.py --render DIR --packet
DIR --review FILE --out NEW.zip`. It verifies input hashes and the ZIP CRC and
retains selected RGBs, exact masks, all highlights, visibility matrices, packet,
review and metadata. The cow archive tested at 2.0 MiB. This makes it possible
to keep only selected evidence in long-term storage. Originals and prior
results are preserved.

### Geometry and annotation evidence

PartField SLURM job 29561582 completed in 59 seconds on an NVIDIA A40 using
Python 3.10.8, torch 2.4.0+cu124 and NumPy 2.2.6. Inference for nine meshes
took 16.0 seconds in one process. Clustering, validating and publishing each
mesh took 2.85–3.21 seconds. The tracked PartField tree was clean at
`373025dbd283bb44cc4a6dc78c99994dbc91de32`. The SHA-256 of
model_objaverse.ckpt was
`463efc8a3afd3913142aa025e0125c00f16ef452b8de6a132ebe32bbe7877ee4`.
The nine new meshes passed both ordering checks, with maximum coordinate
discrepancy at most 5.02e-8 of maximum extent. Local rendering, packet creation
and validation took 2.51–3.70 seconds per new mesh on the M4 Mac.

Negative Y produced upright legs in the informative lateral views across the
five species inspected. Some selected oblique or axial views collapse the
silhouette. The rear-only dog and wolf, diagonally cut cow and
head-cropped fox expose different failure modes. Regions on the wolf split
the hindquarters several ways. The fox includes a region spanning disconnected
patches. The diagonal cow has a tiny candidate with insufficient support.
Views that clear a pixel threshold can still provide inadequate anatomical
context. Full packets allow inspection from the other selected directions.
Repeated names and explicit abstentions remain essential for the pilot.

### VLM choice and scale budget

All three options can consume the same PNGs, prompt, source ID schema and
review import. Before choosing one, compare its frozen predictions to these
reviewed regions, including label consistency, false naming of uncertain
regions, small-part performance and reviewer corrections. Save model and
processor revisions, decoding settings, backend version, packet hash and raw
outputs. No paid request was made or research packet sent to an external API.

| Option | Resource and cost basis | Pilot question |
|---|---|---|
| Commercial vision API | One request per mesh with up to nine sheets. For illustration, at 10,000 billed input tokens and 1,000 output tokens per mesh, the published GPT-5 reference rates imply $5.74 for 255, excluding retries. Actual image token usage, model availability and rates require measurement and approval. | Closest to the published naming procedure. Compare ambiguous-region behavior and validate JSON. [GPT-5 model card](https://developers.openai.com/api/docs/models/gpt-5) |
| Local Mac | Apple M4 with 24 GB unified memory. A 4-bit MLX Qwen2.5-VL-7B checkpoint is available. Seven billion 4-bit weights alone require roughly 3.5 GB before vision, runtime and image-context overhead. No per-request service charge. | Measure peak memory and latency with nine sheets and inspect small regions at the actual image resolution. [MLX model](https://huggingface.co/mlx-community/Qwen2.5-VL-7B-Instruct-4bit) |
| Marvin | A pinned Qwen2.5-VL-7B in BF16 has roughly 14 GB of language weights before runtime and image context. Run in an isolated experiment environment on an allocated GPU, account for queue time and allocated GPU-hours. | Benchmark the same packet and decoding settings against the Mac and human-reviewed labels before committing a GPU allocation. [Official model card](https://huggingface.co/Qwen/Qwen2.5-VL-7B-Instruct) |

Extrapolating the nine new examples to 255 gives about 20 minutes of PartField
inference and per-mesh clustering combined, before queueing, startup, failures
and larger meshes. Local rendering and packet preparation project to about
12 minutes. At observed sizes the small input bundles project to about 72 MiB
and the full local render/packet work area to roughly 1.34 GiB. Scale annotation
would involve up to 2,040 region decisions. Reviewer time, agreement and VLM
throughput have not been benchmarked. These are pilot-based estimates.

The [Marvin operations record](manifests/marvin-pilot-operations.md) identifies remote commands, new artifacts, and the original Lightning log location.

## 11 December 2026 · A2–A5 and B1–B5 pilot measurements

See the [master roadmap](../research-roadmap.md) for hypotheses and future
comparisons. The results below use only the official training split. The eight
original PartField regions per shape are frozen as K8-v1. The user approved
the nine proposals, including all twelve abstentions, before encoding. The
[version manifest](manifests/partialsmal-k8-reviewed-v1.json) records the exact
review, evidence views, provenance and archive digest for each mesh.

### A2 · Coverage and data loading

| Shape | Labelled / total original vertices | Coverage | Excluded original PartField IDs |
|---|---:|---:|---|
| cuts_0_cow_02 | 2807 / 2807 | 100% | — |
| cuts_10_wolf_01 | 2112 / 2426 | 87.06% | 63 ambiguous |
| cuts_11_lion_04 | 2888 / 2888 | 100% | — |
| cuts_12_cow_04 | 1627 / 1989 | 81.80% | 614 insufficient visibility, 854 ambiguous |
| cuts_13_cow_07 | 2431 / 2883 | 84.32% | 1738 insufficient visibility |
| cuts_18_fox_04 | 1673 / 2432 | 68.79% | 193, 417, 1063 ambiguous |
| cuts_21_dog_09 | 1309 / 2348 | 55.75% | 791, 1018, 2914 ambiguous |
| cuts_22_dog_05 | 2676 / 2676 | 100% | — |
| cuts_7_dog_05 | 3395 / 3395 | 100% | — |
| cuts_8_fox_02 | 1602 / 2176 | 73.62% | 538, 3747 ambiguous |

All ten NPZ archives passed the provenance/geometry audit. The production
SemanticPartialSMALDataset loaded both sides of all ten actual directional
maps locally. Region IDs and embeddings matched the archives elementwise.
All 26,020 vertices retain BCE targets; 22,520 receive RnC supervision (86.55%).
The global audit found 10 valid annotations among 255 required meshes. It
returned incomplete as expected. Nine new exports used the same pinned
FG-CLIP as the previously reviewed cow. No external VLM calls were made.

### A3 · Real training-path smoke test

Marvin job 29592124 used the cuts_13_cow_07 → cuts_21_dog_09 map and its reverse,
real GT masks, cached DINO [1,N,768], cached DiffusionNet operators, descriptors
[1,N,128], logits [1,N] and [8,512] embedding tables. The smoke-test seed and
optimizer settings came from the existing RnC configuration. Both meshes
contain unlabelled vertices. BCE was 0.660642, RnC 1.424192 and the combined
loss 0.803062. RnC alone produced extractor gradient norm 7.893995; the combined
backward pass had finite gradients and AdamW changed extractor parameters.
Annotation-free inference succeeded after the step. Peak allocated CUDA memory
was 261.02 MiB on an A40; the synchronized instrumented step took 0.4975 s,
including the independent RnC gradient check. The full script's measured
interval was 1.279 s and the SLURM allocation elapsed in 21 s. These losses
are initialization diagnostics. The held-out overlap hypothesis is untested.

### A4 · Actual language rankings

The 13 distinct approved strings gave a 13 × 13 cosine matrix. Foreleg has
cosine 0.909 with leg and 0.710 with hind leg. Hind leg ranks leg (0.785),
hindquarters (0.747) and tail (0.722) above foreleg. Paw's closest distinct
pilot name is ear (0.665), followed by hind leg (0.655). Head–ear is 0.804.
The student sees ranks between available regions in each pair, so the global
vocabulary order is a diagnostic of what rankings a pair can impose. Separate
probes for neck and shoulder, absent from the annotations, give neck–head
0.824 and shoulder–neck 0.760. The probe strings were never assigned to vertices.

### B1–B3, B5 · Dense features on real maps

We retrieved all ten existing 448-dimensional face feature arrays (91,122,688
bytes) and checked the same-run PLY hash against each ordered bundle. Face
counts, dimensions and finite values were checked. Each vertex receives the
area-weighted sum of its incident face descriptors, followed by L2
normalization. A hash binds each tensor to its companion PLY in the analysis
inventory. Row identity relies on PartField's face-ordered sampling and
export contract. The cow's original software provenance remains as previously
recorded. The implementation uses contrastive learning with multi-scale part
proposals; the paper describes cross-shape properties as emergent. It does
not establish invariance to cropping in this dataset. [PartField](https://arxiv.org/html/2504.11451v1)

All three dense representations used the same 2,516 query instances across
ten directions of five cross-species training pairs. Per direction, sample
up to 256 true overlap vertices without replacement, seed 1234. Search the
entire target. Compare GT with a uniformly drawn different vertex and the
strongest non-GT negative sharing the GT target's reviewed name when available.
The hardest-negative mean uses only eligible anchors. Semantic retrieval asks
whether the NN has the same reviewed name as the true target. Compute target
edge-graph shortest path error divided by square root of target surface area.
This approximates surface geodesics and has a different normalization and
population from the EchoMatch R2 results. Average metrics equally by
direction. Reversed pairs share geometry; ten directions are not ten
independent experiments.

| Representation | GT cosine | Random negative | Strongest same-name negative | Exact NN | Same target name | Normalized edge error | Gram Spearman |
|---|---:|---:|---:|---:|---:|---:|---:|
| DINO | 0.749 | 0.609 | 0.831 | 1.02% | 50.2% | 0.441 | 0.757 |
| Frozen BCE extractor | 0.630 | 0.168 | 0.816 | 0.31% | 55.0% | 0.303 | 0.831 |
| PartField | 0.248 | 0.237 | 0.515 | 0.04% | 40.8% | 0.688 | 0.813 |

GT exceeded random-negative mean similarity in 5/10 directions for PartField
and 10/10 for each of the other representations. PartField's gap ranged from
−0.233 to +0.254. The cosine scales differ by representation; the within-model
gaps and common retrieval metrics are more informative than absolute cosines.
BCE produced fewer explicit foreleg↔hind leg swaps (41/605 eligible GT limb
queries) than DINO (113/605) or PartField (81/605). A generic leg prediction
is not counted as an explicit swap. BCE was trained on these pairs, so this
is a training diagnostic. DINO led on exact index recovery, whereas BCE led
on distance error.

For each matched subset, use upper-triangular off-diagonal entries of its two
Gram matrices. Mean within-region / between-region Spearman correlations were
0.792 / 0.701 (DINO), 0.817 / 0.640 (BCE) and 0.776 / 0.370 (PartField).
Strata require reviewed names on both sides and agreement about same versus
different names at both endpoints. The overall correlation includes all
matched samples. PartField's overall rank agreement is compatible with poor
direct alignment. These correlations do not prove anatomical specificity;
shared coarse geometry, sampling and pose could contribute.

A geometry control used the same vertices and off-diagonal entries. Rank
correlation of the two edge-distance matrices alone averaged **0.964**.
Regressing both PartField similarity ranks on an intercept and both surfaces'
edge-distance ranks reduced mean residual correlation to **0.351** (range
0.132–0.488). Much of the original 0.813 agreement is shared with surface
layout. The positive residual is a candidate for testing; omitted nonlinear
geometry effects and dependent vertex pairs preclude a semantic or causal
interpretation. Per-map results are in partfield_geometry_control.csv.

Two cuts of dog_05 share 1,063 unique identical stored vertex positions and
2,046 triangles under that mapping. We used the coordinate agreement only
for this separate diagnostic, independent of the five training pairs. In
both directions PartField had mean true cosine 0.676 and Gram rank correlation
0.881. Exact NN was 1.95% and 3.52% in the two directions. One identity is
insufficient to estimate invariance to cuts in general. Job 29592131 completed
in 21 seconds and repeated the control for DINO and BCE on the same vertices.

| Two cuts of dog_05, directions averaged | True cosine | Random negative | Exact NN | Normalized edge error | Gram Spearman |
|---|---:|---:|---:|---:|---:|
| DINO | 0.807 | 0.549 | 8.40% | 0.140 | 0.879 |
| BCE | 0.775 | 0.084 | 0.98% | 0.152 | 0.625 |
| PartField | 0.676 | 0.237 | 2.73% | 0.189 | 0.881 |

The query tool supports an explicit source/target and vertex, a face-level
PartField source and vertex-level DINO/BCE archives keyed by OFF hash. Both
fields use cosine scale [−1,1]. It marks query, GT and NN in projection; a
marker can project onto the visible side of an occluded point. The torso
query at cow vertex 185 had GT dog vertex 233 and NN 1000. Cow head vertex
494 has no GT in the head-cropped dog, yet NN retrieval still returns vertex
406. A separate head query is available on cuts_13_cow_07. No approved neck
region was available. These examples show why overlap rejection and dense
localization need separate tests.

### B4 · Native hierarchy and visibility

All 30 successive partition comparisons (4→6→8→12 for ten meshes) had exact
single-parent containment for every fine cluster. Recovered level 8 matched the
frozen original face labels elementwise for every shape. Each column in a
hierarchy sheet uses the same K=8-selected cameras. Colors are local palette
indices at each level, not persistent region identities.

| K | Regions | Qualify in any of 26 views | Qualify in frozen selected views | Regions containing multiple known K=8 names |
|---:|---:|---:|---:|---:|
| 4 | 40 | 40 | 40 | 19 |
| 6 | 60 | 59 | 59 | 8 |
| 8 | 80 | 78 | 78 | 0 |
| 12 | 120 | 116 | 108 | 0 |

At K=4 some clusters span differently named K=8 regions. At K=12 the
single-name count follows from nesting and label inheritance. Independent
human annotation would be needed to establish anatomical purity at K=12.
The wolf's K=8 and K=12 sheets show successive subdivisions within the same
rear body. For cow regions 614 and 1738, even the best foreground fractions
were only 4.1% and 4.4%. More cameras from the existing grid alone would not
change their qualification at K=8. K=12 also shows how a view choice can hide
regions that would qualify elsewhere. A controlled next visibility ablation
could retain the absolute pixel floor, explicitly review sub-5% highlights,
and measure both rescued names and false naming in a separate version.

### Reproduction and decision

From the repository root, the main local analysis commands are:

```bash
run=results/semantic_overlap
p="$run/pilot"
d="$p/diagnostics"
py="$run/encoder-env/bin/python"
manifest=docs/research-protocols/manifests/partialsmal-pilot.json
HF_HOME="$PWD/$run/fgclip" HF_HUB_OFFLINE=1 "$py" scripts/semantic_overlap/text_rankings.py "$p" "$d"
"$py" scripts/semantic_overlap/feature_fields.py --manifest "$manifest" --pilot "$p" \
  --train "$run/upstream-partialsmal/PARTIALSMAL/train" --out "$d" \
  --representation partfield --source cuts_0_cow_02 --examples --same-cut
"$HOME/shape-rendering/.venv/bin/python" scripts/semantic_overlap/hierarchy_pilot.py "$p" "$d/hierarchy"
```

Source data, query fields, vocabulary matrices, per-direction tables, per-region
visibility and area statistics, checksums and job reports are under
`results/semantic_overlap/pilot/diagnostics`. Frozen BCE used final checkpoint
SHA-256 `128a2dd60aacbc9f7bdfc642ce884ab67ffc8bb433f1ad8bfc2fb0db19fc8ccd`.
No model was retrained. The first scale decision concerns annotation quality:
compare a pinned open-weight VLM to the 80 reviewed decisions, especially
false naming on abstentions, prior to approving 255 meshes. In parallel,
test whether PartField relational agreement can rerank DINO candidates on
identity-disjoint training-derived pairs. Compare with distance-only reranking
and use anchors available at inference. The measured residual correlation
motivates this test but does not establish a retrieval gain.
