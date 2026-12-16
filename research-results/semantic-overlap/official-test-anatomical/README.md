# Official PartialSMAL test anatomical annotations

All **89 unique partial meshes** from the **50 frozen official test pairs** were annotated once. They span 20 cougar, hippo and horse identities. Each of the 712 original PartField regions has a visual decision. The original eligibility rules assign a reliable anatomical category to **163,190 of 227,335 vertices (71.78%)**. Counts below use unique meshes, so a partial shared by multiple pairs contributes once. [Offline review gallery](review/index.html) · [Frozen inventory](manifest.json) · [Per-vertex manifest](vertices/official_test.json)

## Coverage

| Species | Identities | Meshes | Eligible / all vertices | Coverage |
|---|---:|---:|---:|---:|
| Cougar | 4 | 16 | 31,040 / 42,209 | 73.54% |
| Hippo | 6 | 32 | 51,554 / 80,730 | 63.86% |
| Horse | 10 | 41 | 80,596 / 104,396 | 77.20% |
| **All** | **20** | **89** | **163,190 / 227,335** | **71.78%** |

| Eligible vertices | Head | Neck | Torso | Hindquarters | Foreleg | Hind leg | Tail |
|---|---:|---:|---:|---:|---:|---:|---:|
| Cougar | 11,334 | 0 | 3,261 | 808 | 6,226 | 6,369 | 3,042 |
| Hippo | 19,864 | 266 | 8,506 | 3,770 | 7,415 | 11,513 | 220 |
| Horse | 38,350 | 4,645 | 6,252 | 2,740 | 9,154 | 13,259 | 6,196 |
| **All** | **69,548** | **4,911** | **18,019** | **7,318** | **22,795** | **31,141** | **9,458** |

Of 712 regions, 483 were high-confidence single categories, 41 were medium-confidence single categories, 117 were compositions, 42 were anatomically uncertain and 29 were unknown. Only the first group yields eligible vertex labels. The 64,145 remaining vertices have anatomical ID −1. A zero, such as cougar neck, means no vertices met the criteria for that category. Coverage does not establish anatomical absence or measure annotation accuracy. [Coverage by mesh, species and category](coverage.json) · [Original region decisions](annotations/)

## Annotation protocol and independence

Native GPT‑6.2 Astra with high reasoning effort inspected each partial’s global segmentation and eight individual highlights. The active session configuration matched expansion v2. Both original prompt files matched their archived SHA-256 digests, and the original packet builder appended the mesh-specific PartField IDs. Sampling settings and the exact serving snapshot were unavailable. No external annotation API was used. [Original visual instructions](../anatomical-expansion-v2/annotation-prompt.md) · [Original packet template](../../../scripts/semantic_overlap/annotation_prompt.md) · [Prompt and model provenance](prompt-provenance.json)

The frozen test inventory supplied mesh names, pairing and OFF hashes. Visual decisions used only the current partial’s packet. Each inspection sheet showed the camera and original region IDs, with asterisks marking context-only views. The annotator had no whole or reconstructed animal, comparison cut, partner image, correspondence map, overlap mask or learned prediction as evidence. Poorly localized fragments could receive an uncertainty or unknown decision. These labels constitute a single visual review. Independent anatomical correctness remains unmeasured.

Seven NVIDIA A40 batches on Marvin used the original clean PartField revision, checkpoint and configuration, with K=8, maximum hierarchy level 12, adjacency option 0 and mesh preprocessing disabled. The original local renderer used 26 cameras and selected up to three. A region view had to cover at least 256 pixels and 5% of the foreground to qualify. The original graph, category order and area-weighted incident-face vote are preserved. A winning region supplies its anatomical ID only for a high-confidence single-category decision citing a qualifying camera. [PartField and code hashes](provenance.json) · [Original graph, category order and distances](vertices/official_test.json)

## Files and verification

- Each annotation JSON records the original PartField IDs, category decisions, confidence, supporting camera IDs and visual justifications. Each matching NPZ stores `face_partfield_ids` in original triangle order, and `vertex_partfield_ids` and `anatomical_ids` in original OFF vertex order.
- Open `review/index.html` locally after downloading the directory. Every mesh page embeds its exact inspected JPEG, category-colored views, and expandable region decisions with larger highlights. The HTML works offline. The inspection JPEG for each mesh matched the image actually reviewed, byte for byte.
- All source OFF hashes matched the frozen official inventory. PartField preserved all 445,961 triangle indices exactly. Across the 89 meshes the largest normalized vertex coordinate difference was 5.60 × 10⁻⁸, below the original tolerance of 10⁻⁶. Recomputing votes directly from original OFF triangle areas reproduced every stored vertex ID.
- The original structural validator checked each record and its cited evidence. Camera selection and qualification were reproduced from the per-camera visibility counts. Per-mesh receipts retain the original renderer metadata, packet image hashes, PartField receipt and inspection hash. [Structural results](validation/) · [Selected evidence and geometry checks](evidence/) · [Original receipts](receipts/) · [Independent verification](verification.json)

## Reproduction

Run from the repository root in the existing shape-rendering Python environment. The frozen source mesh files belong under `results/semantic_overlap/official-test/test/shapes/`. To verify the published evidence, galleries and all vertex labels using only those OFF files and the committed artifacts, run:

```bash
out=research-results/semantic-overlap/official-test-anatomical
~/shape-rendering/.venv/bin/python "$out/verify.py"
```

To rebuild packets and exports, first run `prepare.py inventory` in the same environment. It checks both prompt hashes and original pipeline scripts, and stages seven batch manifests and the original PartField wrapper under `results/semantic_overlap/official-test-anatomical/batch-*/`. Copy the batch inputs to a fresh Marvin scratch directory. From each batch directory on Marvin, submit:

```bash
export TRAIN_ROOT=/lustre/scratch/data/s23ahigu_hpc-echomatch/gc-ppsm/PARTIALSMAL/test
sbatch --gres=gpu:a40:1 --mem=12G --time=00:07:00 \
  partfield_pilot.sbatch "$PWD/partfield" "$PWD/manifest.json"
```

Return each batch’s `partfield/batch.json` and `partfield/bundles/` to its original local batch directory. Run the unchanged renderer and packet builder with the Mac graphics context, then verify the frozen visual decisions and regenerate the exported data:

```bash
out=research-results/semantic-overlap/official-test-anatomical
~/shape-rendering/.venv/bin/python "$out/prepare.py" render
~/shape-rendering/.venv/bin/python "$out/freeze.py"
~/shape-rendering/.venv/bin/python "$out/verify.py"
```

The visual decisions are frozen inputs to the exporter. Exact packet hashes depend on the original rendered bundles, graphics environment and checkout path recorded in the metadata. The independent OFF-based verification runs without Marvin, the original raw packets or network checkpoints. [Inventory and rendering](prepare.py) · [Single-mesh inspection sheet](review.py) · [Freeze and gallery export](freeze.py) · [Independent verification](verify.py)
