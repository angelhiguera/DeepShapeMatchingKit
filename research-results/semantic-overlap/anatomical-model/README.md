# Anatomical model visual pilot

All thirteen partial meshes were classified independently using their existing global and highlighted image packets. The four previously completed annotations are preserved. These records are separate from the frozen free-form annotations. Interpretations are visual hypotheses requiring review; neither earlier free-form annotations nor reference labels were used to classify the new regions.

Categories are head, neck, torso, hindquarters, foreleg, hind leg and tail. The undirected graph edges are head–neck, neck–torso, torso–hindquarters, hindquarters–tail, torso–foreleg and hindquarters–hind leg. A composition records structures visually present together; uncertainty records alternative identities with a null primary. Unknown also has a null primary; three unknown regions lack qualifying images; one preserved unknown has qualifying views and needs review. No left/right distinction or surface proportions are assigned. Missing head or tail landmarks, limb attachment on truncated shapes, and boundaries between neck, torso and hip are recurring difficulties.

## Vertex-weighted coverage

Each vertex is assigned to its original PartField region by the existing area-weighted incident-face vote. These numbers count vertices, not fractions of surface area; percentages use all 33,938 vertices from the thirteen partial meshes. Classifications refer to entire geometric regions, not a claim that every point in a mixed region has the primary anatomy.

| Region classification | Vertices | Coverage |
|---|---:|---:|
| High-confidence single category | 17,803 | 52.46% |
| Mixed composition | 10,223 | 30.12% |
| Uncertain identity | 2,402 | 7.08% |
| Insufficient visibility | 777 | 2.29% |
| Unknown despite qualifying views | 344 | 1.01% |
| Medium/low-confidence single category | 2,389 | 7.04% |

The preserved `cuts_10_wolf_01` region 860 is marked unknown because its justification says there is no qualifying view, but metadata marks all three selected views qualified. Its 344 vertices are reported separately above; the original annotation is unchanged and needs visual review.

## Complete training pairs

Eligible vertices belong to high-confidence single-category regions. The category lists give eligible vertex counts on each mesh independently. The final column counts eligible vertices belonging to categories present on both meshes, in the same mesh order. These are potential shared-category supervision, not ground-truth correspondences or a claim that the training loss will use all these vertices. Five complete undirected pairs are present among the thirteen; other training pairs have at least one unannotated endpoint. The pilot manifest's pair inventory was used without reading correspondence maps.

| Pair | Eligible categories and vertices, first mesh | Eligible categories and vertices, second mesh | Shared categories; shared vertices |
|---|---|---|---|
| cuts_0_cow_02 × cuts_22_dog_05 | 1,767: foreleg 287, head 236, hind leg 571, hindquarters 398, torso 275 | 1,578: hind leg 717, hindquarters 501, tail 360 | hind leg, hindquarters; 969 × 1,218 |
| cuts_10_wolf_01 × cuts_18_fox_04 | 1,266: hind leg 680, hindquarters 239, tail 347 | 1,383: foreleg 973, head 273, torso 137 | none; 0 × 0 |
| cuts_11_lion_04 × cuts_8_fox_02 | 1,459: foreleg 421, head 828, torso 210 | 740: hind leg 364, tail 376 | none; 0 × 0 |
| cuts_12_cow_04 × cuts_7_dog_05 | 1,162: foreleg 708, hind leg 454 | 2,089: head 2,089 | none; 0 × 0 |
| cuts_13_cow_07 × cuts_21_dog_09 | 1,053: foreleg 276, head 777 | 1,905: hind leg 764, hindquarters 255, tail 699, torso 187 | none; 0 × 0 |

The full per-mesh inventory and pair statistics are in [coverage.json](coverage.json). The coverage script verifies mesh and label hashes and checks vertex counts against the pilot inventory before counting. Each annotation records packet and metadata hashes. The validator checks packet integrity, category and relation structure, original IDs, cited views, and qualifying evidence for assigned primary categories using the existing `validated_labels` infrastructure. These checks do not establish anatomical correctness.

The [review index](review/index.html) links selected original global images, highlighted regions and primary-category-colored views. Colors are consistent between meshes; stripes flag compositions and unresolved regions. Image assets and generated recolorings remain under the local `results/semantic_overlap/` directory and are not committed. With those local assets and the existing environment, regenerate the evidence with:

```sh
~/shape-rendering/.venv/bin/python research-results/semantic-overlap/anatomical-model/build_review.py
~/shape-rendering/.venv/bin/python research-results/semantic-overlap/anatomical-model/coverage.py
```
