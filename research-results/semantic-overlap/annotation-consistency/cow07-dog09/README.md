# Why does the cow head map to the dog “tail”?

**The dog region labeled “tail” (PartField 1018) lies on the muzzle and lower jaw in whole-animal context.** The dog's actual tail is visible at the opposite end of the reconstructed animal. The cow cut contains the head, chest, forelegs and part of the torso. The dog cut contains the lower face, chest, forelegs and part of the trunk and rear leg. The 20 head–tail examples land on the head end of both animals. This supports a front–rear misidentification in the original partial-only dog annotation as the explanation for the 593 head–tail entries. It does not certify the precise point-to-point match at every vertex.

![Retained cuts and original head and tail annotations on both reconstructed animals](whole-animal-context.png)

The inspected PartialSMAL release contains cuts for these identities. Exact standalone uncut originals were unavailable in the checked data. To recover whole-animal context we used the union of the original triangles from all 26 training cuts of each identity, in their stored coordinates. Every displayed focal-cut triangle was also present with the same winding in another cut. These reconstructions provide visual context; all point IDs in the analysis refer to the original partial OFFs. [Identity-surface audit](../../../../docs/research-protocols/identity-surface-transfer-feasibility.md) · [Pinned PartialSMAL release](https://github.com/vikiehm/gc-ppsm/tree/589b7710d0187583b413acb78e36b70bbf0051ef)

## What the two maps contain

| Direction | Source vertices | Mapped | Both labels reliable | Cow head ↔ dog tail | Cow foreleg ↔ dog hind leg | Cow head ↔ dog hindquarters |
|---|---:|---:|---:|---:|---:|---:|
| Cow → dog | 2,883 | 2,213 | 609 | 309 | 276 | 24 |
| Dog → cow | 2,348 | 1,707 | 515 | 284 | 222 | 9 |

The 593 head–tail entries are directed occurrences across both maps. There are zero same-category matches among the jointly reliable endpoints of this pair. As additional examples we show ten cow foreleg ↔ dog “hind leg” matches. In whole-animal context the dog pins lie on the front limbs, so these matches also look plausible at the body-part level despite the conflicting labels.

- [Partial annotations and GT overlap, view 1](partial-annotations-overlap-1.png) and [reverse view](partial-annotations-overlap-2.png) show all eight original regions on each mesh, including mixed, medium-confidence and unknown assignments. The green mask is defined independently from each mesh's outgoing map.
- [Cow → dog correspondences](cow-to-dog.png) and [dog → cow correspondences](dog-to-cow.png) show ten head–tail and five leg examples per direction. Each numbered dot marks one original vertex, projected even when it lies on the far surface. The text in each panel is the frozen label. Within each category pair, examples were chosen by deterministic farthest-point sampling in the combined, scale-normalized endpoint coordinates. All 30 pairs are distinct even after swapping endpoints. [Exact zero-based source and target indices](mapped-examples.csv)

## Verification and reproduction

Both OFFs and both directional VTS files matched the pinned upstream release byte for byte and matched the frozen training manifest hashes. We independently compared the repository dataset loader's correspondence arrays and overlap masks for **each** VTS file. Row *i* in `A_B.vts` indexes vertex *i* of A; its nonnegative value indexes B directly, and −1 denotes unmapped. In the dog → cow map two entries point to cow vertex 0. The supplied maps are many-to-one; 1,009 mappings round-trip to the exact starting vertex in each direction.

We verified the PartField PLY vertex order and triangle indices against each OFF, checked the original annotation and render-input hashes, and repeated the original incident-face area vote and annotation eligibility rules. All 2,883 cow and 2,348 dog region IDs and anatomical IDs matched the frozen per-vertex archives exactly. These checks support the map direction, indexing and annotation alignment used in the figures. The source annotations and maps were left untouched. [Original cow annotation](../../anatomical-model/annotations/cuts_13_cow_07.json) · [Original dog annotation](../../anatomical-model/annotations/cuts_21_dog_09.json)

From the repository root in the existing shape evaluation environment, with the frozen annotation bundles and upstream training cuts available, run:

```sh
PYTHONPATH=. python research-results/semantic-overlap/annotation-consistency/cow07-dog09/visualize.py
```
