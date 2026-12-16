# Where overlap predictions change between E2 and E5

The 18 sheets below show both directions of all nine reserved validation pairs. Each PNG shows one mesh's overlap with its named partner. Read across a row to compare identical geometry and camera framing. Read down to see the same surface from six directions. The original seed-1234 checkpoints at 15,200 updates and their archived directional IoUs are the ones used in the interactive viewer.

## Observations from the rendered sheets

**Errors beside the overlap boundary can change sides.** On the pair 8 dog `cuts_9_dog_07`, the 135° / −16° view shows a narrow true overlap strip along the back. E2 misses part of the strip (orange). E5 recovers it but extends the prediction down the flank, adding false positives (red). The change column shows adjacent green and red bands. On the other dog in this pair, broad dark-gray patches persist in both models and the changes are comparatively small. [First dog](8-cuts_25_dog_07.png) · [Second dog](8-cuts_9_dog_07.png)

**Some changes cover a recognizable body part and extend well away from the boundary.** On the pair 6 cow, E2 misses much of a ground-truth-positive front leg. E5 recovers much of its length while adding a false-positive strip up the torso. In the 135° / −16° view the two changes can be followed separately from the leg to the body. The archived IoU rises from 23.96% to 51.53%. In the opposite direction of change, E5 misses much of a previously recovered leg on the pair 9 wolf (same view, right side of the panel). It also recovers a patch along the flank. Here IoU falls from 52.12% to 32.95%. [Cow improvement](6-cuts_20_cow_03.png) · [Wolf deterioration](9-cuts_4_wolf_03.png)

**The same pair can improve in one direction and deteriorate in the other.** In pair 7, E5 removes a false-positive patch on the cow's underside while both models still mark much of a non-overlapping leg as overlapping. Cow IoU rises from 39.60% to 47.34%. On the wolf, E5 recovers some overlap along the purple edge but introduces a broad false-positive patch extending to the upper cut end of the body. Wolf IoU falls from 69.65% to 54.92%. Both effects are visible at 135° / −16° and from the reverse side. [Cow](7-cuts_24_cow_03.png) · [Wolf](7-cuts_3_wolf_03.png)

**Small, separated changes coexist with larger shared errors.** On the pair 4 dog, there are new errors at a paw tip, corrections up one leg and a separate new patch on the hindquarters. Long stretches of two visible legs remain dark gray in the change map. The model-specific columns show why: one leg is missed overlap and the other is excess overlap. On the pair 4 lion, a correction beside the boundary and a new miss on the rump are separated by a stretch where both models succeed. The prominent patches visible in these examples are spatially coherent. A few isolated islands are visible too. [Dog](4-cuts_13_dog_07.png) · [Lion](4-cuts_9_lion_05.png)

**Hypotheses and limits.** Adjacent red and green strips suggest that some differences could arise from shifting a predicted overlap border. Limb-length changes suggest that some predictions could vary together across a body part. These are hypotheses about the model. The sheets establish where binary decisions differ on visible surfaces. The purple edges encode changes in ground-truth overlap; they carry no anatomical category information. Body-part descriptions refer to visible geometry on partial meshes. The images alone cannot establish that an entire annotated anatomical region failed, how frequent each pattern is, or what caused it.

## All comparison sheets

| Pair | First mesh | Second mesh | What to look for |
|---|---|---|---|
| 1 | [cuts_10_fox_03](1-cuts_10_fox_03.png) | [cuts_14_dog_07](1-cuts_14_dog_07.png) | From above the fox, a false-positive patch shrinks. Both models retain a band of extra overlap on the dog's torso. |
| 2 | [cuts_12_fox_03](2-cuts_12_fox_03.png) | [cuts_23_cow_03](2-cuts_23_cow_03.png) | E5 gains some overlap on the fox but loses the end of its leg. The cow retains a broad shared miss beneath the boundary. |
| 3 | [cuts_12_wolf_03](3-cuts_12_wolf_03.png) | [cuts_6_cow_03](3-cuts_6_cow_03.png) | On the wolf, E5 removes false positives extending down a leg. On the cow, a red band extends a shared false-positive flank patch. |
| 4 | [cuts_13_dog_07](4-cuts_13_dog_07.png) | [cuts_9_lion_05](4-cuts_9_lion_05.png) | Shared leg errors on the dog; a recovered strip and a new rump miss on the lion. |
| 5 | [cuts_14_lion_05](5-cuts_14_lion_05.png) | [cuts_22_dog_07](5-cuts_22_dog_07.png) | On the lion fragment, E5 extends false positives across a broad surface above the purple edge while recovering some overlap below it. |
| 6 | [cuts_18_wolf_03](6-cuts_18_wolf_03.png) | [cuts_20_cow_03](6-cuts_20_cow_03.png) | On the cow, compare the recovered front leg with the newly positive strip up the torso. |
| 7 | [cuts_24_cow_03](7-cuts_24_cow_03.png) | [cuts_3_wolf_03](7-cuts_3_wolf_03.png) | Compare the correction beneath the cow's torso with the newly positive upper-body patch on the wolf. |
| 8 | [cuts_25_dog_07](8-cuts_25_dog_07.png) | [cuts_9_dog_07](8-cuts_9_dog_07.png) | The second dog shows a recovered dorsal strip immediately beside a new strip of false positives. |
| 9 | [cuts_4_wolf_03](9-cuts_4_wolf_03.png) | [cuts_7_cow_03](9-cuts_7_cow_03.png) | E5 loses much of a leg on the wolf. On the cow, changes follow a long diagonal overlap boundary. |

## Reading and reproducing the sheets

The per-model maps use green for true positives, light gray for true negatives, red for false positives and orange for false negatives. The **E5 versus E2** map uses green where only E5 is correct, red where only E2 is correct, dark gray where both fail and light gray where both succeed. Purple marks the visible mesh edges connecting opposite ground-truth labels. The six orthographic poses form three opposite pairs, including steep views from above and below. Categorical shading preserves discrete vertex labels. The camera fits each projected mesh using only its geometry.

The renderer reads positions, triangles, ground truth, probabilities, boundary edges and archived IoUs directly from the frozen HTML file. It applies the viewer's strict probability threshold (> 0.5) on every vertex. No checkpoints, inference or fitting are needed. From the repository root, with Node.js, Playwright and its Chromium browser available, run the command below. To use an installed Chrome instead, set `CHROME_BIN` to its executable path. [Source viewer](../viewer.html) · [Original evaluation and verification](../README.md) · [Rendering script](../../../../scripts/semantic_overlap/render_overlap_sheets.cjs)

```sh
node scripts/semantic_overlap/render_overlap_sheets.cjs
```
