# Does poor limb AUROC come from comparing opposite limbs?

Opposite-limb comparisons accounted for **60.0% of E2’s ranking error and 57.8% of E5’s**, although they made up only 47.1% of the comparisons when each original validation group received equal weight. Same-limb comparisons accounted for 25.3% and 28.3% of ranking error, respectively. The remaining 14.7% and 14.0% involved ambiguous attachment vertices. These shares describe seven groups from three mesh pairs.

The clearest case is the cow–wolf foreleg pair. In both directions E5 usually scored an overlapping vertex on one foreleg *below* a non-overlapping vertex on the other. E5 also struggled on the lion foreleg, where both vertices came from the same leg. The models output one overlap score per vertex, so the rankings show where they failed. The internal cause, including whether either model confused left and right, remains open.

## Seven original groups

Each cell gives **E2 / E5** mean AUROC across seeds 1234, 42 and 2027. Parentheses give the number of positive–negative comparisons **per seed**. A dash means zero comparisons. A score of 0.5 corresponds to chance ordering. “Attachment” includes every comparison with at least one unresolved endpoint.

| Source → target | Category | Original | Same physical limb | Opposite physical limbs | Attachment |
|---|---|---:|---:|---:|---:|
| 1. Lion 9 → dog 13 | Foreleg | .584 / .398 (48,752) | .595 / .402 (41,496) | — | .526 / .372 (7,256) |
| 2. Dog 13 → lion 9 | Foreleg | .292 / .611 (91,035) | — | .280 / .628 (78,496) | .371 / .509 (12,539) |
| 3. Dog 13 → lion 9 | Hind leg | .294 / .388 (112,475) | — | .260 / .401 (93,500) | .462 / .322 (18,975) |
| 4. Cow 20 → wolf 18 | Foreleg | .445 / .321 (44,145) | .456 / .610 (15,470) | .482 / .068 (19,565) | .345 / .375 (9,110) |
| 5. Wolf 18 → cow 20 | Foreleg | .430 / .320 (39,416) | .594 / .537 (23,175) | .197 / .006 (15,862) | .199 / .175 (379) |
| 6. Wolf 3 → cow 24 | Hind leg | .702 / .950 (37,323) | .707 / .941 (31,824) | — | .670 / .999 (5,499) |
| 7. Cow 24 → wolf 3 | Hind leg | .199 / .592 (81,320) | — | .154 / .548 (61,852) | .341 / .730 (19,468) |

- **Groups 1 and 6 isolate one limb.** E5 ranked overlap poorly within the lion foreleg (.402), but consistently ordered positives above negatives within the wolf hind leg (.941). E2 scored .595 and .707 on the same comparisons.
- **Groups 2, 3 and 7 isolate opposite-limb comparisons among resolved vertices.** All positives came from one leg and all negatives from the other. E5 improved the mean in all three, but its dog hind-leg AUROC remained below chance (.401). The dog foreleg E5 mean of .628 also varied substantially by seed (sample SD .317). These groups cannot measure discrimination within a resolved leg.
- **Groups 4 and 5 separate the two effects in the same mesh pair.** E5’s opposite-limb AUROC fell below E2 in both directions. Its same-limb AUROC rose from .456 to .610 on the cow and fell from .594 to .537 on the wolf. The near-zero .006 for wolf → cow means almost every resolved opposite-limb comparison was ordered backwards.

The summary includes the sample SD for each estimable cell. The per-seed file retains the original scores, comparisons, wins, ties and losses. To obtain the error shares above, divide each subset’s losses plus half its ties by that group’s original comparison count, sum across groups and seeds for each model, and divide by the corresponding total ranking error. Vertices and comparisons within a group are dependent. [Group means and SDs](summary.csv) · [Per-seed results](per-seed.csv)

## Physical limbs and vertex coverage

Entries are **GT-positive / GT-negative source vertices**. A and B identify physical limbs locally within a mesh and category. A is the larger original annotated component. The letters carry no cross-shape or absolute left/right meaning.

| Group | Physical limbs represented | Limb A | Limb B | Uncertain attachment |
|---|---:|---:|---:|---:|
| 1. Lion foreleg | 1 | 247 / 168 | — | 30 / 8 |
| 2. Dog foreleg | 2 | 0 / 352 | 223 / 0 | 32 / 5 |
| 3. Dog hind leg | 2 | 340 / 0 | 0 / 275 | 69 / 0 |
| 4. Cow foreleg | 2 | 238 / 65 | 301 / 0 | 6 / 16 |
| 5. Wolf foreleg | 2 | 225 / 103 | 154 / 0 | 0 / 1 |
| 6. Wolf hind leg | 1 | 272 / 117 | — | 47 / 0 |
| 7. Cow hind leg | 2 | 0 / 329 | 188 / 0 | 26 / 51 |

The whole-animal views supported the original foreleg or hind-leg label on the resolved portions of all seven groups. They also showed the small patches in context, including a distal wolf forepaw in group 5 and a single distal hind paw on the lion target of group 3. Of 3,888 source vertex occurrences, 3,597 could be assigned to a physical limb and 291 remained ambiguous at a shoulder or hip attachment. The review identified zero confidently mislabeled vertices. Whether some attachment vertices belong to the trunk remains uncertain. All 291 retain their original category and participate in the original AUROC. [Every source vertex assignment](vertices.csv) · [Class counts including explicit zeros](limb-counts.csv)

## Visual evidence

Each prediction sheet shows both partial meshes from two opposite viewpoints. Read down each column to compare reliable anatomical labels, the directional GT mask and all six model/seed probability maps. All probability rows use the same 0–1 scale. Each context sheet shows the focal category on both reconstructed animals from three angles. Amber marks the uncertain attachment. Gray includes all surfaces outside the highlighted category.

| Groups | Partial meshes, GT and probabilities | Whole-animal review |
|---|---|---|
| 1–3 | [Dog 07 cut 13 and lion 05 cut 9](cuts_13_dog_07--cuts_9_lion_05.png) | [Forelegs](cuts_13_dog_07--cuts_9_lion_05--foreleg.png) · [Hind legs](cuts_13_dog_07--cuts_9_lion_05--hind-leg.png) |
| 4–5 | [Wolf 03 cut 18 and cow 03 cut 20](cuts_18_wolf_03--cuts_20_cow_03.png) | [Forelegs](cuts_18_wolf_03--cuts_20_cow_03--foreleg.png) |
| 6–7 | [Cow 03 cut 24 and wolf 03 cut 3](cuts_24_cow_03--cuts_3_wolf_03.png) | [Hind legs](cuts_24_cow_03--cuts_3_wolf_03--hind-leg.png) |

## Reproduction and checks

From the repository root, use the original evaluation environment, validation caches, historical checkpoints, and released cuts in `results/semantic_overlap/upstream-partialsmal/PARTIALSMAL/train/shapes/`.

```bash
PYTHONPATH=. OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 VECLIB_MAXIMUM_THREADS=2 \
  python research-results/semantic-overlap/limb-ambiguity/analyze.py
```

1. The geometry review uses only the focal OFF mesh, its frozen category IDs and all 26 released cuts of the same identity. It reuses the cow07–dog09 reconstruction, matching exact oriented triangles in the released coordinate system. Every focal face has an independent witness in another cut. Source vertex IDs remain in their original OFF order. [Geometry and recorded decisions](geometry.py) · [Reconstruction method](../annotation-consistency/cow07-dog09/visualize.py)
2. Connected components of each frozen category were located on the reconstructed animal using the head, tail, limb attachment and feet. On each component a conservative, visually chosen height cutoff separates the resolved limb from its proximal attachment. The recorded cutoff uses original Y relative to the reconstructed animal's full height, increasing toward the ground. It is an inspection convention and can exclude genuine limb surface. Component sizes, minimum vertex IDs and cutoffs are fixed in the script. Neither predictions, GT masks nor correspondence maps enter this assignment.
3. The evaluator checks the frozen vertex archive and mesh hashes, matches the inference vertices to the geometry coordinates in order, and uses the original pair-conditioned networks at **15,200 updates**. All six checkpoint hashes were verified. The shared viewer evaluator reproduced archived validation IoU and predicted-positive fractions before returning the raw logits. [Analysis script](analyze.py) · [Checkpoint hashes](checkpoints.csv)
4. Within each original direction and category, every positive vertex was compared with every negative vertex. A higher positive logit scores one and an exact tie scores one half. Comparisons with two resolved endpoints are split by physical limb. All others contribute to the attachment column. Counts, wins, ties and losses sum exactly to the original totals. All 42 group-by-model-by-seed AUROCs and the original GT class counts reproduced. [Original validation results](../within-region-overlap/group-auroc.csv)
