# Where overlap restriction changes a nearest-neighbor match

## What the case views show

In the largest gain, hippo query 1175 is near the tail. On the partial cougar,
unrestricted NN chooses vertex 2026 on a distant protruding end outside the
overlap. Restricting the search moves the match to vertex 1328 at the tail tip,
near annotated vertex 1331. Target-surface error drops from 1.384047 to
0.008741. In gains 11 and 12, the restricted search recovers the exact annotated
vertex. [Largest gain](gain-01.png) · [Gain 11](gain-11.png) · [Gain 12](gain-12.png)

The largest loss illustrates the other outcome. On the target hippo, the
unrestricted prediction (573) lies just 0.052082 from the GT (343) near the
rear of the mesh, but vertex 573 is outside the reverse overlap mask. Once
removed, the nearest eligible descriptor belongs to vertex 421 at the
opposite end, raising error to 0.970371. The annotated vertex itself was
available throughout. The mask determines which vertices can compete.
Descriptor distance determines which eligible vertex wins. [Largest loss](loss-01.png)

All 16 selected cases have an unrestricted prediction outside the mask.
The panels below deliberately show extreme changes and cannot establish how
frequently any anatomical failure occurs in the test set.

| Contact sheet | Contents |
| --- | --- |
| [Largest gains 1–4](contact-gain-01-to-gain-04.jpg) | First four reductions |
| [Largest gains 5–8](contact-gain-05-to-gain-08.jpg) | Next four reductions |
| [Largest gains 9–12](contact-gain-09-to-gain-12.jpg) | Last four reductions |
| [Largest losses 1–4](contact-loss-01-to-loss-04.jpg) | Four increases |
| [Source heatmaps](contact-heatmaps.jpg) | Three directed pairs with the largest net reduction |

Each individual PNG is named for its ID in the [case manifest](cases.csv).
The source query is blue. On the target, teal marks GT overlap and purple-gray
marks non-overlap. Red squares indicate original NN predictions, green circles
indicate restricted predictions, and yellow stars indicate GT. Where two
vertices coincide in projection, their symbols can nest. Filled markers are
visible along the camera ray and outlines lie behind the surface. Both meshes
use the same camera in each column. Two opposing side views and an overhead
view are fixed across cases. The fourth view shows the underside or exposes a
marker occluded in the three standard views. Every selected marker has at
least one unobstructed view.

## Is the gain spatially concentrated?

The heatmaps rank directions by the **sum of signed error reductions** over
eligible queries. A worsening subtracts from the score. Blue indicates
improvement, red indicates worsening, near-white indicates little or no
change, and gray marks unscored source vertices. Each colored cell represents
one source vertex. The common symmetric logarithmic color scale is linear
between −0.01 and +0.01. No spatial smoothing is applied.

| Source → target | Net reduction | Eligible | Improved | Worsened | Largest connected patch of improved vertices |
| --- | ---: | ---: | ---: | ---: | ---: |
| [cuts_4_hippo_04 → cuts_16_horse_02](heat-01.png) | 62.6358 | 590 | 131 | 7 | 70 |
| [cuts_2_hippo_03 → cuts_6_horse_08](heat-02.png) | 59.7584 | 1,687 | 300 | 24 | 239 |
| [cuts_3_hippo_04 → cuts_6_horse_10](heat-03.png) | 53.5315 | 1,376 | 232 | 6 | 174 |

In the second and third directions, blue patches extend over the muzzle and
adjacent head surface. In the first, blue is concentrated at the distal end of the eligible
surface, with smaller patches along its boundary. To check this impression, we
connected improved vertices that share a source-mesh edge. The largest
component accounts for 53%, 80%, and 75% of improved vertices, respectively.
These are regional gains within the observed surfaces. The white areas and
occasional red vertices show why an entire anatomical part should not be
treated as uniformly improved. [Heatmap counts](heatmaps.csv)

## Selection and verification

- The input was the [paired error archive](../geodesic_errors.npz), SHA-256
  `262d0f01d08b12938bce879c296c83ef0757aedbb390476b1e091c1342f6957d`.
  Requiring the GT target to belong to the reverse mask retained 120,770 of
  120,931 correspondences. This filter applies throughout this diagnostic.
- Signed improvement is original error minus restricted error. Sort positive
  changes descending and negative changes ascending. Within each list keep
  the first correspondence per unordered pair, breaking ties by archive row.
  Shape directions in every output are source Y → target X. All indices are
  zero-based.
- Marvin job `29669211` reused the original oracle run's `p2p.pkl` for direct
  NN. The restricted point maps had not been saved. The job replayed the
  original inference routine only for the 16 selected directions. The
  60,000-update checkpoint had SHA-256
  `e32ad53516aaa870652e47b60fff3b53f3bb13c76d616ca98009a0879ec6ae8d`.
  The replayed direct maps matched the saved maps exactly. Both sets of
  per-query errors matched the archived arrays exactly across all 17,187
  correspondences in those directions before selecting the individual rows.
- As a separate geometry check, all 32 displayed distances were recomputed
  from the local target meshes using shortest paths on mesh edges. They
  agreed with the archive within absolute tolerance 0.000001 plus relative
  tolerance 0.00001.

From the repository root, recover predictions on the original evaluation host
and render with the official test mesh directory:

```sh
python -m scripts.diagnose_oracle_pck \
  --saved-point results/echo_match/echo_match_psmal_dino_wacc0_oracle50_/p2p.pkl
MPLBACKEND=Agg python -m scripts.render_oracle_diagnostics ../data/PARTIALSMAL/test
```
