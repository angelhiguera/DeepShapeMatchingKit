# Can the overlap head discriminate within a shared anatomical region?

Both models generally assigned higher overlap logits to GT-positive vertices than to GT-negative vertices of the same source category. Averaged equally across eligible direction–category groups, E2 reached **0.686 AUROC** and E5 reached **0.710**. The paired E5 − E2 differences were +0.014, +0.042 and +0.017 for seeds 1234, 42 and 2027, respectively.

| Category | Groups | Overlap vertices | Non-overlap vertices | E2 AUROC | E5 AUROC | Paired E5 − E2 |
|---|---:|---:|---:|---:|---:|---:|
| All | 21 | 5,379 | 3,270 | 0.686 ± 0.013 | 0.710 ± 0.028 | +0.024 ± 0.015 |
| Head | 1 | 903 | 54 | 0.926 ± 0.040 | 0.940 ± 0.029 | +0.014 ± 0.058 |
| Neck | 2 | 138 | 143 | 0.782 ± 0.133 | 0.741 ± 0.141 | -0.041 ± 0.107 |
| Torso | 8 | 1,331 | 1,337 | 0.757 ± 0.049 | 0.767 ± 0.032 | +0.009 ± 0.048 |
| Hindquarters | 2 | 457 | 50 | 0.971 ± 0.020 | 0.922 ± 0.087 | -0.050 ± 0.075 |
| Foreleg | 4 | 1,456 | 718 | 0.438 ± 0.139 | 0.413 ± 0.043 | -0.025 ± 0.109 |
| Hind leg | 3 | 942 | 772 | 0.398 ± 0.081 | 0.643 ± 0.013 | +0.245 ± 0.084 |
| Tail | 1 | 152 | 196 | 0.957 ± 0.044 | 0.929 ± 0.064 | -0.028 ± 0.026 |

Entries are means ± sample SD across three seeds, in AUROC units. Each paired difference compares the two models on identical groups within the same seed. Counts describe the fixed population once.

The largest positive category difference was on the hind leg. E5 averaged 0.643 versus 0.398 for E2, with a higher category mean in each seed. Only three directional groups from two pairs contributed. Foreleg discrimination was weak for both models, with mean AUROCs of 0.413 for E5 and 0.438 for E2. The paired foreleg difference ranged from −0.127 to +0.091 across seeds. The two limb categories therefore give different answers on this cohort. The annotations combine left and right limbs, so these results cannot identify the cause of the limb errors.

## Population and scoring

All nine reserved pairs were considered in both directions, including the same-identity pair. A category had to have at least one reliably annotated vertex on each mesh. Of 24 such direction–category groups, three had only one GT overlap class on the source. The remaining 21 groups covered 12 directions from six pairs and contained 5,379 positive and 3,270 negative source vertex occurrences. Every reliably annotated source vertex in a retained category participated. For positives, the target correspondent's annotation was unrestricted. Unannotated vertices give no evidence about anatomical absence. [Coverage for each direction and category](coverage.csv)

The evaluator fixes group membership from the frozen category-ID arrays and directional overlap masks before inference. It loads the original 15,200-update pair-conditioned networks and supplies both meshes without anatomical labels. For each group, AUROC compares the raw source overlap logits of its positive and negative vertices. A higher positive logit scores one and an exact tie scores one half. Thus 0.5 corresponds to chance ordering. Each group receives equal weight regardless of its vertex count. The overall mean uses all 21 groups directly, and each category mean uses only its eligible groups. [Group scores](group-auroc.csv) · [Per-seed results](per-seed.csv) · [Summary](summary.csv)

Seed SDs describe variation on this fixed validation population. Several categories have only one or two groups, some groups are class-imbalanced, and the two directions of a pair share shapes. The modest overall difference does not establish a general advantage across animal identities.

## Reproduction

Run from the repository root in the shape-matching evaluation environment with the original checkpoints and validation caches available.

```bash
PYTHONPATH=. OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 VECLIB_MAXIMUM_THREADS=2 \
  python research-results/semantic-overlap/within-region-overlap/analyze.py
```

The evaluator verifies the frozen validation manifest, mesh and map files, annotation sources and aligned vertex archives, validation caches and all six original checkpoint hashes. It reproduces archived directional overlap IoU and predicted-positive fractions before returning the pre-sigmoid logits for this analysis. An independent check reconstructed eligibility from the map files and verified all 126 group-by-model-by-seed AUROCs by directly comparing positive and negative logits. [Analysis script](analyze.py) · [Checkpoint hashes](checkpoints.csv) · [Shared evaluation pipeline](../../../scripts/semantic_overlap/export_overlap_viewer.py)
