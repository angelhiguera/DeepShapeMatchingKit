# Does anatomical supervision improve correspondence retrieval on official PartialSMAL test pairs?

Anatomical supervision produced an inconsistent change in direct correspondence retrieval. In the historical runs, E5 had higher mean Recall@10% than E2 at all seven measured updates and finished 2.50 percentage points ahead. In the independently retrained runs, E5 led at 2,500 and 5,000 updates, then trailed E2 at every checkpoint from 7,500 through 30,000. Original DINO had the highest Recall@10% throughout both experiments.

| Scheduled endpoint | Fixed DINO | E2 | E5 | E5 minus E2 |
| --- | ---: | ---: | ---: | ---: |
| Historical · 15,200 | 57.68% | 46.47% ± 1.32 | 48.97% ± 1.49 | +2.50 points |
| New · 30,000 | 57.68% | 48.96% ± 1.19 | 46.83% ± 1.35 | −2.13 points |

At the historical endpoint, E5 beat its paired E2 seed for seeds 1234 and 42. At the new endpoint it trailed for all three seeds. In the new runs, mean E5 test recall fell from 48.05% at 15,200 to 46.83% at 30,000 (−1.23 points). The modest gain over that interval on reserved validation pairs did not carry over to the official test cohort. The two training experiments already differed at update 15,200, so their endpoint difference cannot be attributed to training duration alone.

![Historical training experiment on the official test set](historical-15200.png)

![New training experiment on the official test set](new-30000.png)

These results describe the 50 official pairs with the released point correspondences. The seed SD measures training variability on this fixed test cohort. The split also has prior exposure in earlier overlap-prediction studies. [Prior test-set use](../official-test/README.md)

## Test population and scoring

The 50 official test pairs contain 89 partial meshes from 20 cougar, hippo and horse identities. Both directions contribute, giving 100 maps and 120,931 ground-truth mapped source vertex occurrences. Every mapped vertex is one query, including repeated uses of a mesh across pairs. Every vertex of the corresponding target mesh is a candidate. The original DINO baseline is measured once and shared across experiments. E2 uses BCE training. E5 adds full anatomical Rank-n-Contrast supervision.

We extract DiffusionNet descriptors immediately before pair attention, in CPU evaluation mode. The official loader supplies the cached DINO vertex features and diffusion operators. We normalize each descriptor individually in float64 and rank candidates by descending cosine, breaking exact ties by increasing target vertex index. A hit means the true target ranks within the first ceil(0.10 × target vertex count). Recall@10% divides total hits by total queries. Each seed has equal weight in the mean, and bands show ±1 sample standard deviation over the three seeds. [Validation scoring protocol](../descriptor-training-progress/protocol.md)

## Checkpoints and reproducibility

The checkpoint grid was set from the two experiments’ periodic training records before scoring. The historical 15,200-update experiment supplies seven checkpoints per arm and seed. The new 30,000-update experiment supplies thirteen, including its own 15,200 checkpoint. Both include update 15,000 and the separate update 15,200. The axes show optimizer updates within each independent training experiment. Each endpoint comparison uses the final scheduled update. [Historical runs](../descriptor-training-progress/README.md) · [New runs and reproduction checks](../e2-e5-30000/README.md)

The evaluator verifies the 120 checkpoint SHA-256 values against both training receipts and checks the stored update before extracting features. It checks the test geometry, both map directions, DINO and operator caches against the archived official inventory. Only geometry and cached model inputs reach the feature extractor. The scorer matched the archived validation hit counts for all 18 directions for historical E5 seed 1234 at 15,200 and new E2 seed 42 at 30,000. A separate stable-sort calculation checked DINO across all 100 test directions.

Use the existing shape-matching environment from the repository root, with local checkpoint directories matching the archived paths. The default official data directory is `results/semantic_overlap/official-test/test/`. Override the input paths with `--weights` and `--test-root` if needed.

```bash
OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 VECLIB_MAXIMUM_THREADS=2 MPLBACKEND=Agg \
  python -m scripts.semantic_overlap.official_test.retrieval
```

[Means and seed SDs](mean-sd.csv) · [Per-seed hits, Recall@10%, and checkpoint hashes](per-seed.csv) · [Per-direction hits, query counts, and target budgets](per-direction.csv) · [Official test inventory](../official-test/evaluation.json)
