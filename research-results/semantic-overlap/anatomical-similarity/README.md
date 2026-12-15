# Anatomical retrieval across animal identities

E5 (BCE plus full anatomical Rank-n-Contrast supervision) had higher mean anatomical retrieval accuracy than original DINO and BCE-only E2 at every measured checkpoint on both splits. From 2,500 to 15,200 updates, E5 rose from 83.7% to 95.8% on fitting pairs and from 80.3% to 84.1% on reserved pairs. The fitting gain was steady. On validation, most of E5’s advantage was already present at 2,500 updates. E2’s mean stayed below DINO throughout.

| At 15,200 updates | DINO | E2 | E5 |
| --- | ---: | ---: | ---: |
| Training | 77.2% | 63.9% ± 3.1 | 95.8% ± 0.2 |
| Validation | 70.3% | 61.1% ± 4.4 | 84.1% ± 1.3 |

On the held-out animals, E5 finished **13.8 percentage points above DINO** and **23.0 points above E2**. All three E5 seeds exceeded DINO and their corresponding E2 seed at the endpoint.

![Figure 1. Training anatomical retrieval accuracy across six checkpoints.](training.png)

![Figure 2. Validation anatomical retrieval accuracy across the same checkpoints.](validation.png)

Both figures use the same 0–100% scale. Points show the three-seed mean for E2 and E5. Bands span one sample standard deviation across seeds (1234, 42, 2027). The dashed DINO line repeats one fixed measurement per split.

## Metric and population

For each reliably labelled source vertex, predict the target category with the highest mean cosine similarity. We unit-normalize individual descriptors in float64 and take the dot product with each target category’s mean unit vector (without renormalizing that mean). Every reliably labelled target vertex in a candidate category contributes. A query qualifies if its category and at least one alternative have reliable target labels. Exact ties for the highest score count as incorrect. We average correctness within source categories, then weight categories equally within directions, eligible directions equally within pairs, and pairs equally within splits.

| Frozen population | Training | Validation |
| --- | ---: | ---: |
| Manifest pairs | 94 | 9 |
| Same-identity pairs excluded | 3 | 1 |
| Cross-identity pairs considered | 91 | 8 |
| Eligible pairs | 69 | 6 |
| Pairs contributing both directions / one direction | 59 / 10 | 5 / 1 |
| Eligible directions | 128 | 11 |
| Eligible source category–direction combinations | 202 | 23 |
| Reliably labelled source vertex occurrences across cross-identity directions | 314,255 | 27,165 |
| Source vertex occurrences scored | 108,900 | 9,811 |
| Animal identities represented in scored pairs | 24 | 5 |

Identity is species plus animal number, shared by all cuts of that animal. Both directions were considered for every cross-identity pair. Four fitting pairs had an endpoint without reliable labels. A further 18 fitting pairs and two validation pairs had no shared reliable category. A direction can score when its reverse has only one labelled target category. Reusing a mesh in different pairs counts its vertices once per eligible direction. The CSV records per-category query counts and a digest of the ordered directions, target categories and eligible source indices for every row. Training had zero eligible neck queries.

Frozen labels use an area-weighted incident-face vote. Only high-confidence, single-category regions with a cited qualifying camera view supply anatomical IDs. Missing labels leave the underlying anatomy unknown. Eligibility depends only on the frozen annotations and manifests. [Fitting annotations](../anatomical-expansion-v2/README.md) · [Validation annotations](../anatomical-expansion-v1/README.md)

## Interpretation and limits

Training accuracy measures discrimination on the fitting population, where E5 used these labels for supervision. All five reserved animal identities were held out of fitting. Six eligible validation pairs give limited evidence about other animals or sparsely annotated anatomy. The visual region labels lack independent anatomical verification. Seed bands describe training variability on fixed pairs. The official test set awaits independent annotations.

## Reproduction

Use the repository’s shape-matching environment and the data layout from reference commit `0b177dd`. Point `--train` at the official training directory containing the original `shapes/`, `maps/`, `dino/` and `diffusion/` caches. The default weight root is `results/semantic_overlap/`, with the archived E2 and E5 checkpoints in their existing run subdirectories. Run from the repository root.

```bash
analysis=research-results/semantic-overlap/anatomical-similarity
PYTHONPATH=. MPLBACKEND=Agg OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 VECLIB_MAXIMUM_THREADS=2 \
  python "$analysis/analyze.py" --train /path/to/PARTIALSMAL/train
```

The evaluator verifies both vertex manifest hashes, OFF geometry, both directional maps, vertex archives, source annotation hashes and category counts. It verifies all 36 checkpoint files against both archived SHA-256 receipts and checks the stored update numbers. The loader checks cached vertex and face order. A cache miss stops evaluation. E2 and E5 use the frozen DiffusionNet feature extractor in CPU inference mode, immediately before pair attention. DINO uses the loader’s original vertex features. The computation used NumPy 1.26.4 and PyTorch 2.15.0. Use the same command with `--plot-only` in place of `--train …` to recreate both figures from the [per-seed CSV](accuracy.csv).
