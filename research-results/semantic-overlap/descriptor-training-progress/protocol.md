# Descriptor trajectories on the frozen validation set

The comparison uses E2, E3, E4 and E5 with seeds 1234, 42 and 2027 at updates 2,500, 5,000, 7,500, 10,000, 12,500 and 15,200. E2 uses the overlap objective alone. E3 adds the anatomical loss on the original 50 fitting pairs. E4 uses the fine-grained semantic objective. E5 supplies anatomical labels across the full 94 fitting pairs where eligible. The 12 runs share the same 94 BCE fitting pairs and nine validation pairs. The checkpoint grid was requested independently of its descriptor results.

## Measurements

The shared CPU evaluator verifies checkpoint SHA-256 against the original run receipts and checks the stored iteration for every newly scored checkpoint. For each of the 60 intermediate checkpoints it loads the network in inference mode and extracts the pre-attention descriptors with the frozen operator and DINO caches. The 12 fixed endpoints use the existing per-direction descriptor CSVs from the E4 and E5 reports. The analysis verifies those endpoints' checkpoint hashes and records the source CSV and its digest. All 54 operator, DINO and geodesic cache files are checked against the archived validation-cache receipt. Mesh and correspondence-map hashes are checked against the frozen manifest. [Checkpoint and endpoint provenance](provenance.csv)

Each of the 13,594 mapped source vertices from the 18 directions is a query. Candidates comprise every vertex of the corresponding target. Similarity is the dot product of unit-normalized, float64 descriptors. Stable descending cosine ordering breaks ties by target vertex index. Direct nearest-neighbor error is the target mesh edge-geodesic distance between the top-ranked vertex and the ground-truth vertex, divided by the square root of the target surface area. Lower is better. Recall at p% is the fraction of true targets in the first ceil(p × target vertex count / 100) ranks. The six target budgets are 1%, 5%, 10%, 25%, 50% and 100%. The last is identically one. Descriptor means weight each mapped query equally.

Validation IoU and BCE come from the corresponding update of each original training log and average the 18 directional masks equally. Strict anatomical agreement pools correct orderings over eligible strict graph comparisons. Fitting BCE uses the original 50-pair common diagnostic throughout. The three seeds receive equal weight in the mean, and standard deviations use the sample denominator of two. [Per-seed values](per-seed.csv) · [Direction-level descriptor scores](directions.csv) · [Mean and sample SD](mean-sd.csv)

## Timing of overfitting

The primary timing reference is the earliest minimum validation BCE in each run's full logged curve (update zero, every 500 updates and the endpoint). The analysis compares descriptors at the first requested checkpoint at or after that minimum to the fixed endpoint. The secondary analysis uses the earliest maximum validation IoU the same way. An endpoint anchor leaves no later observed checkpoint. These are retrospective landmarks. Descriptor values between the six observed checkpoints are unknown.

A separate check examines all consecutive requested checkpoint pairs where validation BCE increased while common fitting BCE decreased. Change is always later minus earlier, so negative geodesic change and positive recall change indicate better descriptors. Neighboring intervals from the same run share observations. Counts of improving intervals and seeds describe this fixed sample, with no independence assumption or significance test. [Post-optimum changes](post-overlap-optimum.csv) · [All adjacent changes](adjacent-intervals.csv)

## Reproduction

From the repository root, use the same local CPU environment and archived checkpoints as the E5 report.

```bash
python -m scripts.semantic_overlap.descriptor_eval.progress
python -m scripts.semantic_overlap.descriptor_eval.report_progress
```

[Original descriptor comparison](../e4-fine-semantic/README.md) · [E5 endpoints](../e5-full-anatomical/README.md) · [Frozen cache receipt](../e6-lambda005/validation-cache.sha256)
