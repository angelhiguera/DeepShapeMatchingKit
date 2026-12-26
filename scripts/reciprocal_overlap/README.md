# Frozen DINO reciprocity on PartialSMAL

Does a vertex that receives strong reciprocal matches lie in the overlap? Does ignoring matches between distant anatomical regions help? This experiment uses the original cached DINO descriptors. It runs on CPU with Python 3.10+ and NumPy, without training, checkpoints, or network access.

## Run locally

From the repository root containing your caches, on this branch, run

```sh
python3 scripts/reciprocal_overlap/run.py --open
```

To leave your current checkout untouched, extract only this experiment and run it from the same directory.

```sh
git fetch origin experiment/dino-reciprocal-overlap &&
expdir="$(mktemp -d)" &&
git archive FETCH_HEAD scripts/reciprocal_overlap | tar -xf - -C "$expdir" &&
python3 "$expdir/scripts/reciprocal_overlap/run.py" --open
```

Validation covers 9 pairs by default. Use `--split test` separately for the 50 official test pairs. The test data have been inspected before. Run `python3 scripts/reciprocal_overlap/test_run.py` for small checks without the dataset.

The runner looks under `results/semantic_overlap/descriptor-eval/train` for validation or `results/semantic_overlap/official-test/test` for test. It also checks the corresponding split in `results/semantic_overlap/upstream-partialsmal/PARTIALSMAL`, `../data/PARTIALSMAL` and `data/PARTIALSMAL`. Override this with `--data /path/to/PARTIALSMAL` or the split directory. Each split needs

- `shapes/<name>.off` and both directed `maps/<source>_<target>.vts` files per pair. Maps use zero-based targets and −1 for non-overlap.
- `dino/<mesh_hash>_0.npz` from the original cache. If absent, the runner looks for `results/semantic_overlap/descriptor-eval/fields/<name>.npz`. Use `--fields DIR` to select named exports explicitly. Only the `DINO` field is read from these exports.

## Read the results

Each call writes a fresh directory under `results/reciprocal_overlap` or a new path supplied with `--out`. Open `index.html` offline, select a source vertex and compare the orange proposal with the green reference. Rotate either mesh independently. Continuous colors show within-mesh percentiles. The validation viewer starts on wolf cut 3 to cow cut 24. Select *Correspondencia real descartada* to see where the anatomical prior fails.

`summary.json` contains global scores and input identifiers. `pairs.csv` and `directions.csv` break down the results. `vertices.npz` stores a structured array per direction, keyed by `<source>__<target>` in source vertex order. It includes GT, category, scores, proposed targets and one-based GT ranks. A rejected GT has rank equal to the target size plus one. Missing ranks and proposals use −1.

- **Overlap.** AUROC uses every source vertex, with half credit for ties. We compute it per direction, average the two directions and then weight pairs equally.
- **Correspondence.** Recall@10% uses all mapped vertices. The budget is the ceiling of 10% of the full target size, with ties ordered by target index. A filtered reference counts as a miss. If the original validation distance matrices exist under `results/semantic_overlap/descriptor-eval/dist`, the runner also reports mean target geodesic error normalized by the square root of surface area. Global metrics require all directions.

## Scores

For each pair let `C` be the cosine matrix and `W = softmax_rows(C / 0.1) * softmax_cols(C / 0.1)`, with elementwise multiplication. A row sum of `W` is the probability of returning to that source vertex after a round trip. Column sums give the reverse direction. We fixed the temperature and penalty coefficient for this first comparison.

| Variant | Vertex score | Proposed target |
| --- | --- | --- |
| Cosine | Maximum cosine | Largest cosine |
| Cycle | Total reciprocal mass | Largest entry of W |
| Filtered | Total minus far mass | Largest retained entry of W |
| Penalty | Filtered minus far mass | Score only |

Far mass comes from pairs whose two reliable labels are more than one edge apart in the anatomical graph. Unknown labels pass through. The filter keeps the original normalizers. Recomputing softmax after removal would redistribute the rejected evidence. The model uses only DINO and anatomical labels. Ground-truth maps supply evaluation targets and viewer references.

## Frozen inputs and checks

`cohort.npz` contains only the 107 per-vertex label arrays and JSON metadata with the graph, pairs, file hashes and reference counts. The source is [49f0197](https://github.com/angelhiguera/DeepShapeMatchingKit/tree/49f0197985eb8bea395cbfca346af4ce4ab62ed8/research-results/semantic-overlap). Labels are the `anatomical_ids` arrays from `anatomical-expansion-v1/vertices` and `official-test-anatomical/vertices`. The two JSON manifests fix the mesh and map order. Cache digests come from `e6-lambda005/validation-cache.sha256` and `official-test/evaluation.json`.

A separate alignment check reproduces the archived cosine hits in `official-test-anatomical-diagnostics` on cross-identity queries with an annotated destination and at least two annotated target regions. This subset is used only for the check. The experiment evaluates the full splits.

| Split | Vertex queries | Mapped | Both labeled | GT excluded by filter | Archived cosine hits / queries |
| --- | ---: | ---: | ---: | ---: | ---: |
| Validation | 44,698 | 13,594 | 5,663 | 31 | 4,190 / 8,480 |
| Test | 253,932 | 120,931 | 58,426 | 595 | 48,758 / 79,880 |
