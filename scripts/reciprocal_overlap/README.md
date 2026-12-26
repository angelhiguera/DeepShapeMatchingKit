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

Each call writes a fresh directory under `results/reciprocal_overlap` or a new path supplied with `--out`. Open `index.html` offline, select a source vertex and compare the orange proposal with the green reference. Rotate either mesh independently. The validation viewer starts on fox cut 12 to cow cut 23. Changing the color scale leaves the proposed match unchanged.

The three percentage maps share a fixed 0–100% scale across meshes. Blue-gray means insufficient anatomical information. Switch to *Sin información anatómica y con pareja real* to inspect the uncovered part of the true overlap. Maps marked *percentil* rank raw scores separately on each mesh. The far-mass percentile omits vertices without anatomical information. Select a region in the table to step through its source vertices.

`summary.json` contains global scores and input identifiers. `pairs.csv` and `directions.csv` break down the results. `vertices.npz` stores a structured array per direction, keyed by `<source>__<target>` in source vertex order. It includes GT, category, scores, proposed targets and one-based GT ranks. A rejected GT has rank equal to the target size plus one. Missing ranks and proposals use −1.

- **Original overlap scores.** AUROC uses every source vertex, with half credit for ties. We compute it per direction, average the two directions and then weight pairs equally.
- **Correspondence.** Recall@10% uses all mapped vertices. The budget is the ceiling of 10% of the full target size, with ties ordered by target index. A filtered reference counts as a miss. If the original validation distance matrices exist under `results/semantic_overlap/descriptor-eval/dist`, the runner also reports mean target geodesic error normalized by the square root of surface area. Global metrics require all directions.

## Scores

For each pair let `C` be the cosine matrix and `W = softmax_rows(C / 0.1) * softmax_cols(C / 0.1)`, with elementwise multiplication. A row sum of `W` is the probability of returning to that source vertex after a round trip. Column sums give the reverse direction. We fixed the temperature and penalty coefficient for this first comparison.

| Variant | Vertex score | Proposed target |
| --- | --- | --- |
| Cosine | Maximum cosine | Largest cosine |
| Cycle | Total reciprocal mass | Largest entry of W |
| Filtered | Total minus far mass | Largest retained entry of W |
| Penalty | Filtered minus far mass | Score only |
| A · Retained share | 1 − far / total | Score only |
| B · Compatible share | near / (near + far) | Score only |

Far mass comes from pairs whose two reliable labels are more than one edge apart in the anatomical graph. Unknown labels pass through. The filter keeps the original normalizers. Recomputing softmax after removal would redistribute the rejected evidence. The model uses only DINO and anatomical labels. Ground-truth maps supply evaluation targets and viewer references.

## What can anatomy distinguish?

The total reciprocal mass is the sum of near (zero or one hop), far (more than one hop) and unclassified mass (either endpoint unlabeled). A includes unclassified mass among retained matches. B looks only at matches with both endpoints labeled. Both are fractions of mass. Neither is calibrated as an overlap probability. If the source is unlabeled, total mass is zero or classified mass is zero, both shares are undefined (`NaN` in the vertex arrays).

`anatomy.csv` compares all six scores on the same vertices with defined shares. Each direction has an `all` row and one row per annotated source region. The `all` row counts excluded vertices across the entire source. Positives have a ground-truth partner, negatives have none. An empty AUROC cell means one class is missing.

The `anatomy` section of `summary.json` reports two comparisons.

- `annotated` compares any two eligible vertices in a direction. Its population can differ from the original all-vertex scores.
- `within` compares vertices of the same source region in the same direction. For this exploratory check, `within_region` requires at least 20 positives and 20 negatives. Constant scores still count as AUROC 0.5. The CSV keeps smaller groups for inspection.

`per_group` weights each valid row equally. `per_pair` averages eligible regions within a direction, then available directions within a pair, then pairs equally. Directions without a valid AUROC are skipped. The new comparison leaves correspondence predictions, retrieval scores and the original evaluation unchanged.

## Frozen inputs and checks

`cohort.npz` contains only the 107 per-vertex label arrays and JSON metadata with the graph, pairs, file hashes and reference counts. The source is [49f0197](https://github.com/angelhiguera/DeepShapeMatchingKit/tree/49f0197985eb8bea395cbfca346af4ce4ab62ed8/research-results/semantic-overlap). Labels are the `anatomical_ids` arrays from `anatomical-expansion-v1/vertices` and `official-test-anatomical/vertices`. The two JSON manifests fix the mesh and map order. Cache digests come from `e6-lambda005/validation-cache.sha256` and `official-test/evaluation.json`.

A separate alignment check reproduces the archived cosine hits in `official-test-anatomical-diagnostics` on cross-identity queries with an annotated destination and at least two annotated target regions. This subset is used only for the check. The experiment evaluates the full splits.

| Split | Vertex queries | Mapped | Both labeled | GT excluded by filter | Archived cosine hits / queries |
| --- | ---: | ---: | ---: | ---: | ---: |
| Validation | 44,698 | 13,594 | 5,663 | 31 | 4,190 / 8,480 |
| Test | 253,932 | 120,931 | 58,426 | 595 | 48,758 / 79,880 |

## Top-K correspondences and anatomical paths

Use an existing offline report from `run.py` with NumPy and SciPy installed. From the project root, give the path to your actual report, including the quotes for paths with spaces.

```sh
python3 scripts/reciprocal_overlap/topk.py "/path/to/index.html" --open
python3 scripts/reciprocal_overlap/test_topk.py
```

The optional `--out` argument selects a fresh output directory. By default the script creates `topk` next to the input. It reads the embedded JSON and never executes the input HTML. It needs one predicted destination per source and map, connected triangles and more than 50 vertices per mesh. It reconstructs shortest paths along mesh edges and normalizes distances by the square root of the area of each partial mesh. It checks the original mean errors when available. Arrays come from the offline report at float32 precision. The script does not have the full DINO similarity matrix.

### Interpreting a top K

A directed selection starts with the existing top-1 prediction per vertex. A joint selection takes the union of both directed lists and greedily keeps pairs without repeated endpoints. The same joint list is evaluated in both directions. Sets of 10, 20, 50 and 100 are prefixes of a single ranking. The rankings never use reference maps.

- `cosine` uses cosine NN. `cycle` uses the destination with the largest reciprocal contribution. `filtered` uses the largest contribution retained by the anatomical filter. Their native source scores are maximum cosine, total reciprocal mass and retained mass. A joint candidate proposed both ways uses the larger score. The last two native scores aggregate contributions over targets.
- `native` and `local` allow repeated destinations. `unique` keeps the best native proposal for each destination. `unique_local` reranks exactly that pool using neighborhood votes. For each proposal, count how many of the 50 geodesically nearest source neighbors map within the radius of the 50th neighbor of the proposed target. Multiply by the reverse count. Source centers never vote. Target centers count as inside. Ties use the native score and vertex indices.
- `cycle` as a ranking minimizes the geodesic round-trip error. `agreement` measures distance consistency with other mutual matches, excluding shared endpoints. It estimates a single scale from the median log distance ratio between mutual matches and counts agreement within a factor of 1.25. Both start with unique destinations.
- `spread` prioritizes proposals at least 0.05 apart on both meshes, then relaxes to 0.025 and finally zero if needed to fill K. The joint version starts from one-to-one local matches.
- `penalty`, `retained` and `compatible` reorder the filtered map. The last two only rank vertices with defined shares. These use the earlier penalty, A and B respectively.

### Semantic profile experiment

For each shared annotated region, follow shortest edge paths from the query to 96 farthest-point samples on its own surface. Add a representative if no sample covers a shared region. For paths reaching the region, record first arrival distance and total length spent in it. Each labeled endpoint accounts for half of its edge. An unknown endpoint does not contribute to any region. We retain the 10th, 25th, 50th, 75th and 90th percentiles of both statistics. Paths can share segments and the directions are not uniformly spaced tangent rays. How far an annotation or a cut extends can affect the profile.

The distance between profiles is the mean absolute difference across all shared components. `profile` as a map chooses the minimum-distance target over the entire other mesh, using negative distance as its score. `semantic` and `semantic_local` as rankings use the original map's unique proposals, sorting by lower profile distance or by the product of local votes multiplied by `exp(-distance / scale)`. The scale is the median distance over all cross-mesh vertex combinations. The corresponding `joint_` rankings operate on the union of both directions. If no region is annotated in both meshes, the profile and profile rankings are unavailable. Compare them on matched pairs using `has_profile`.

### Outputs

- `index.html` compares maps, rankings and tolerances. The semantic overlay draws 12 sampled paths per mesh. The blue reference path has no role in selection.
- `metrics.csv` counts correct proposals per pair, direction, method, K and tolerance. Divide `correct` by `selected` for precision. A missing ground-truth partner is a miss. Joint hits require both errors to pass. `separated_correct` greedily counts hits at least 0.05 apart in both meshes in ranking order. `pool_hits` and `max_distinct_hits` are oracle diagnostics before ranking or source filtering. The latter uses maximum bipartite matching.
- `matches.csv` stores the first 100 predictions with zero-based IDs, votes, errors and reference vertices. Filter by rank for smaller budgets. Blank errors mean missing partners. Joint rows follow the first-to-second orientation.
- `profiles.csv` is a separate retrieval check on labeled GT pairs in the same region. Compare a true destination with every other vertex in that target region. `_win` gives half credit for ties. `_r10` measures recall in the top ceil(10%) of that region and splits ties fractionally. Average these rows weighted by `queries`. Controls are minimum distance to each common region and five quantiles of distance to all its annotated vertices. This check uses target labels and GT to define evaluation groups only.
