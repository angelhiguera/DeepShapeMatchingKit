# Anatomical label consistency across ground-truth correspondences

Among mapped correspondences with reliable anatomical labels at both endpoints, **91.69% shared the same category in training and 92.04% in validation**. Both-endpoint coverage was 45.08% and 41.66%, respectively. These agreement percentages apply to the jointly annotated subset. The remaining mapped correspondences have unknown agreement.

| Split | Pairs (directions) | All mapped | Both reliable (% of mapped) | Distance 0 | Distance 1 | Distance 2 | Distance 3 | Distance 4 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Training | 94 (188) | 183,250 | 82,601 (45.08%) | 91.69% | 5.41% | 1.54% | 0.64% | 0.72% |
| Validation | 9 (18) | 13,594 | 5,663 (41.66%) | 92.04% | 7.42% | 0.55% | 0.00% | 0.00% |

Distance counts edges on the fixed anatomical graph. Of 451 validation mismatches, 420 linked adjacent categories and the other 31 were two edges apart. In training, 593 correspondences were four edges apart; all linked head and tail. [Visual diagnosis of the cow–dog head–tail mismatches](cow07-dog09/README.md) · [Exact distance counts](distances.csv) · [Coverage](coverage.csv)

## Most frequent mismatches

The table ranks unordered category pairs because neither endpoint is an anatomical reference label. Counts retain every directed map occurrence. Percentages use all **6,867 training mismatches** or **451 validation mismatches** as the denominator.

| Rank | Training categories | Count (% of mismatches) | Validation categories | Count (% of mismatches) |
|---|---|---:|---|---:|
| 1 | Torso ↔ foreleg | 1,427 (20.78%) | Torso ↔ foreleg | 198 (43.90%) |
| 2 | Head ↔ neck | 1,037 (15.10%) | Head ↔ neck | 139 (30.82%) |
| 3 | Torso ↔ hindquarters | 718 (10.46%) | Hindquarters ↔ tail | 55 (12.20%) |
| 4 | Torso ↔ hind leg | 717 (10.44%) | Torso ↔ hindquarters | 28 (6.21%) |
| 5 | Hindquarters ↔ tail | 621 (9.04%) | Torso ↔ hind leg | 25 (5.54%) |

A disagreement means that the two frozen category assignments differ at mapped vertices. The comparison cannot determine whether either assignment is objectively incorrect. Mismatch counts also depend on how often each anatomical region is mapped and reliably labeled. [All category pairs with both source-to-target counts](mismatches.csv)

## Protocol and reproduction

Both original directional maps for every frozen pair are included, including same-identity pairs. Each source vertex with a nonnegative map index contributes one mapped occurrence. Reverse-direction maps are read independently. Multiple source vertices mapping to the same target each contribute once. Counts pool directed occurrences with equal weight within each split.

The source and its mapped target must each have a nonnegative frozen anatomical ID. These IDs encode eligible high-confidence single-category regions; −1 means the label is unavailable for this comparison. The script verifies the two pinned manifests and the hashes of maps, meshes, annotation sources and aligned vertex archives. It also checks the frozen category order and graph distances. An independent count using the map entries and shortest paths reconstructed from the graph edges reproduced the coverage, all distance counts and the directed mismatches. [Direction-level results](directions.csv) · [Anatomical graph](../../../scripts/semantic_overlap/anatomy.py) · [Analysis script](analyze.py)

From the repository root, run with Python and NumPy. The default data location is `results/semantic_overlap/descriptor-eval/train`; supply `--data-root` to use another copy containing the same frozen `maps/` and `shapes/` files.

```sh
PYTHONPATH=. python research-results/semantic-overlap/annotation-consistency/analyze.py
```
