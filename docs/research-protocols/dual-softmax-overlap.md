# Can overlap on both shapes improve direct correspondence?

Compare F (dual softmax with both GT masks) with B (the existing target-only NN oracle). D versus B isolates the change in matcher at fixed target candidates. F versus D isolates the additional effect of restricting the source queries.

## Intervention

Run EchoMatch once per directed pair in evaluation mode. Reuse its normalized 128-dimensional descriptors across all six variants. A and B use the original Euclidean nearest-neighbor query on normalized descriptors. B restricts the target to vertices with a valid reverse annotation. For dual softmax, select the indicated rows and columns of the cosine similarity matrix before either normalization. With X indexing rows and Y indexing columns, set

```
L = cosine(X, Y) / 0.1
S = log_softmax(L, dim=0) + log_softmax(L, dim=1)
prediction[y] = original_x_index[argmax_x S[x, y]]
```

C uses all vertices. D restricts X, E restricts Y, and F restricts both. Restricting Y changes the normalization across queries, which can change the best target even for a query retained in both variants. E and F write predictions back into a full-length Y map with −1 at excluded queries. Temperature was fixed before evaluation.

## Controls and scoring

The official PartialSMAL test loader supplies both directions of 50 mesh pairs, cached DINO features, and target mesh geodesic distances. Use the same weights and cache paths as the original oracle job 29539834. The original checkpoint at update 60,000 has SHA-256 `e32ad53516aaa870652e47b60fff3b53f3bb13c76d616ca98009a0879ec6ae8d`. Each variant uses the same forward correspondence arrays. Invalid predictions on scored queries or an empty overlap abort evaluation with the direction identified.

For each correspondence, measure the target geodesic distance between the predicted and annotated vertices. Pool by correspondence count within each unordered pair and across the test set. Relative reduction against a reference is 100 × (reference error − variant error) / reference error. Count a pair as improved when its pooled error is strictly lower. Count ties separately.

## Reproduction

From the experiment checkout on Marvin, with the original checkpoint at the path in the override and the official test cache under `../data/PARTIALSMAL/test`, run on one GPU:

```sh
module load Python/3.10.8-GCCcore-12.2.0
source "$HOME/.venvs/deepshapematchingkit/bin/activate"
export WANDB_MODE=disabled MPLBACKEND=Agg OMP_NUM_THREADS=4
python test.py --opt options/echo_match/test/echo_match_psmal_dino.yaml \
  --override options/echo_match/overrides/wacc0_dual_softmax.yaml
```

The evaluator writes `directions.csv`, `pairs.csv`, `summary.csv`, and `comparison.png` under `results/echo_match/echo_match_psmal_dino_wacc0_dual_softmax50_/`.

## Results

Marvin job 29667380 completed on one NVIDIA A40 using Python 3.10.8 and PyTorch 2.3.0+cu121. All six variants produced valid predictions on all 120,931 scored correspondences across 100 directions. No source or target candidate set was empty. Across 69 directions, the reverse mask excluded 161 annotated target observations (0.13%). These queries remain in every metric. In B, D and F the exact GT target was unreachable for those observations.

| Variant | Pooled error | Reduction vs A | Reduction vs B | Pairs improved / worsened vs A | Pairs improved / worsened vs B |
| --- | ---: | ---: | ---: | ---: | ---: |
| A · NN | 0.047518 | 0.00% | −15.93% | 0 / 0 | 2 / 48 |
| B · NN, X | 0.040989 | 13.74% | 0.00% | 48 / 2 | 0 / 0 |
| C · Dual | 0.047895 | −0.79% | −16.85% | 23 / 27 | 12 / 38 |
| D · Dual, X | 0.038987 | 17.95% | 4.88% | 49 / 1 | 48 / 2 |
| E · Dual, Y | 0.049580 | −4.34% | −20.96% | 17 / 33 | 10 / 40 |
| F · Dual, X and Y | 0.039230 | 17.44% | 4.29% | 49 / 1 | 43 / 7 |

Each self-comparison has 50 ties. Every other comparison against A or B has zero ties. A's serialized point maps and geodesic-error arrays match the original run byte-for-byte. B matches the archived restricted-NN mean at its published four-decimal precision (0.0410). The original percentage reduction used rounded means. This table uses the full-precision values.

**Both masks beat the existing NN oracle on this checkpoint.** F improved on B for 43 of 50 pairs. At fixed dual-softmax matching, adding the source mask to D improved 28 pairs but increased the correspondence-weighted mean error by 0.62%. D gave the lowest pooled error. These comparisons support target-restricted dual softmax for this test set. They do not measure performance with predicted masks.

![Mean geodesic error for the six direct matchers](../../research-results/dual-softmax/comparison.png)

[Full summary](../../research-results/dual-softmax/summary.csv) · [Unordered pairs](../../research-results/dual-softmax/pairs.csv) · [Directed maps and overlap counts](../../research-results/dual-softmax/directions.csv)
