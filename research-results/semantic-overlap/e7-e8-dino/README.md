# Direct DINO input to the overlap head

The protocol fixes a four-arm comparison on nine reserved validation pairs. E7 adds projected DINO to the BCE head. E8 adds the same path to E5's full anatomical supervision. The primary endpoint is the within-seed interaction in validation IoU at 15,200 optimizer updates. [Experimental protocol and commands](protocol.md)

## Observations on reserved validation

E8 reached mean IoU **0.5780** at the fixed endpoint and improved over E5 in all three seeds. The increase in the marginal IoU benefit of anatomical supervision was smaller and changed sign across seeds. The table gives absolute IoU differences. The last row uses sample SD across paired seeds.

| Seed | DINO with BCE, E7 − E2 | DINO with anatomy, E8 − E5 | Anatomy with DINO, E8 − E7 | Anatomy originally, E5 − E2 | Interaction |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1234 | −0.0009 | +0.0468 | +0.0556 | +0.0079 | +0.0477 |
| 42 | +0.0597 | +0.0118 | +0.0315 | +0.0793 | −0.0478 |
| 2027 | −0.0038 | +0.0471 | −0.0068 | −0.0577 | +0.0509 |
| Mean ± SD | +0.0183 ± 0.0358 | +0.0353 ± 0.0203 | +0.0268 ± 0.0315 | +0.0098 ± 0.0685 | +0.0169 ± 0.0561 |

The BCE interaction favored the new architecture in every seed, with a mean of −0.0602 ± 0.0141. E8 also gained 0.0441 in mean mask recall over E5. Within the widened architecture, adding anatomy increased mean strict agreement from 0.7253 to 0.9422, reduced direct geodesic error from 0.3081 to 0.2754, and raised recall at the 10% candidate budget from 0.4141 to 0.5039. E5 still had the lowest mean geodesic error (0.2603) and the highest mean 10%-budget recall (0.5469). [All overlap, descriptor and gradient metrics](endpoints.md) · [Within-seed differences](paired-endpoints.csv) · [Validation scores by checkpoint](per-seed.csv)

At the endpoint, the mean extractor BCE gradient norm was 8.48 in E7 and 7.91 in E8. The 0.1-weighted anatomical probe gave norms of 0.90 and 0.44 respectively. Mean gradient cosines were 0.046 and 0.039, with sample SDs of 0.266 and 0.194. The E7 anatomical gradient is diagnostic only. [Gradient probes and overlap curves](curves.csv)

![Reserved validation overlap and common fitting trajectories](overlap-trajectories.png)

![Validation geodesic error and recall by candidate budget](descriptor-trajectories.png)

## Training loss and stopping replay

All six runs completed 15,200 updates. Their 91,200 scalar loss rows occupy 10.17 MB as CSV and 2.81 MB compressed. Every row was checked against the sample-order receipt, learning rate and summed objective. Each compressed log matches the original CSV byte for byte after decompression. The full histories are under each arm and seed. [Training window averages](training-loss-windows.csv)

Minimum monitored validation BCE occurred at step 3,000 in all E7 runs and at 4,500, 2,500 and 2,000 in E8 seed order. From those minima to 15,200, validation BCE increased in all six runs while common fitting BCE decreased. The illustrative three-check patience rule would have triggered at 4,500 in E7 and at 3,000, 4,000 and 3,500 in E8. E8 seed 1234 later reached a lower BCE at 4,500, illustrating how a short patience can miss a later improvement. All primary comparisons use the fixed endpoint. [Retrospective replay](stopping-replay.csv)

![Training-window and validation objectives by seed](objective-trajectories.png)

## Interpretation and limitations

Direct DINO input improved overlap IoU consistently in the fully supervised arm on these nine pairs. The positive mean IoU interaction is compatible with the hypothesis that DINO makes anatomical supervision more useful for overlap, but its seed variation limits that conclusion. The encoder produced better anatomical ranking and coarser localization under E8 than E7. E5 retained an advantage over E8 on average for precise retrieval. The ablation adds 114,816 trainable parameters, so the E8−E5 improvement could reflect capacity as well as access to DINO. A parameter-matched control could distinguish those explanations. All seeds share five validation identities.

## Measured Marvin runtimes

| Seed | E7 allocated runtime | E8 allocated runtime | E7 queue | E8 queue |
| --- | ---: | ---: | ---: | ---: |
| 1234 | 12m37s | 18m07s | 38s | 38s |
| 42 | 13m06s | 18m25s | 38s | 38s |
| 2027 | 13m17s | 18m00s | 38s | 13m52s |
| Mean runtime | **13m00s** | **18m11s** | | |

All six jobs exited successfully. Submission to final completion took 31m52s. Use about 13 minutes for a comparable BCE run and 18–19 minutes for full anatomical supervision on one A40, plus actual queue delay. [Slurm accounting](slurm-accounting.txt)

## Verification and provenance

The original and widened networks have 707,841 and 822,657 trainable parameters. For seeds 1234, 42 and 2027, the common tensors and the common part of the widened refinement layer reproduced the archived initial-weight digest. The original network strictly loaded the seed-42 E5 endpoint checkpoint. The component suite passed 12 tests, including the network-level gradient, symmetry and annotation-free inference checks.

The CPU scoring preflight verified all 54 validation caches and reproduced every archived directional descriptor metric for E2 seed 42 at step 2,500. The maximum absolute difference across the 18 directions was zero. [Preflight receipt](scoring-preflight.json)

Marvin staging directory is `/lustre/scratch/data/s23ahigu_hpc-echomatch/semantic-pilot-v1/e7-e8-dino-dFCgkH`. Full-input A40 smoke job is 29626919. [Staged source digests](staged-code.sha256)

The smoke completed in 8m17s on an A40. It verified all 94 fitting pairs, the nine reserved validation pairs, historical manifests and exposures, and the 15,200-step order digest. Four fitting updates covered an informative original pair, an empty anatomical case, an informative newly annotated pair and a BCE-only step. The projection had a finite nonzero gradient on all four updates. Removing supervision fields gave identical outputs. All six jobs were submitted after the smoke passed. [Smoke](smoke.json) · [Common and full initializations](initializations.json) · [Sampler parity](sampler-parity.json) · [Marvin job IDs](training-jobs.tsv)
