# Line A · restricted-vocabulary annotation

## Results and decision

Neither restricted prompt improved raw anatomical agreement on the ten development meshes. A matched 44 of 68 reference-named regions using the same coarse scoring map. B matched 39 and C matched 41. Relative to A, B corrected six decisions and lost eleven previously correct decisions. C corrected seven and lost ten. Comparing C directly with B gives ten gains and eight losses. No prompt tuning or second choice among sampled responses was used.

| Development measure | A · free vocabulary | B · all targets | C · one target |
|---|---:|---:|---:|
| Raw strict agreement | 44/68 (64.7%) | 39/68 (57.4%) | 41/68 (60.3%) |
| Vertex-weighted strict agreement | 15,106/22,520 (67.1%) | 13,572/22,520 (60.3%) | 14,238/22,520 (63.2%) |
| Strict matches in exportable packets / 68 | 37 | 35 | 41 |
| Extra generic-specific limb compatibility, excluded from strict | 9 | 9 | 10 |
| Correct among 9 forelegs / 9 hind legs | 4 / 8 | 2 / 8 | 1 / 8 |
| Foreleg → hind leg / hind leg → foreleg | 3 / 0 | 6 / 1 | 4 / 0 |
| Reference-ambiguous regions named / 10 | 7 | 10 | 10 |
| Semantic abstentions on reference-named regions / 68 | 1 | 0 | 0 |
| Required geometric exclusions assigned / 2 | 0 | 2 automatic | 2 automatic |
| Validated named regions / 80 | 60 | 71 | 78 |
| Validated vertex coverage / 26,020 | 77.2% | 88.4% | 97.7% |
| Exportable meshes / 10 | 8 | 9 | 10 |
| Queries / measured query seconds | 10 / 184.2 | 10 / 176.4 | 78 / 314.0 |
| Peak allocated / reserved GPU memory, GiB | 18.57 / 19.07 | 18.58 / 19.07 | 16.91 / 17.10 |

All three arms returned parseable JSON. B's rejected cow packet contained a name without qualifying cited evidence. C produced every requested ID and all 78 eligible decisions passed validation. It used the generic leg fallback on four reference forelegs and still explicitly swapped four more. Neither B nor C used semantic abstention anywhere in the pilot. Improved export coverage therefore includes wrong names on recognizable anatomy and names on ambiguous regions. A gave three correct semantic abstentions on ambiguous regions.

As a sensitivity check on the change in visibility handling, the eight development meshes with no filtered target have 55 named reference regions. Strict A/B/C matches on those identical target sets were 37/55, 32/55 and 37/55. These paired observations on a small development cohort do not establish population-level precision.

B processed all ten meshes in one successful session (11.7 s load; 201 s allocated). C retained a genuine first query that took 106.2 s, then resumed after a filesystem text-encoding failure. The other 77 queries collectively took 207.7 s. Its two model loads took 68.8 and 13.3 s. Total allocated time across both C jobs was 437 s, including the failed session. A used 244 allocated seconds across its two productive jobs. Raw timings include image preparation and generation, and validation overhead differs slightly across runners. Compare the recorded cold-start and warm timings when budgeting the single-region workflow.

[Paired gains and losses](../../research-results/semantic-overlap/qwen-restricted-v1/comparison/paired.json) · [Per-mesh metrics and full limb confusions](../../research-results/semantic-overlap/qwen-restricted-v1/comparison/summary.json) · [All development region decisions](../../research-results/semantic-overlap/qwen-restricted-v1/comparison/regions.csv)

## Additional training meshes

**Independent human review.** The reviewer supplied all eight fox decisions in chat without seeing held-out Qwen outputs. Seven regions were named, one was ambiguous. Individual camera citations were optional for this scoring reference and were not supplied. B matched **0/7** named regions and C matched **1/7** (0 and 416 of 2,020 named-reference vertices). Both labeled the ambiguous region 1558 torso. Both called the two reviewed forelegs 631 and 690 hind legs. C also called both distal forelegs 4005 and 4007 hind legs. B's generic leg on those two is compatible but fails strict scoring. Both methods validated all eight fox regions. One independently reviewed mesh is too small to select a final strategy. [Independent fox decisions](../../research-results/semantic-overlap/qwen-restricted-v1/holdout/human-fox-comparison/regions.csv)

**Supplementary prediction-blind AI review.** Across three shapes, Codex provisionally named 20 regions, marked three anatomically ambiguous and applied one metadata exclusion. B matched 11/20 (4,192/6,711 named vertices) and C matched 12/20 (4,608/6,711). Both named all three provisional ambiguities. All three packets in each arm passed validation. Both covered 7,734/7,918 vertices. This comparison overlaps the human-reviewed fox and uses a different reference, including a different decision on 1558. The cow and lion remain awaiting independent human review. [Separate supplementary report](../../research-results/semantic-overlap/qwen-restricted-v1/holdout/provisional-comparison/summary.json)

**Decision.** Keep dataset-scale preprocessing and Semantic RnC training on hold. Restricting the vocabulary increased validated coverage but reduced strict and vertex-weighted agreement and removed semantic abstention on these examples. The independent fox provides additional evidence of limb confusion. The results support declining unattended deployment of these configurations. They do not establish a final annotation strategy or measure downstream overlap IoU.

## Development experiment

Use the ten original **training** pilot packets as development examples. A is the frozen Qwen3-VL-8B-Instruct free-vocabulary benchmark. B and C generate new predictions with its exact checkpoint, processor, greedy generation settings, BF16 precision, K=8 partition and frozen camera selection. B requests all geometrically eligible targets together. C requests one eligible target with the same global views and its original orange highlight sheet. The prompt template, arm-specific lines, target IDs and sheet order are archived. The VLM receives no reviews or shape filenames in the message.

Both interventions also change visibility handling relative to A. Before querying, inspect the original selected-view metadata for each ID. If no target image is qualified, assign insufficient_visibility with a null label and empty views. Exclude its sheet and ID from the query. Identical semantic instructions and visibility gates make B versus C the more direct test of query granularity. Differences between A and B/C in semantic performance reflect the prompt and context changes together. Report raw label agreement separately from improvements due to deterministic validation.

Separate PartField IDs may take identical labels. Score the output at the original IDs and their frozen vertex weights. No geometric merging or Group-wise RnC change is involved. Ambiguous is a semantic abstention. Named regions require a cited qualified view. For C, each response must match its requested ID before assembling the mesh. An invalid query excludes its mesh from validated coverage. Retain all raw responses, including invalid ones, and report raw name agreement for uniquely identifiable rows.

## Coarse scoring

The [complete mapping](../../scripts/semantic_overlap/restricted/coarse_mapping.json) applies identically to predicted and reviewed labels after case, whitespace and hyphen normalization. An unlisted name is unresolved. Shoulder alone does not determine torso, neck or foreleg under this vocabulary. Paw, foot, hoof, knee and thigh alone identify a limb but do not establish its position under this lexical scoring rule. The mapping uses only the supplied label, never the paired label or image. All 68 reference-named regions are mappable. A separate compatible count includes only one generic leg paired with a specific limb. An explicit front/rear swap is always an error.

Strict raw agreement divides matching coarse labels by all 68 reference-named regions (22,520 vertices when vertex-weighted). Missing, unresolved and abstaining outputs on named references contribute zero. Coverage counts validated named rows across all 80 regions or 26,020 vertices irrespective of correctness. Reference-ambiguous naming and unnecessary semantic abstentions are reported separately from the two geometric exclusions. The A rescore reproduces the supplied 44/68 under this recorded mapping. The independent item-level mapping was not supplied, so identical totals alone cannot verify all item-level decisions.

## Blinded evaluation cohort

Before inspecting B or C outputs, select one additional required training shape per size bin in ascending bin order (0, 1, 2). Exclude every development animal identity and previously selected species. Among eligible shapes choose the lowest SHA-256 of UTF-8 "restricted-holdout-v1/" followed by the mesh name. This selected three different species and identities. The [frozen manifest](../../research-results/semantic-overlap/qwen-restricted-v1/holdout-manifest.json) records OFF checksums. Prepare K=8 using the prior PartField and rendering workflows. Keep reference review blind to predictions. Three additional shapes are a small independent check, not a population-wide accuracy estimate. A final scale decision requires independently reviewed evidence.

## Marvin operations

On 12 December the old multiplexed SSH probe failed and a separate direct batch connection was denied. The user opened a fresh control connection. Read-only inspection verified scratch capacity, the prior checkpoint/input directories, and the isolated Python 3.10.8 virtual environment (shared site-packages disabled). A new experiment directory was created at `/lustre/scratch/data/s23ahigu_hpc-echomatch/qwen-restricted-Y7XnO0`. Symlinks there point to the existing private checkpoint cache, venv and input packets. rsync --ignore-existing staged code, prompt templates and pinned config. No software or checkpoint download was required. Jobs 29600203 (B) and 29600204 (C) request one A40 each. The same directory's holdout/ received the three-shape manifest, original PartField wrapper and scripts. Job 29600205 prepares only those three meshes. The submitted time limits were shortened to 7, 17 and 15 minutes respectively for backfill. Read-only queue, partition, accounting and job log checks monitor progress. All output and runtime caches are dedicated to this experiment.

A local replay caught a filename collision between the B query receipt and the final mesh receipt. While both jobs were still queued, the initial staged runner was saved as preflight-runner.py and the corrected, replay-tested runner was staged. The replay used temporary local files only. It recovered all 68 coarse reference names in each simulated restricted arm, with 10/78 model calls and two deterministic exclusions per arm. Replay output is excluded from all measured results.

Job 29600205 completed in 43 seconds. Only the three PartField transfer bundles were retrieved. Local prepare and blind-review packaging verified the OFF, PartField mesh and face labels, rendered the original 26-camera grid, selected the original qualified views, and computed weights from area-voted vertex assignments. All three geometry audits passed. The analyst made a separate visual reading of the 24 highlights before held-out Qwen inference. Its SHA-256 is `b8987ee243557480ec54c0737a7fdb138cb7c0b8ba1358b34cc75a181d55e1c1`. Its status is provisional AI review. A blank worksheet and original highlights were supplied separately for independent review. The holdout/inference/ directory received only the label-blind packets and references to the original isolated environment and runner. Jobs 29600229 and 29600230 evaluate the two frozen protocols on these three shapes. Interpret the ten-mesh development comparison before inspecting holdout scores. Keep the two sources of review evidence distinguishable.

The first C job failed after preserving its first response. The process changed its default text encoding and failed while writing the next prompt. Job 29600274 reused the identical original runner and retained query under PYTHONUTF8=1, with no change to the prompt, ordering or decoding. The runner now explicitly reads and writes UTF-8 for subsequent jobs. The original C runner is in Git commit 5083d19. squeue, sacct, sstat, tail, find and two brief in-allocation srun diagnostics were used to inspect progress; one diagnostic encountered an already-ended allocation. The development B job completed in 201 s. C's first and resumed jobs used 201 s and 236 s. The three-mesh B and C jobs completed in 87 and 96 s. rsync retrieved the dedicated result trees; locally reconstructed counts were checked against raw responses, frozen packets and vertex weights. No additional inference was needed for human review.

### Reproduce scoring from the repository root

Use the existing local rendering environment. Output directories must be new.

```bash
py="$HOME/shape-rendering/.venv/bin/python"
r=research-results/semantic-overlap/qwen-restricted-v1
"$py" scripts/semantic_overlap/restricted_score.py \
  --A research-results/semantic-overlap/qwen3-vl-k8-v1/predictions \
  --B "$r/B" --C "$r/C" --output /tmp/restricted-development-check
h="$r/holdout"
"$py" scripts/semantic_overlap/restricted_score.py --reviewed-subset \
  --reference "$h/references/human-fox.json" --archives "$h/references/weights" \
  --B "$h/B" --C "$h/C" --output /tmp/restricted-human-fox-check
```
