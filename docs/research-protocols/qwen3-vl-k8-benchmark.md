# Line A automated annotation benchmark · 12 December 2026

**Decision.** Qwen3-VL-8B-Instruct at the pinned revision and original prompt is unsuitable for unattended annotation of the 255 training meshes. The pilot ran on ten train-only shapes in BF16. The model produced formatted responses reliably, but frequently misidentified the highlighted anatomy and named ambiguous regions. Keep the 255-mesh preprocessing and semantic training on hold. The BCE-only test IoU of 0.682161 remains the baseline for the later training experiment.

## Ten-mesh results

All ten responses were parseable JSON and supplied every required integer ID exactly once. Eight passed the export contract. The two failures were on the two meshes containing a visibility-excluded region. Raw-label scoring below reads each unique model row even when another row invalidated its packet. Usable-label scoring counts all rows of a rejected packet as unavailable. Both use the same denominator of 68 reference-named regions or 22,520 reference-named vertices.

| Agreement on reference-named regions | Reviewed-v1 | Reviewed-v2 |
|---|---:|---:|
| Raw exact | 21/68 (30.9%) | 22/68 (32.4%) |
| Raw anatomical, frozen synonyms | 23/68 (33.8%) | 24/68 (35.3%) |
| Raw vertex-weighted exact / anatomical | 31.3% / 34.1% | 33.0% / 35.8% |
| Usable exact | 17/68 (25.0%) | 18/68 (26.5%) |
| Usable anatomical | 19/68 (27.9%) | 20/68 (29.4%) |
| Usable vertex-weighted exact / anatomical | 25.2% / 28.0% | 26.9% / 29.7% |
| Exact usable decisions, including abstentions | 20/80 (25.0%) | 21/80 (26.3%) |

The wolf revision accounts for the one additional match. The model called the revised cow neck region “shoulder”. The frozen synonyms credited “front leg” for foreleg and “abdomen” for belly. In a separate sensitivity check, accepting “snout” for “muzzle” on lion 4080 gives 25/68 raw anatomical agreement and 21/68 usable agreement against v2. Both terms describe the projecting nose and mouth in that region. Broader/narrower pairs such as head/forehead and torso/back were kept distinct.

Qwen named 75/80 regions in raw responses (93.75%), spanning 24,517/26,020 vertices (94.22%). It named **7 of 10** reference-ambiguous regions and abstained on the other three. On the 68 reference-named regions it abstained once, on fox paw 4019. The two geometric exclusions received “head” (cow 614, no qualifying evidence) and “ambiguous” (cow 1738, wrong status). Neither supplied the required geometric abstention. These two decisions measure compliance with the visibility rule.

After packet validation, 60/80 named regions supply coverage of **20,097/26,020 vertices (77.24%)**. Four accepted abstentions exclude 1,051 vertices, and the two invalid packets exclude 4,872 more. Six names on reference-ambiguous regions survive validation, so coverage alone overstates quality. Of nine reference forelegs, four received a foreleg synonym, three were called hind leg and two received thigh or knee. Of nine hind legs, eight were recognized and one was called shoulder. Among eight generic legs the model specified six hind legs, one foreleg and one thigh. The smoke cow's tail also received hind leg.

| Mesh | Raw anatomical matches / reference named (v2) | Usable vertex coverage | Inference seconds |
|---|---:|---:|---:|
| cuts_0_cow_02 | 4/8 | 100.0% | 21.25 |
| cuts_10_wolf_01 | 3/7 | 87.1% | 19.24 |
| cuts_11_lion_04 | 2/8 | 100.0% | 17.55 |
| cuts_12_cow_04 | 3/6 | 0.0% | 18.13 |
| cuts_13_cow_07 | 1/7 | 0.0% | 17.95 |
| cuts_18_fox_04 | 4/5 | 100.0% | 18.11 |
| cuts_21_dog_09 | 0/5 | 100.0% | 18.00 |
| cuts_22_dog_05 | 2/8 | 100.0% | 17.89 |
| cuts_7_dog_05 | 4/8 | 100.0% | 18.14 |
| cuts_8_fox_02 | 1/6 | 66.1% | 17.90 |

**Compute and storage.** Total measured mesh processing was 184.15 seconds (mean 18.42, range 17.55–21.25). The two loads took 23.38 and 12.15 seconds. The successful runner sessions took 220.22 seconds together, and SLURM allocated 244 seconds (4 min 4 s) across both jobs. The hardware probe and failed startup consumed another 38 allocated seconds. Peak PyTorch allocated/reserved memory was 18.57/19.07 GiB. One load plus 255 pilot-mean mesh times projects to **1.31 A40 GPU-hours** for inference, excluding queueing, packet generation, retries, human review and training. Final HF/venv disk use was 17.53 GB / 5.03 GB. The ten inference input packets occupy 11.86 MB of logical data and the retrieved prediction records 67.5 kB. At pilot density, 255 packets require about 302 MB, with roughly 1.7 MB for prediction records using a straight-line estimate that repeats session metadata.

[Raw, validated and invalid-response records](../../research-results/semantic-overlap/qwen3-vl-k8-v1/predictions/) · [Reviewed-v1 disagreements](../../research-results/semantic-overlap/qwen3-vl-k8-v1/v1/disagreements.md) · [Reviewed-v2 disagreements](../../research-results/semantic-overlap/qwen3-vl-k8-v1/v2/disagreements.md) · [Per-region rows and raw labels](../../research-results/semantic-overlap/qwen3-vl-k8-v1/v2/regions.csv) · [Runtime packages](../../research-results/semantic-overlap/qwen3-vl-k8-v1/runtime/pip-freeze.txt)

The disagreement reports include compact previews and links to the full local originals. Representative cases include the [cow tail called hind leg](../../research-results/semantic-overlap/qwen3-vl-k8-v1/v2/views/cuts_0_cow_02-1562.webp), [foreleg called hind leg](../../research-results/semantic-overlap/qwen3-vl-k8-v1/v2/views/cuts_0_cow_02-4335.webp) and [dog paw called hoof](../../research-results/semantic-overlap/qwen3-vl-k8-v1/v2/views/cuts_21_dog_09-826.webp). These ten provisional reference meshes support a decision about this configuration. They do not measure held-out accuracy or downstream overlap IoU.

## Reviewed comparison

Reviewed-v2 is a provisional comparison reference. It retains the v1 source NPZ hashes for vertex weights. No new NPZ or FG-CLIP features were generated. Both references have 68 named, 10 ambiguous and 2 visibility-excluded regions. Only these anatomical labels differ.

| Mesh and region | v1 → v2 | Original evidence |
|---|---|---|
| cuts_10_wolf_01 · 266 | leg → hind leg | The tail, rump and paired rear limbs are visible. Views 15 and 11 show the highlighted lower limb attached under the rump. [Three qualified views](../../results/semantic_overlap/pilot/local/cuts_10_wolf_01/packet/region_266.png) |
| cuts_13_cow_07 · 1819 | chest → neck | The highlighted strip extends from behind the lower jaw along the ventral neck. Its caudal end approaches the chest. Views 9 and 13 show the anterior attachment. [Three qualified views](../../results/semantic_overlap/pilot/local/cuts_13_cow_07/packet/region_1819.png) |

These links open the original local evidence. The packet receipts in Git identify those images by digest.

## Reproducing the benchmark

From the repository root, run the staging command in an existing local rendering environment. The destination must be new. This session already staged this directory.

```bash
~/shape-rendering/.venv/bin/python scripts/semantic_overlap/vlm_packets.py results/semantic_overlap/qwen3-vl-k8-inputs
```

Staging used the ten committed packet receipts including the original cow's separate render directory. The transfer set contains the index, prompts, render metadata, receipts and 90 PNGs. Its logical size is 11,859,219 bytes. No reference annotations are staged. Each model call receives just one original prompt, then the global sheet and eight region sheets in the receipt order.

Use one NVIDIA A40 under SLURM. Before setup, check scheduler GPU types and partition limits, free scratch space and quota, Python module availability, existing approved checkpoint caches and CUDA driver support. Record commands and replies in the operations log. Check allocated GPU, driver and VRAM with nvidia-smi in SLURM. The four weight shards total 17,534,339,512 bytes (16.33 GiB). Reserve additional space for the CUDA wheel environment, pip temporary files, tokenizer and outputs. A40 feasibility depends on actual preprocessing and peak memory. [Pinned model card](https://huggingface.co/Qwen/Qwen3-VL-8B-Instruct/tree/0c351dd01ed87e9c1b53cbc748cba10e6187ff3b)

After capacity checks and download approval, use a fresh directory under Marvin project scratch. Stage only the ten inputs (as inputs/) and the following scripts from scripts/semantic_overlap: vlm_setup.sh, vlm_inference.sbatch, vlm_inference.py, vlm_packets.py, annotate_regions.py, export_annotation.py and qwen3_vl.json. From that directory run:

```bash
bash vlm_setup.sh > setup.log 2>&1
sbatch --parsable vlm_inference.sbatch --mesh cuts_0_cow_02
```

Use the scheduler's verified A40 constraint when the partition offers multiple GPU types. The runner checks the actual GPU. Setup uses a private venv and HF cache. Inference uses only cached files. The config pins the model, processor and tokenizer to one revision, requests BF16 and greedy decoding, and uses the pinned processor's fast image defaults. The runtime record includes the resolved image settings and generation defaults. The SLURM log records the driver. Inspect raw.txt, validated.json or the validation error, the image dimensions, token counts, memory and elapsed seconds. Compare cited cameras and highlighted structures to the original cow sheets. Proceed only after that inspection.

```bash
sbatch --parsable vlm_inference.sbatch
```

The second submission reuses the smoke result and loads the model once for the other nine. A completed invalid model response is retained as a result. An interrupted attempt remains on disk. A rerun verifies inputs, takes an exclusive run lock and processes pending meshes. Any different prompt, decoding or checkpoint requires a separate run. Archive the job logs and retrieve predictions/ into a new local experiment directory. Use sacct elapsed time for allocated GPU hours including startup. Keep queue time separate.

## Evaluation

Run on the Mac after retrieval, setting RUN to the retrieved predictions directory and REPORT to a new local report root.

```bash
for v in 1 2; do
  ~/shape-rendering/.venv/bin/python scripts/semantic_overlap/vlm_score.py \
    --inputs results/semantic_overlap/qwen3-vl-k8-inputs --run "$RUN" \
    --archives results/semantic_overlap/pilot/annotations \
    --reference "docs/research-protocols/manifests/partialsmal-k8-reviewed-v$v.json" \
    --output "$REPORT/v$v"
done
```

The primary label denominator is all reference-named regions, including model abstentions and invalid packets as failures. Exact scoring folds case, whitespace and hyphenation. Anatomical scoring adds a frozen same-structure synonym table in vlm_score.py. Leg, foreleg and hind leg remain distinct. All-decision agreement additionally counts matching abstention categories. Region weights come from the frozen original vertex-to-PartField assignments. Coverage divides usable predictions by all 26,020 vertices. A packet failing validation supplies zero usable supervision. Inspect raw text for the remaining rows of such packets before interpreting aggregate differences. Missing and unexpected ID counts refer to parseable rows. Invalid JSON has no inspectable IDs.

Report the two visibility-constrained decisions separately from naming an ambiguous region and abstaining on a reference-named region. Per-mesh status transitions and vertex counts by predicted status quantify coverage lost to ambiguity, visibility and invalid output. The CSV and Markdown index link to the original evidence. Inspect any additional proposed synonyms independently and report sensitivity separately. Describe recurrent limb errors and false naming alongside coverage before recommending a scale run. Keep prompt development and future evaluation meshes separate.

Extrapolate the timed ten-mesh mean to 255 meshes with one model load. Record hardware, variance, queue and setup exclusions, and assumed batch reuse. Staged packet storage at this pilot mean projects to about 302 MB for 255, excluding new renders, environment, checkpoint, outputs and training artifacts. The measurements and scale estimate for this run appear above.

## Operations and verification

- Mac checked the branch and base commit, inspected both corrected image sheets, verified packet and render digests, and retrieved public HF file metadata only.
- The initial batch SSH probe encountered sandbox DNS restrictions. The network-enabled retry to gpu.marvin.hpc.uni-bonn.de port 22 timed out. No remote command ran and no SLURM job was submitted.
- A temporary local reference replay exercised the runner, interrupted-batch resume by running one mesh then the remaining nine, both scoring references, and strict invalid-ID/JSON branches. The v1 replay scored 68/68 named agreements against v1 and 66/68 against v2, with 86.5488% usable vertices. These figures test the scorer. They do not measure Qwen. Temporary replay predictions were discarded.

### Marvin follow-up

The user established the multiplexed session on login03. Read-only preflight used hostname, df, sinfo, module avail/load, quota, lfs quota/project, ls, find and HTTPS HEAD requests. Scratch had 86 TiB free at inspection. User/group quota output showed zero explicit limits and project ID was 0. No selected checkpoint was found in the checked project and default user HF cache. mktemp created `/lustre/scratch/data/s23ahigu_hpc-echomatch/qwen3-vl-k8-4TmXpg`. rsync --ignore-existing staged only the inference code/config and ten label-blind packets there. Job 29599406 checked the allocated A40, reporting 46,068 MiB VRAM and driver 580.65.06. Python module 3.10.8 was available. After explicit approval, bash vlm_setup.sh started the checkpoint and dependency setup there with a dedicated venv, HF_HOME and temporary/cache paths.

Job 29599414 failed before generation because the pinned tokenizer library attempted a repository metadata lookup in offline mode. The remedy resolved the pinned cache snapshot to its local path before loading the processor and model. The failed run and its log remain in place. mkdir, ln -s and rsync --ignore-existing staged the fixed runner in offline-run/ within the same private directory, reusing that experiment's inputs, HF cache and isolated venv. Both model and tokenizer still used the same pinned revision. The private venv reported include-system-site-packages=false. Setup completed pip check, saved pip freeze, and fetched the 14 specified checkpoint files. At setup completion du -sh reported 17G for hf, 3.8G for the venv and 8K for setup-tmp.

Job 29599422 completed the first cow on the A40. Input sheets went from 1536 × 552 to 1536 × 544, with 7,708 prompt tokens and 381 generated tokens. All original IDs were present and all named regions cited at least one qualified view. Inspection of the original sheets confirmed head and ear predictions, but the model named both the tail (1562) and the front limb (4335) “hind leg”. It cited the same three camera IDs for every target. Loading took 23.38 s, inference including preprocessing and validation took 21.25 s and peak allocated/reserved memory was 18.57/19.07 GiB. The generation log records ignored sampling-only defaults under greedy decoding and disabled on-disk CUDA kernel caching. No decoding settings changed. Following visual inspection, job 29599433 requested 20 minutes on one A40 and resumed the nine remaining packets.

Job 29599433 completed in 188 allocated seconds. sacct, squeue, tail, find, cat and du monitored the runs and recorded accounting. rsync retrieved pip-freeze.txt and the predictions tree (excluding the transient lock). Both references were scored locally from the downloaded raw responses and frozen vertex archives. No test split, dataset-scale annotation or model training was used.
