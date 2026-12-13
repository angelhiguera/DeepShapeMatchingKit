# Full-fitting anatomical annotations

The 88 newly annotated fitting meshes add 152,405 eligible vertices and 43 informative pairs. Across both expansions, 90 of 94 fitting pairs provide an ordinal comparison in at least one direction. An informative anchor has eligible targets at two or more graph distances. Every fitting pair remains eligible for BCE.

| Measure | Original fitting | Additional fitting | All fitting |
| --- | ---: | ---: | ---: |
| Distinct meshes | 77 | 88 | 165 |
| Undirected pairs | 50 | 44 | 94 |
| Informative in both directions | 34 | 36 | 70 |
| Informative in one direction | 13 | 7 | 20 |
| Informative in neither direction | 3 | 1 | 4 |
| Eligible / total unique vertices | 132,019 / 200,786 | 152,405 / 224,932 | 284,424 / 425,718 |
| Eligible high-confidence single regions | 379 | 444 | 823 |
| Excluded mixed regions | 153 | 166 | 319 |
| Excluded uncertain regions | 31 | 46 | 77 |
| Excluded unknown regions | 18 | 22 | 40 |
| Excluded lower-confidence single regions | 35 | 26 | 61 |
| Total excluded regions | 237 | 260 | 497 |

Counting eligible anchors once per pair direction gives 274,700 informative anchors, 4,451 with tied distances only, 36,120 with a single target category and 8,319 with no target category. No fitting pair consists exclusively of tied comparisons. Four pairs have an empty endpoint and thus zero auxiliary loss. The new one contains `cuts_20_fox_04`, whose cropped limbs and central appendage could not be localized confidently. The reserved nine pairs retain 30,822 eligible vertices on 18 meshes across five identities. [Coverage breakdown](summary.json) · [Per-mesh counts and hashes](coverage.json) · [New pair directions](pair-supervision.json) · [Original pair directions](../anatomical-expansion-v1/pair-supervision.json)

## Visual evidence and provenance

The visual annotator used native gpt-6.2-astra with high reasoning effort, as in expansion v1. Each partial was inspected individually using its selected global views and all eight PartField region highlights, with supporting camera IDs recorded for each decision. The annotation prompt was recovered verbatim from the original message. Sampling parameters and exact serving snapshot were unavailable. The 704 decisions have structural and evidence checks. Independent anatomical accuracy is unmeasured. [Canonical instructions](annotation-prompt.md) · [Prompt sources and SHA-256](prompt-provenance.json) · [88 source annotations](annotations/native-v2) · [Review gallery](review/index.html) · [Original 95 reviews](../anatomical-expansion-v1/review/index.html)

The frozen additional inventory comes from the E3 experiment at `d0f2bf9`. Seven isolated Marvin A40 batches reproduced the v1 PartField commit, clean tracked tree, checkpoint, config and K=8 hierarchy parameters. The local renderer used the original 26 cameras, up to three selected views, and the original minimum of 256 pixels and 5% of foreground area for a qualifying region. All 88 receipts matched the original packet prompt template. Rendering took 231.774 seconds. Packet inspection and recording took 650.768 seconds including tool calls, user updates and interruptions. [Frozen inventory](manifest.json) · [Batch, renderer, model and timing receipts](provenance.json) · [Marvin accounting](slurm-accounting.txt)

The exporter verified OFF and transferred bundle hashes, original triangle indexing and PLY vertex order, all eight original region IDs, face-label and packet-image hashes, and the map digests in both directions. The original area-weighted incident-face vote supplies each vertex's region. A vertex receives supervision only for a high-confidence single category with a cited qualifying camera. The complete loader reproduced the four anchor-count buckets from the vertex arrays for all 188 fitting and 18 reserved directions. All 95 previous annotations and archives were checked against their original hashes. The 77 existing fitting archives are referenced by relative links in the full-fitting directory. [Full fitting manifest](vertices/fitting.json) · [Additional fitting manifest](vertices/additional_fitting.json) · [Original validation manifest](../anatomical-expansion-v1/vertices/validation.json)

## Reproduction

Run from the repository root. In the original local rendering environment, run `prepare_packets.py inventory` in this directory to create the seven batch inputs. Stage those batch directories in a fresh Marvin scratch directory. From each batch directory on Marvin, run the archived PartField wrapper as follows.

```bash
sbatch --gres=gpu:a40:1 --mem=12G --time=00:07:00 partfield_pilot.sbatch "$PWD/partfield" "$PWD/manifest.json"
```

Retrieve each batch's `partfield/batch.json` and `partfield/bundles/` under its local batch directory. Run `prepare_packets.py render` using the original macOS VTK environment. Frozen render metadata includes the original absolute source paths. Rebuilding the exact packet hashes therefore requires the recorded checkout location. With the retained original packets, these commands verify and rebuild the frozen supervision and gallery.

```bash
out=research-results/semantic-overlap/anatomical-expansion-v2
~/shape-rendering/.venv/bin/python "$out/freeze.py"
~/shape-rendering/.venv/bin/python research-results/semantic-overlap/anatomical-expansion-v1/build_review.py --expansion-v2
python "$out/check_loader.py"
```

The loader audit uses the shape-matching Python environment, the official training shapes and maps, and the committed archives. The compact gallery embeds its images and works offline.
