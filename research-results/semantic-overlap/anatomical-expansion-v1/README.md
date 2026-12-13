# Expanded anatomical supervision for PartialSMAL

The frozen fitting split has **50 undirected pairs**, of which **47 supply ordinal supervision** in at least one direction. The validation split has nine additional pairs across five separate animal identities. All endpoints come from the official training inventory. Each pair counts once, with both directional overlap maps.

| Measure | Fitting | Reserved validation |
|---|---:|---:|
| Animal identities | 24 | 5 |
| Distinct meshes | 77 | 18 |
| New Astra annotations | 64 | 18 |
| Complete undirected pairs | 50 | 9 |
| Informative in both directions | 34 | 7 |
| Informative in exactly one direction | 13 | 2 |
| Informative in neither direction | 3 | 0 |
| Eligible vertices / unique mesh vertices | 132,019 / 200,786 (65.75%) | 30,822 / 44,698 (68.96%) |
| Ordinal anchors counted across pair directions | 138,139 | 27,214 |
| Tie-only anchors | 3,914 | 0 |
| Anchors with one eligible target category | 21,892 | 3,608 |
| Anchors with zero eligible target categories | 7,240 | 0 |

An eligible vertex belongs to a high-confidence, single-category region with cited qualifying visual evidence. Each vertex receives its region by the pilot’s incident-face area vote. An anchor is informative when the eligible target categories span at least two graph distances from its anatomical category. A pair is informative when either direction has such an anchor. Reuse of an endpoint can count its anchors in multiple pairs. The three pairs without ordinal signal involve one of two meshes with zero eligible vertices, `cuts_2_dog_01` and `cuts_21_fox_01`. The latter retains its original pilot annotation.

## Files for model development and review

- The [fitting loader manifest](vertices/fitting.json) and [validation loader manifest](vertices/validation.json) each work with `AnatomicalPartialSMALDataset` and the adjacent vertex archives. Pass the official **train** directory as `data_root` for both. Each manifest contains only its own split. Both orientations have frozen map hashes.
- The [selection report](selection.md) lists every selected mesh, batch and pair. The [frozen selection](manifest.json) records identities, OFF hashes, species, size terciles, cuts, directional overlaps and source map hashes. Fitting includes all five species, all 26 cut indices and 23 / 20 / 34 meshes in the small / middle / large size terciles. Vertex count is a proxy for retained mesh size.
- The [compact review gallery](review/index.html) embeds the selected global views, anatomically colored views and individual region highlights. Open a region to see the categories, relation, confidence, cited cameras and visual justification. The HTML pages include their own image thumbnails.
- The [new Astra predictions](annotations/native-v1) contain 656 region records. The [13 original anatomical annotations](../anatomical-model/annotations) remain versioned independently. Each source annotation has an evidence receipt in [validation](validation). The preserved wolf region 860 visibility discrepancy is flagged in the gallery.
- [Coverage](coverage.json) gives per-mesh vertex counts by relation and eligible category, source file references and archive hashes. [Per-pair supervision](pair-supervision.json) reports eligible anchors, available graph-distance levels, counts and fractions in both directions. [Summary](summary.json) aggregates each split.

## Annotation and timing

The native visual annotator was **gpt-6.2-astra with high reasoning effort**, verified from the session configuration after freezing the new annotations. The [run provenance](provenance.json) supplements the family-level model information in each immutable record. Each decision used the current partial’s selected global views and all region highlights. The annotation interface showed the partial in isolation. Original region IDs and supporting cameras come from the packet. Mixed regions have a primary and secondary categories. Uncertainty records competing alternatives with a null primary. Missing qualifying views are recorded as unknown. These predictions have structural and evidence validation; anatomical accuracy has not been independently measured.

The 64 new fitting annotations took **7 min 14 s** of measured packet-inspection and recording time. The 18 validation annotations took **1 min 55 s**. Timing starts when the current packet is presented and ends on submission of its eight decisions. It includes tool round trips and incidental interruptions. Historical pilot estimates, preprocessing, rendering, gallery assembly and verification are outside these totals. Per-mesh timestamps and elapsed times are in the new records. The provenance file also gives render times and SLURM job IDs, allocation times and the PartField checkpoint digest.

Seven Marvin SLURM batches ran the existing K=8 PartField workflow on A40 GPUs. The local shape-rendering environment used the original 26 cameras, camera selection, visibility criteria, global packets and orange highlights. The final audit rechecked the packet image digests, original geometry and face-label hashes, OFF/PLY vertex order, training map hashes and disjoint identity sets. Loading every pair through the existing dataset with spectral features disabled reproduced all reported directional informative counts from the vertex arrays. No optimizer or model evaluation was run.

## Rebuild measured outputs

From the repository root with the original pilot assets and expanded packets in their recorded local locations, run the following in the existing shape-rendering environment. Vertex archives are verified on rerun. The full-resolution render and packet files remain under the local results tree. The gallery and the loader manifests with their NPZs can be used without those render files.

```sh
out=research-results/semantic-overlap/anatomical-expansion-v1
~/shape-rendering/.venv/bin/python "$out/expansion.py"
~/shape-rendering/.venv/bin/python "$out/build_review.py"
```
