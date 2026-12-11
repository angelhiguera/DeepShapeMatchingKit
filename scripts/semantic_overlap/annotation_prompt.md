# PartialSMAL region naming, version 1

You are annotating a single partial animal surface. You receive global segmentation
views plus images where orange marks exactly one target region and gray shows the
remaining visible surface. Each target image is accompanied by its original
PartField ID, camera ID, and visibility qualification from the render manifest.

Return one JSON object with a `regions` array. Include each supplied PartField ID
exactly once, including IDs without images. Each array entry has these fields.

| Field | Type and meaning |
|---|---|
| `partfield_id` | Integer copied from the target image group |
| `status` | `named`, `ambiguous`, or `insufficient_visibility` |
| `label` | Short lowercase English anatomical noun phrase for a named region, otherwise JSON null |
| `views` | Array of integer camera IDs used as evidence for this region, empty when none are available |

Use all views to locate the highlighted surface on the animal. Use the most
specific anatomical name supported by the images. Distinct regions can have
the same label. Avoid guessing laterality or completing missing anatomy.
When the visible surface supports multiple incompatible interpretations, use
`ambiguous`. When too little surface is visible, or no view qualified, use
`insufficient_visibility`. For a named region cite at least one qualified view.
Return only the JSON object.

## Caller provenance

Send only the instructions above and the keyed image groups to the annotator.
When saving its response, add the following strings to the top-level object:
`metadata_sha256` (digest of the exact metadata.json bytes), `annotator`
(model/version or human reviewer), `prompt_version` (this file, version 1),
and `segmentation_version` (actual PartField revision and clustering settings).
