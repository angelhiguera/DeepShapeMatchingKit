# Text-only fine-grained PartField naming, v1

Source: frozen anatomical expansion commit `5afd770` in `angelhiguera/DeepShapeMatchingKit`. This is the naming instruction recorded for this in-chat refinement, not a separately executed API prompt or a new visual annotation pass.

## Task
Given the mesh identifier, original PartField region ID, coarse anatomical category, original confidence/relation and visual justification, derive a concise English anatomical noun phrase identifying the structure(s) actually covered by the region. Use the existing descriptions as the only evidence. Do not reinterpret images or change the original annotation.

- Conserve the specific anatomical structures identified in the original description.
- Remove references to adjacent structures that are not part of the target region (e.g. "beside tail", "beneath shoulder", "behind muzzle").
- Retain forelimb/hindlimb distinctions, and proximal/distal distinctions if explicitly supported. Do not invent laterality, missing parts or finer detail. Remove incidental pose, cut geometry and camera wording.
- Use concise, lowercase English anatomical names. Reuse an existing name when it denotes the same structure. For regions genuinely containing several structures within one coarse category, keep the relevant noun phrases joined with "and". Do not invent boundaries or resolve ambiguity.
- Only derive training candidates for original `single_category`, `high`-confidence records. Mixed, uncertain, unknown and lower-confidence rows stay excluded. Actual vertex eligibility is determined exclusively by the original frozen `anatomical_ids >= 0` array, not by text or new visibility criteria.
- Preserve the names for the 25 eligible regions from the previous five-mesh FG-CLIP diagnostic. Keep each mesh/PartField ID unchanged. Output the derived name separately from the original annotation.

Examples (from the previous diagnostic):
- Lower lip and jaw beneath snout. -> lower lip and jaw
- Long ear projects laterally. -> ear
- Skull and upper cheek behind muzzle. -> skull and cheek
- Foreleg under shoulder beside lowered head. -> foreleg
- Ventral belly strip anterior to hips. -> belly

## Postprocessing
The raw names are in `names.tsv`. The exporter unifies six purely order-reversed conjunction variants using an explicit dictionary. This does not claim that different synonyms or partially overlapping names are identical. Group exact canonical names within each shape before calculating both numerator and denominator. All other names remain distinct, including equal-distance but differently named groups. Preserve the original coarse categories for diagnostics.

The input records were read directly from the frozen GitHub revision and named manually by ChatGPT in batches. This is a text-derived baseline, not independent human or visual anatomical ground truth. The naming results themselves are frozen for reproducibility; repeating the instruction with a generative model may produce different wording.
