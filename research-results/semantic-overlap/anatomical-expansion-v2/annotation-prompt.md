Act as the visual annotator yourself, using native image understanding rather than an external API.



Use the existing seven-node anatomical model:

- head
- neck
- torso
- hindquarters
- foreleg
- hind leg
- tail

Graph edges:

- head — neck
- neck — torso
- torso — hindquarters
- hindquarters — tail
- torso — foreleg
- hindquarters — hind leg

For each region, inspect the global and individual highlighted images and record:

- Original PartField region ID.
- Primary anatomical category.
- Secondary anatomical categories, if present.
- Relation type: single_category, composition, uncertainty or unknown.
- Alternative identities if uncertain.
- Confidence.
- Supporting camera IDs.
- Brief visual justification.

Distinguish anatomical composition from uncertainty.



Do not force a category when evidence is insufficient.



Pay particular attention to forelimb versus hindlimb identity.



Annotate every partial mesh independently. Do not use complete animals, reconstructed animals, other cuts of the same identity or ground-truth correspondences to resolve anatomical ambiguity.
