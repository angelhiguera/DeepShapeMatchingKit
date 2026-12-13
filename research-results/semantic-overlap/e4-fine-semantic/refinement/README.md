# E4 text-derived semantic refinement

This package contains the manually derived names for all 95 frozen annotation records (474 high-confidence single-category region candidates, 144 raw distinct names, 138 after merging six word-order aliases). Two meshes have no candidate names. The original annotation eligibility, including visibility, must be enforced using the original vertex arrays. All 25 eligible five-mesh diagnostic names are preserved exactly. This is a new derived text baseline, not a visual reannotation.

Files:
- `names.tsv`: each line has a mesh name, TAB, and `region_id:name` entries separated by `|` (empty for two meshes).
- `fine-names.csv`: the same entries flattened with raw and canonical names.
- `annotation-prompt.md`: recorded naming instruction and provenance.
- `prepare_e4.py`: read-only verification and offline FG-CLIP export, including source hashes, complete candidate coverage, original vertex mask equality, normalized 512D embeddings, deterministic repeat check, and per-region source descriptions in the output CSV. No changes to the old data.
- `train-e4-prompt.md`: one focused Codex task for E4.

From the DeepShapeMatchingKit root, after extracting this directory (e.g. into Downloads):

```sh
results/semantic_overlap/encoder-env/bin/python ~/Downloads/e4-semantic-refinement/prepare_e4.py --out results/semantic_overlap/e4-fine-v1
```

The command expects the same frozen revision data already used for E3 and the same cached encoder used for the previous FG-CLIP diagnostic. To run source/hash/eligibility checks without invoking FG-CLIP, add `--verify-only`. Use a new output directory. The script refuses to overwrite an existing one or write inside the frozen dataset.

Checks completed here: Python compilation, 95 unique mesh entries, 474 unique mesh/region candidates, exact preservation of all 25 eligible pilot names, synthetic tests for pooling and mask preservation including an entirely empty endpoint. Full validation against local frozen NPZs and real FG-CLIP encoding must run in the user's project environment; no actual E4 training or cluster jobs were launched here.
