"""Verification and batch attachment for the frozen fine-name archive."""
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

ROOT = Path("research-results/semantic-overlap/e4-fine-semantic")
ARCHIVES = ROOT / "archives"
ORIGINAL = Path("research-results/semantic-overlap/anatomical-expansion-v1")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify():
    summary = json.loads((ARCHIVES/"summary.json").read_text())
    assert digest(ORIGINAL/"coverage.json") == summary["source_coverage_sha256"]
    for file,key in (("names.tsv","names_sha256"),("annotation-prompt.md","prompt_sha256")):
        assert digest(ARCHIVES/file) == digest(ROOT/"refinement"/file) == summary[key]
    with (ARCHIVES/"regions.csv").open() as stream:
        regions = {(r["mesh"],int(r["partfield_id"])):r["canonical_name"] for r in csv.DictReader(stream)}
    with np.load(ARCHIVES/"text_embeddings.npz",allow_pickle=False) as table:
        texts = dict(zip(table["texts"],table["embeddings"]))
        assert len(texts)==len(table["texts"])==summary["unique_canonical_eligible_names"]
        np.testing.assert_allclose(np.linalg.norm(table["embeddings"],axis=1),1,atol=1e-6)
    seen=set()
    for split in ("fitting","validation"):
        manifest=json.loads((ORIGINAL/"vertices"/(split+".json")).read_text())
        eligible=groups=0
        for mesh,info in manifest["meshes"].items():
            path=ARCHIVES/(mesh+".npz")
            assert mesh not in seen and digest(path)==summary["archive_hashes"][mesh]
            seen.add(mesh)
            original=ORIGINAL/"vertices"/path.name
            assert digest(original)==info["archive_sha256"]
            with np.load(path,allow_pickle=False) as z, np.load(original,allow_pickle=False) as old:
                ids=z["region_ids"]; names=z["group_names"]; anatomy=old["anatomical_ids"]
                assert ids.dtype==np.int64 and np.array_equal(ids>=0,anatomy>=0)
                assert np.array_equal(z["anatomical_ids"],anatomy)
                raw=z["vertex_partfield_ids"]
                assert np.array_equal(raw,old["vertex_partfield_ids"])
                assert np.array_equal(np.unique(ids[ids>=0]),np.arange(len(names)))
                assert len(set(names))==len(names)
                for i,name in enumerate(names):
                    assert np.array_equal(z["text_embeddings"][i],texts[name])
                    assert all(regions[mesh,int(r)]==name for r in np.unique(raw[ids==i]))
                eligible+=int((ids>=0).sum()); groups+=len(names)
        assert eligible==summary["splits"][split]["eligible_vertices"] and groups==summary["splits"][split]["fine_groups"]
    assert seen==set(summary["archive_hashes"])
    return summary["splits"]


def attach(pairs, device):
    tensors={}
    for batch in pairs.values():
        for shape in batch.values():
            name=shape["name"][0]
            if name not in tensors:
                with np.load(ARCHIVES/(name+".npz"),allow_pickle=False) as z:
                    tensors[name]={k:torch.from_numpy(z[k]).unsqueeze(0).to(device)
                                   for k in ("region_ids","text_embeddings")}
            shape.update(tensors[name])
            assert torch.equal(shape["region_ids"]>=0,shape["anatomical_ids"]>=0)


if __name__=="__main__":
    print(json.dumps(verify(),indent=2))
