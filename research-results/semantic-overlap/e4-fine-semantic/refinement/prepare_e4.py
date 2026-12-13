#!/usr/bin/env python3
"""Verify frozen anatomy; export E4 fine-name groups and pinned FG-CLIP features.
Run from the root of DeepShapeMatchingKit in the existing encoder environment.
Never writes to the original dataset. --verify-only does not load the encoder.
"""
import argparse
import csv
import hashlib
import json
import os
import sys
from collections import Counter
from pathlib import Path

REVISION = '454d76372c2cf5eb48fa0d871fd0534481484d97'
SOURCE_COMMIT = '5afd770'
ORDER_ALIASES = {
    'muzzle and lower face': 'lower face and muzzle',
    'flank and belly': 'belly and flank',
    'ear and crown': 'crown and ear',
    'skull and face': 'face and skull',
    'flank and back': 'back and flank',
    'forehead and cheek': 'cheek and forehead',
}

def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def load_names(path):
    result = {}
    for line in path.read_text().splitlines():
        mesh, raw = line.split('\t', 1)
        if mesh in result:
            raise ValueError(f'Duplicate mesh {mesh}')
        result[mesh] = {}
        for item in raw.split('|') if raw else []:
            k, v = item.split(':', 1)
            rid = int(k)
            if rid in result[mesh] or not v or v != v.strip().lower():
                raise ValueError(f'Invalid derived name {mesh}:{rid}')
            result[mesh][rid] = v
    return result

def canonical(name):
    return ORDER_ALIASES.get(name, name)

def group_ids(regions, anatomy, mapping):
    import numpy as np
    # The original eligibility array is the sole authority, including visibility.
    valid = anatomy >= 0
    eligible_regions = set(map(int, np.unique(regions[valid])))
    missing = eligible_regions - mapping.keys()
    if missing:
        raise ValueError(f'Eligible original regions lack fine names: {missing}')
    labels = sorted({canonical(mapping[r]) for r in eligible_regions})
    ids = np.full(anatomy.shape, -1, dtype=np.int64)
    for r in eligible_regions:
        ids[valid & (regions == r)] = labels.index(canonical(mapping[r]))
    np.testing.assert_array_equal(ids >= 0, valid)
    return ids, labels

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--repo', type=Path, default=Path.cwd())
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--verify-only', action='store_true')
    args = p.parse_args()
    root = args.repo.resolve()
    out = args.out.resolve()
    if out.exists():
        raise FileExistsError(f'Use a fresh output directory: {out}')
    source = root / 'research-results/semantic-overlap/anatomical-expansion-v1'
    if out == source or source in out.parents:
        raise ValueError('Refusing to write within the frozen source directory')
    sys.path.insert(0, str(root))
    import numpy as np
    names_path = Path(__file__).with_name('names.tsv')
    prompt_path = Path(__file__).with_name('annotation-prompt.md')
    names = load_names(names_path)
    coverage = json.loads((source / 'coverage.json').read_text())
    cats = coverage['categories']
    meshes = coverage['meshes']
    if set(names) != set(meshes):
        raise ValueError('Derived names do not cover the frozen mesh inventory')
    expected = {'fitting': (77, 132019, 200786), 'validation': (18, 30822, 44698)}
    totals = {s: Counter() for s in expected}
    records, prepared = [], {}
    for mesh, info in sorted(meshes.items()):
        split = info['split']
        annotation_path = root / info['annotation']
        archive = source / 'vertices' / (mesh + '.npz')
        if sha(annotation_path) != info['annotation_sha256'] or sha(archive) != info['vertex_archive_sha256']:
            raise ValueError(f'Frozen source hash mismatch: {mesh}')
        annotation = json.loads(annotation_path.read_text())
        rows = {r['partfield_id']: r for r in annotation['regions']}
        assert len(rows) == len(annotation['regions'])
        candidate_ids = {rid for rid, r in rows.items() if r['relation'] == 'single_category' and r['confidence'] == 'high' and r['primary'] in cats}
        if set(names[mesh]) != candidate_ids:
            raise ValueError(f'{mesh}: candidate ID mismatch; missing={candidate_ids-set(names[mesh])}, extra={set(names[mesh])-candidate_ids}')
        with np.load(archive, allow_pickle=False) as data:
            regions = data['vertex_partfield_ids'].copy()
            anatomy = data['anatomical_ids'].copy()
        assert anatomy.dtype == np.int64 and regions.shape == anatomy.shape == (info['vertices'],)
        assert np.all((anatomy >= -1) & (anatomy < len(cats)))
        ids, labels = group_ids(regions, anatomy, names[mesh])
        actual_counts = Counter(cats[int(i)] for i in anatomy if i >= 0)
        assert dict(actual_counts) == info['eligible_categories'], mesh
        for rid, r in sorted(rows.items()):
            valid = (regions == rid) & (anatomy >= 0)
            count = int(valid.sum())
            if count and not np.all(anatomy[valid] == cats.index(r['primary'])):
                raise ValueError(f'{mesh}:{rid}: coarse label and frozen array disagree')
            raw = names[mesh].get(rid)
            records.append(dict(mesh=mesh,split=split,partfield_id=rid,coarse=r['primary'],relation=r['relation'],confidence=r['confidence'],original_description=r['justification'],derived_name=raw,canonical_name=canonical(raw) if raw else None,eligible_vertices=count,source_annotation_sha256=info['annotation_sha256']))
        t = totals[split]
        t['meshes'] += 1
        t['vertices'] += len(ids)
        t['eligible_vertices'] += int((ids >= 0).sum())
        t['eligible_regions'] += len(set(regions[anatomy >= 0].tolist()))
        t['fine_groups'] += len(labels)
        t['empty_meshes'] += int(not labels)
        prepared[mesh] = (regions, anatomy, ids, labels)
    for split,(n,valid,all_v) in expected.items():
        t = totals[split]
        assert (t['meshes'],t['eligible_vertices'],t['vertices']) == (n,valid,all_v), (split,t)
    texts = sorted({s for _,_,_,labels in prepared.values() for s in labels})
    summary = dict(source_commit=SOURCE_COMMIT, source_coverage_sha256=sha(source/'coverage.json'), names_sha256=sha(names_path), prompt_sha256=sha(prompt_path),encoder_revision=REVISION,raw_candidate_names=sum(map(len,names.values())),unique_canonical_eligible_names=len(texts),splits={k:dict(v) for k,v in totals.items()},aliases=ORDER_ALIASES,identical_vertex_eligibility=True)
    print(json.dumps(summary,indent=2))
    if args.verify_only:
        return
    os.environ.setdefault('HF_HOME',str(root/'results/semantic_overlap/fgclip'))
    os.environ['HF_HUB_OFFLINE']='1'
    os.environ['TRANSFORMERS_OFFLINE']='1'
    import torch
    from scripts.semantic_overlap.export_annotation import encoder
    tokenizer, model = encoder(REVISION)
    lengths = [len(t) for t in tokenizer(texts,padding=False,truncation=False)['input_ids']]
    if max(lengths)>77:
        raise ValueError('Text exceeds short-caption context length')
    def embed():
        chunks=[]
        with torch.inference_mode():
            for i in range(0,len(texts),32):
                tokens=tokenizer(texts[i:i+32],max_length=77,padding='max_length',truncation=True,return_tensors='pt')
                f=model.get_text_features(tokens.input_ids,walk_short_pos=True).float()
                if not torch.isfinite(f).all() or torch.any(f.norm(dim=-1)==0):
                    raise ValueError('Nonfinite or zero text feature')
                chunks.append(torch.nn.functional.normalize(f,dim=-1).cpu().numpy())
        return np.concatenate(chunks,axis=0)
    embeddings=embed()
    assert embeddings.shape == (len(texts),512)
    again=embed()
    np.testing.assert_allclose(embeddings,again,rtol=1e-5,atol=1e-6)
    bytext=dict(zip(texts,embeddings))
    summary.update(max_token_length=max(lengths),embedding_dim=512,repeat_max_abs_diff=float(np.abs(embeddings-again).max()))
    out.mkdir(parents=True,exist_ok=False)
    with (out/'regions.csv').open('w',newline='') as h:
        w=csv.DictWriter(h,fieldnames=list(records[0])); w.writeheader();w.writerows(records)
    np.savez_compressed(out/'text_embeddings.npz',texts=np.asarray(texts),embeddings=embeddings)
    archive_hashes={}
    for mesh,(regions,anatomy,ids,labels) in prepared.items():
        z=np.stack([bytext[s] for s in labels]) if labels else np.empty((0,512),dtype=np.float32)
        path=out/f'{mesh}.npz'
        np.savez_compressed(path,region_ids=ids,text_embeddings=z,group_names=np.asarray(labels,dtype=str),vertex_partfield_ids=regions,anatomical_ids=anatomy)
        archive_hashes[mesh]=sha(path)
    summary['archive_hashes']=archive_hashes
    (out/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    for path in (names_path,prompt_path):
        (out/path.name).write_bytes(path.read_bytes())
    print(f'Exported {len(prepared)} mesh archives to {out}')

if __name__=='__main__':
    main()
