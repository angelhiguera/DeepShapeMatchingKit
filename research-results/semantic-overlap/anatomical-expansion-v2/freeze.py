"""Audit the new evidence and build the additional and full-fitting loader manifests."""
from collections import Counter
import os
from pathlib import Path
import sys

OUT = Path(__file__).resolve().parent
OLD = OUT.with_name('anatomical-expansion-v1')
sys.path.insert(0, str(OLD))
from expansion import ROOT, TRAIN, checked, digest, read, summarize, validate_files, write

LOCAL = ROOT / 'results/semantic_overlap' / OUT.name
manifest = read(OUT / 'manifest.json')
batches = {name: LOCAL / f'batch-{i:02}' for i, batch in enumerate(manifest['annotation_batches'], 1)
           for name in batch['selected']}


def paths(name):
    base = batches[name] / 'local' / name
    return OUT / 'annotations/native-v2' / (name+'.json'), base / 'render/metadata.json', base / 'packet'


def validate(name):
    return validate_files(name, *paths(name), OUT / 'validation' / (name+'.json'))


def run():
    old = read(OLD / 'provenance.json')
    checked(OLD / 'manifest.json', manifest['previous_manifest_sha256'])
    for path, h in old['scripts'].items():
        checked(ROOT / path, h)
    for name in batches:
        assert name.split('_', 2)[2] in manifest['fitting_identities']
        assert name.split('_', 2)[2] not in manifest['validation_identities']
        rec = read(batches[name] / 'partfield/bundles' / name / 'partfield.json')
        assert rec['provenance'] == old['partfield']
        for filename, h in rec['files'].items():
            checked(batches[name] / 'partfield/bundles' / name / filename, h)
    probs = read(OUT / 'prompt-provenance.json')
    checked(OUT / probs['visual_instruction_section'], probs['visual_instruction_sha256'])
    assert len(batches) == 88 and all(paths(n)[0].is_file() for n in batches)
    selection = {**manifest, 'meshes': {n: dict(s, split='additional_fitting') for n,s in manifest['meshes'].items()}}
    summarize(OUT, selection, paths, validate)
    old_cover = read(OLD / 'coverage.json')['meshes']
    new_cover = read(OUT / 'coverage.json')['meshes']
    assert len(old_cover) == 95 and not old_cover.keys() & new_cover.keys()
    for name, rec in old_cover.items():
        checked(ROOT / rec['annotation'], rec['annotation_sha256'])
        checked(OLD / 'vertices' / (name+'.npz'), rec['vertex_archive_sha256'])
    old_fit = read(OLD / 'vertices/fitting.json')
    added = read(OUT / 'vertices/additional_fitting.json')
    for n in old_fit['meshes']:
        dst = OUT / 'vertices' / (n+'.npz')
        src = OLD / 'vertices' / dst.name
        if not dst.exists():
            dst.symlink_to(os.path.relpath(src, dst.parent))
        checked(dst, old_fit['meshes'][n]['archive_sha256'])
    all_pairs = sorted(old_fit['pairs'] + added['pairs'], key=lambda p:p['meshes'])
    for p in all_pairs + read(OLD / 'vertices/validation.json')['pairs']:
        for d in p['directions']:
            checked(TRAIN / 'maps' / d['map'], d['sha256'])
    write(OUT / 'vertices/fitting.json', dict(added, split='fitting',
          meshes={**old_fit['meshes'], **added['meshes']}, pairs=all_pairs,
          common_manifest_sha256=digest(OLD / 'vertices/fitting.json')))
    groups = {'common_fitting': {n:old_cover[n] for n in old_fit['meshes']}, 'additional_fitting':new_cover}
    groups['full_fitting'] = {**groups['common_fitting'], **new_cover}
    old_stats = read(OLD / 'pair-supervision.json')['fitting']
    new_stats = read(OUT / 'pair-supervision.json')['additional_fitting']
    summary = {}
    for (name, meshes), pairs in zip(groups.items(), (old_stats, new_stats, old_stats+new_stats)):
        regions, vertices, anchors = Counter(), Counter(), Counter()
        for rec in meshes.values():
            vertices.update(rec['coverage'])
            for row in read(ROOT / rec['annotation'])['regions']:
                key = row['relation']
                if key == 'single_category':
                    key = 'high_single' if row['confidence']=='high' else 'other_single'
                regions[key] += 1
        for p in pairs:
            for d in p['directions']:
                anchors.update(d['counts'])
        summary[name] = dict(meshes=len(meshes),pairs=len(pairs),regions=dict(regions),
            excluded_regions=sum(regions.values())-regions['high_single'],vertex_counts=vertices,
            vertices=sum(vertices.values()),eligible_vertices=vertices['high_single'],
            informative_pairs=sum(p['informative'] for p in pairs), direction_anchor_counts=anchors,
            both_directions=sum(all(d['counts']['informative'] for d in p['directions']) for p in pairs),
            tie_only_pairs=sum(not p['informative'] and any(d['counts']['tie_only'] for d in p['directions']) for p in pairs))
    write(OUT / 'summary.json', summary)


if __name__ == '__main__':
    run()
