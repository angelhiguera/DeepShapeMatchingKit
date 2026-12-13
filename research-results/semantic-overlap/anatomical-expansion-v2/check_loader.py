"""Independently count graph-distance levels from the actual loader output for each direction."""
import json
from pathlib import Path
import sys
import torch

OUT = Path(__file__).resolve().parent
OLD = OUT.with_name('anatomical-expansion-v1')
ROOT = OUT.parents[2]
sys.path.insert(0,str(ROOT))
from datasets.anatomical_partialsmal_dataset import AnatomicalPartialSMALDataset
from scripts.semantic_overlap.anatomy import DISTANCES


def read(path):
    return json.loads(path.read_bytes())


def check(path, rows):
    ds = AnatomicalPartialSMALDataset(data_root=str(ROOT/'results/semantic_overlap/upstream-partialsmal/PARTIALSMAL/train'),
            subset_manifest=path, load_anatomy=True, return_evecs=False, return_corr=True)
    stats = {tuple(p['meshes']):p for p in rows}
    assert len(ds) == len(stats)
    table = torch.tensor(DISTANCES)
    for pair in ds:
        shapes = {s['name']:s for s in pair.values()}
        for direction in stats[tuple(sorted(shapes))]['directions']:
            src, dst = (shapes[direction[k]] for k in ('source','target'))
            ids = src['anatomical_ids']
            assert len(ids) == len(src['verts']) == len(src['partiality_mask'])
            targets = dst['anatomical_ids'].unique()
            targets = targets[targets >= 0]
            levels = [len(table[k,targets].unique()) for k in range(7)]
            counts = dict.fromkeys(('informative','tie_only','single_target','no_target'),0)
            for k, n in enumerate(torch.bincount(ids[ids>=0],minlength=7).tolist()):
                kind = 'informative' if levels[k]>1 else ('tie_only' if len(targets)>1 else
                                                          'single_target' if len(targets)==1 else 'no_target')
                counts[kind] += n
            assert direction['counts'] == counts, (direction['source'],direction['target'])
    print(f'{path.name}: verified all {2*len(ds)} directional records')


if __name__ == '__main__':
    prior = read(OLD / 'pair-supervision.json')
    added = read(OUT / 'pair-supervision.json')['additional_fitting']
    check(OUT/'vertices/fitting.json', prior['fitting']+added)
    check(OLD/'vertices/validation.json', prior['validation'])
