"""Run from the repository root with python -m scripts.evaluate_oracle_pck."""

import argparse
import csv
import hashlib
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch

from datasets import build_dataloader, build_dataset
from metrics.overlap_metric import pck_p2p_values
from models import build_model
from utils import set_random_seed
from utils.logger import AvgTimer
from utils.options import parse
from utils.tensor_util import to_numpy


VARIANTS = ('point', 'point_oracle_restricted')
CHECKPOINT_SHA256 = 'e32ad53516aaa870652e47b60fff3b53f3bb13c76d616ca98009a0879ec6ae8d'


def build_oracle_evaluation():
    opt = parse('options/echo_match/test/echo_match_psmal_dino.yaml', Path.cwd(),
                is_train=False, override_path='options/echo_match/overrides/wacc0_oracle.yaml')
    checkpoint = Path(opt['path']['resume_state'])
    if hashlib.sha256(checkpoint.read_bytes()).hexdigest() != CHECKPOINT_SHA256:
        raise ValueError(f'Expected the original w_acc=0 checkpoint at update 60000: {checkpoint}')
    opt['dist'] = False
    set_random_seed(opt['manual_seed'])
    dataset_opt = opt['datasets']['test_dataset']
    dataset_opt['num_worker'] = 0
    loader = build_dataloader(build_dataset(dataset_opt), dataset_opt, phase='test')
    model = build_model(opt)
    model.eval()
    return model, loader


@torch.no_grad()
def evaluate():
    model, loader = build_oracle_evaluation()
    timer = AvgTimer()
    directions = []
    offsets = [0]
    columns = {key: [] for key in ('source_vertex', 'gt_target_vertex', 'gt_target_in_mask', *VARIANTS)}
    for data in loader:
        x, y = data['first'], data['second']
        cx, cy = to_numpy(x['corr']), to_numpy(y['corr'])
        mask = to_numpy(x['partiality_mask']).astype(bool)
        dist = to_numpy(x['dist'])
        maps = model.validate_single(data, timer)['p2p_variants']
        directions.append((y['name'][0], x['name'][0]))
        offsets.append(offsets[-1] + len(cy))
        columns['source_vertex'].append(cy)
        columns['gt_target_vertex'].append(cx)
        columns['gt_target_in_mask'].append(mask[cx])
        for name in VARIANTS:
            prediction = to_numpy(maps[name])
            if np.any((prediction[cy] < 0) | (prediction[cy] >= len(mask))):
                raise ValueError(f'Invalid prediction in {name} for {directions[-1]}')
            errors = model.metrics['geo_error'](dist, cx, cy, prediction, return_mean=False)
            columns[name].append(errors)
    if len(directions) != 100 or len(set(directions)) != 100 or offsets[-1] != 120931:
        raise ValueError(f'Unexpected official test coverage: {len(directions)} directions, {offsets[-1]} GT')
    return dict(directions=np.asarray(directions), offsets=np.asarray(offsets),
                **{name: np.concatenate(parts) for name, parts in columns.items()})


def save_results(output, data):
    output.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output / 'geodesic_errors.npz', **data)
    curves = []
    fig, ax = plt.subplots(figsize=(6, 4), layout='constrained')
    styles = [('Direct NN', '#933e84'), ('Direct NN · GT overlap on X', '#007a77')]
    with (output / 'summary.csv').open('w', newline='') as stream:
        writer = csv.writer(stream, lineterminator='\n')
        writer.writerow(['variant', 'correspondences', 'mean_geodesic_error', 'auc'])
        for name, (label, color) in zip(VARIANTS, styles):
            errors = data[name]
            thresholds, pck, auc = pck_p2p_values(errors)
            curves.append(pck)
            writer.writerow([name, len(errors), errors.mean(dtype=np.float64), auc])
            ax.plot(thresholds, pck * 100, color=color, linewidth=2,
                    label=f'{label} ({100 * auc:.2f})')
    np.savetxt(output / 'pck.csv', np.column_stack([thresholds, *curves]), delimiter=',',
               header=','.join(['threshold', *VARIANTS]), comments='', fmt=['%.2f', '%.17g', '%.17g'])
    ax.set(title='PartialSMAL · Geometry-only PCK', xlabel='Geodesic distance threshold',
           ylabel='Correspondences within threshold (%)', ylim=(0, 101))
    ax.grid(alpha=0.25)
    ax.legend(loc='lower right', title='Full-grid AUC × 100')
    for limit, filename in [(1, 'pck.png'), (0.1, 'pck_zoom.png')]:
        ax.set_xlim(0, limit)
        fig.savefig(output / filename, dpi=200)
    plt.close(fig)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=Path('research-results/dino-wacc0-oracle-pck'))
    args = parser.parse_args()
    save_results(args.output, evaluate())
