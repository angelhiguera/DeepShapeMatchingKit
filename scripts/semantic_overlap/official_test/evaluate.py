"""Score the frozen validation choices on the complete official test inventory."""
import argparse
import csv
import json
import platform
from collections import defaultdict
from pathlib import Path
from unittest.mock import patch

import numpy as np
import sklearn
from sklearn.metrics import average_precision_score, roc_auc_score
import torch
import torch.nn.functional as F
import yaml

from datasets.shape_dataset import PARTIALSMALDataset
from networks import build_network
from networks.semantic_overlap_network import SemanticOverlapNet
from scripts.semantic_overlap.official_test.freeze import OUT, ROOT, sha
from utils.collate_utils import custom_collate_fn
from utils.tensor_util import to_device
from utils.geometry_util import hash_arrays

FROZEN = "5037d8bac7f487cfe324fa8c819f51e7051aa154f465468a588071e85c6d6740"


def load_models(device, checkpoint_root):
    path = OUT / "selection.json"
    assert sha(path) == FROZEN
    manifest = json.loads(path.read_bytes())
    models = {}
    for run in manifest["runs"]:
        path = checkpoint_root / Path(run["source"]).relative_to(ROOT) / Path(run["checkpoint"]).name
        assert sha(path) == run["sha256"]
        state = torch.load(path, map_location="cpu", weights_only=True)
        assert state["iter"] == run["selected_update"]
        net = SemanticOverlapNet()
        net.load_state_dict(state["networks"]["semantic_overlap_net"], strict=True)
        models[run["arm"], run["seed"]] = net.to(device).eval()
    ref = manifest["reference"]
    assert sha(ref["path"]) == ref["sha256"]
    state = torch.load(ref["path"], map_location="cpu", weights_only=True)
    assert (state["iter"], state["epoch"]) == (ref["update"], ref["epoch"])
    config = yaml.safe_load(Path("options/echo_match/test/echo_match_psmal_dino.yaml").read_text())
    net = build_network(config["networks"]["echo_match_net"])
    net.load_state_dict(state["networks"]["echo_match_net"], strict=True)
    assert isinstance(net.overlap_diffusion_net.last_activation, torch.nn.Sigmoid)
    models["EchoMatch", "published"] = net.to(device).eval()
    return models


def echo_masks(net, x, y):
    """Overlap portion of upstream validate_single for the PartialSMAL loader."""
    fx, fy = (F.normalize(net.feature_extractor(data=s), dim=-1) for s in (x, y))
    sim = torch.bmm(fx, fy.transpose(1, 2))
    xy = net.permutation_network(sim).squeeze(0)
    yx = net.permutation_network(sim.transpose(1, 2)).squeeze(0)
    width = net.cfg["overlap"]["neighbor_size"]
    outputs = []
    for shape, cycle in ((x, xy @ yx), (y, yx @ xy)):
        verts = shape["verts"][0]
        distances = torch.cdist(verts, verts)
        indices = distances.topk(min(width, len(verts)), largest=False, sorted=True).indices
        scores = cycle.gather(1, indices)
        scores = F.pad(scores / scores.max(), (0, width - scores.shape[1]))
        outputs.append(net.overlap_diffusion_net(x_in=scores.unsqueeze(0), data=shape).flatten())
    return outputs


def pair_inventory(dataset):
    entries = defaultdict(list)
    for index, file in enumerate(dataset.partial_corr_files):
        fields = Path(file).stem.split("_")
        assert len(fields) == 8
        source, target = "_".join(fields[:4]), "_".join(fields[4:])
        assert source != target
        entries[tuple(sorted((source, target)))].append((source, target, index))
    assert len(entries) == 50 and len(dataset) == 100
    for (a, b), rows in sorted(entries.items()):
        assert sorted((x, y) for x, y, _ in rows) == [(a, b), (b, a)]
        yield a, b, min(rows, key=lambda row: dataset.partial_corr_files[row[2]])[2]


def score(raw, target, probability):
    assert raw.shape == target.shape and torch.isfinite(raw).all()
    assert torch.all((target == 0) | (target == 1)) and target.min() < target.max()
    if probability:
        assert raw.min() >= 0 and raw.max() <= 1
        decision = raw - 0.5
        bce = F.binary_cross_entropy(raw, target)
    else:
        decision = raw
        bce = F.binary_cross_entropy_with_logits(raw, target)
    pred, gt = decision > 0, target.bool()
    values, labels = raw.cpu().numpy(), gt.cpu().numpy()
    tp, tn = int((gt & pred).sum()), int((~gt & ~pred).sum())
    positives, predicted = int(gt.sum()), int(pred.sum())
    recall = tp / positives
    return dict(vertices=len(gt), gt_positives=positives, pred_positives=predicted,
                true_positives=tp, gt_fraction=labels.mean(), predicted_positive_fraction=predicted / len(gt),
                iou=tp / (positives + predicted - tp), bce=bce.item(), recall=recall,
                precision=tp / predicted if predicted else 0.,
                balanced_accuracy=(recall + tn / (len(gt) - positives)) / 2,
                auroc=roc_auc_score(labels, values), average_precision=average_precision_score(labels, values))


def inputs(shape, device):
    # The only nested dictionary supplied to the networks is the geometry operator dictionary.
    ops = ("mass", "L", "evals", "evecs", "gradX", "gradY")
    return to_device(dict(operators={k: shape["operators"][k] for k in ops},
                          dino=shape["dino"], verts=shape["verts"]), device)


@torch.inference_mode()
def evaluate(root, output, checkpoint_root):
    torch.manual_seed(1234)
    output.mkdir(parents=True, exist_ok=False)
    arrays = output / "vertices"
    arrays.mkdir()
    device = "cpu"
    models = load_models(device, checkpoint_root)
    dataset = PARTIALSMALDataset(str(root), return_corr=True, return_dist=False, return_dino=True,
                                 return_faces=True, return_evecs=True, num_evecs=50)
    pairs = list(pair_inventory(dataset))
    feature_files = {}
    inventory, directions = [], []
    for a, b, index in pairs:
        batch = custom_collate_fn([dataset[index]])
        shapes = [batch[k] for k in ("first", "second")]
        names = [s["name"][0] for s in shapes]
        assert sorted(names) == [a, b]
        sources = []
        targets = []
        for shape, name, partner, other in zip(shapes, names, reversed(names), reversed(shapes)):
            path = root / "maps" / f"{name}_{partner}.vts"
            mapping = np.loadtxt(path, dtype=np.int64)
            assert mapping.min() >= -1 and mapping.max() < other["verts"].shape[1]
            target = shape["partiality_mask"].flatten()
            np.testing.assert_array_equal(target.numpy().astype(bool), mapping >= 0)
            assert len(mapping) == shape["verts"].shape[1]
            sources.append(dict(verts=shape["verts"][0].numpy(), faces=shape["faces"][0].numpy(),
                                gt=target.numpy().astype(bool)))
            targets.append(target.to(device))
            mesh_hash = hash_arrays((sources[-1]["verts"], sources[-1]["faces"]))
            for directory in ("dino", "diffusion"):
                cache_file = f"{directory}/{mesh_hash}_0.npz"
                if cache_file not in feature_files:
                    feature_files[cache_file] = sha(root / cache_file)
            inventory.append(dict(pair=[a,b], source=name, target=partner, map_sha256=sha(path),
                off_sha256=sha(root/"shapes"/f"{name}.off"), loader_entry=Path(dataset.partial_corr_files[index]).name))
        x, y = [inputs(s, device) for s in shapes]
        learned_inputs = [dict(dino=s["dino"], operators=s["operators"]) for s in (x, y)]
        for (arm, seed), model in models.items():
            published = arm == "EchoMatch"
            raw = echo_masks(model, x, y) if published else model(*learned_inputs)[2:]
            for values, target, store, name, partner in zip(raw, targets, sources, names, reversed(names)):
                values = values.flatten()
                store[f"{arm}_{seed}"] = values.cpu().numpy()
                directions.append(dict(arm=arm, seed=seed, pair="|".join((a,b)), source=name,
                                       target=partner, **score(values, target, published)))
        for store, name, partner in zip(sources, names, reversed(names)):
            np.savez_compressed(arrays/f"{name}__{partner}.npz", **store)
    assert len(directions) == 1600
    with (output/"per-direction.csv").open("x", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=directions[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(directions)
    receipt = dict(selection_sha256=FROZEN, device=device, processor=platform.machine(),
                   torch=str(torch.__version__), threads=torch.get_num_threads(), sklearn=sklearn.__version__,
                   numpy=np.__version__, maps=inventory, feature_sha256=feature_files,
                   raw_sha256={p.name:sha(p) for p in sorted(arrays.glob("*.npz"))},
                   directions_sha256=sha(output/"per-direction.csv"))
    (output/"evaluation.json").write_text(json.dumps(receipt, indent=2)+"\n")
    print(f"Scored {len(models)} predictors on {len(pairs)} pairs.", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("test_root", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--checkpoint-root", type=Path, default=Path("results/semantic_overlap"))
    args = p.parse_args()
    with patch("utils.geometry_util.compute_operators", side_effect=ValueError("operator cache miss")), \
         patch("utils.dino_util.compute_shape_dino_features", side_effect=ValueError("DINO cache miss")):
        evaluate(args.test_root, args.output, args.checkpoint_root)
