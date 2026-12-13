"""Score both frozen step-1000 networks on every official test loader instance."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score
import torch
import torch.nn.functional as F
import yaml

from datasets import build_dataset, build_dataloader
from models.semantic_overlap_model import binary_overlap_metrics, overlap_target
from networks import build_network
from utils.misc import set_random_seed
from utils.tensor_util import to_device


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


@torch.inference_mode()
def evaluate(out):
    out.mkdir(parents=True, exist_ok=False)
    arrays = out / "vertices"
    arrays.mkdir()
    config_dir = Path("options/semantic_overlap/test")
    records = Path("research-results/semantic-overlap/anatomical-rnc/controlled-1000")
    nets, checkpoints = {}, {}
    config = yaml.safe_load((config_dir / "anatomical_e0.yaml").read_text())
    set_random_seed(config["manual_seed"])
    for arm in ("E0", "E1"):
        opt = yaml.safe_load((config_dir / f"anatomical_{arm.lower()}.yaml").read_text())
        assert opt["datasets"] == config["datasets"] and opt["networks"] == config["networks"]
        run = json.loads((records / arm / "run.json").read_text())
        path = Path(run["checkpoint"])
        if digest(path) != run["checkpoint_sha256"]:
            raise ValueError(f"{arm} frozen checkpoint hash mismatch")
        saved = torch.load(path, map_location="cpu", weights_only=True)
        assert saved["iter"] == 1000 and saved["epoch"] == 200
        name = "semantic_overlap_net"
        net = build_network(opt["networks"][name].copy())
        net.load_state_dict(saved["networks"][name], strict=True)
        nets[arm] = net.cuda().eval()
        checkpoints[arm] = {"path": str(path), "sha256": run["checkpoint_sha256"]}

    dsopt = config["datasets"]["test_dataset"]
    dataset = build_dataset(dsopt)
    loader = build_dataloader(dataset, dict(dsopt, num_worker=0), phase="val", num_gpu=1, dist=False)
    rows, seen = [], {}
    max_logit_delta = dict(E0=0., E1=0.)
    threshold_disagreements = dict(E0=0, E1=0)
    for index, batch in enumerate(loader):
        map_name = Path(dataset.partial_corr_files[index]).name
        x, y = [to_device(batch[key], "cuda") for key in ("first", "second")]
        outputs = {arm: net(x, y)[2:] for arm, net in nets.items()}
        for direction, (shape, partner) in enumerate(((x, y), (y, x))):
            source, target = shape["name"][0], partner["name"][0]
            key = (source, target)
            vertex_file = arrays / f"{source}__{target}.npz"
            gt = overlap_target(shape, outputs["E0"][direction])
            labels = gt.cpu().numpy().ravel().astype(bool)
            assert labels.any() and (~labels).any(), "AUROC needs both classes"
            scores = {}
            for arm, logits_xy in outputs.items():
                logits = logits_xy[direction]
                scores[arm] = logits.cpu().numpy().ravel()
                assert np.isfinite(scores[arm]).all()
                pred = scores[arm] > 0
                rows.append(dict(map=map_name, source=source, target=target, arm=arm,
                                 vertices=len(labels), gt_positives=int(labels.sum()),
                                 pred_positives=int(pred.sum()), true_positives=int((pred & labels).sum()),
                                 gt_fraction=float(labels.mean()), pred_fraction=float(pred.mean()),
                                 **binary_overlap_metrics(logits, gt),
                                 bce=F.binary_cross_entropy_with_logits(logits, gt).item(),
                                 auroc=roc_auc_score(labels, scores[arm]),
                                 average_precision=average_precision_score(labels, scores[arm])))
            if key not in seen:
                np.savez_compressed(vertex_file, verts=shape["verts"][0].cpu().numpy(),
                                    faces=shape["faces"][0].cpu().numpy(), gt=labels, **scores)
                seen[key] = set()
            else:
                with np.load(vertex_file) as first:
                    np.testing.assert_array_equal(labels, first["gt"])
                    for arm in nets:
                        delta = np.max(np.abs(scores[arm] - first[arm]))
                        max_logit_delta[arm] = max(max_logit_delta[arm], float(delta))
                        threshold_disagreements[arm] += int(np.count_nonzero((scores[arm] > 0) != (first[arm] > 0)))
            if map_name in seen[key]:
                raise ValueError(f"Duplicate loader entry for {key} in {map_name}")
            seen[key].add(map_name)
    assert all(v == {f"{a}_{b}.vts", f"{b}_{a}.vts"} for (a, b), v in seen.items())
    assert all(digest(Path(c["path"])) == c["sha256"] for c in checkpoints.values())
    with (out / "instances.csv").open("x", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    info = dict(job=os.environ["SLURM_JOB_ID"], gpu=torch.cuda.get_device_name(), torch=str(torch.__version__),
                checkpoints=checkpoints, loader_samples=len(dataset), mask_instances=len(rows)//2,
                unique_masks=len(seen), max_repeat_logit_difference=max_logit_delta,
                repeat_threshold_disagreements=threshold_disagreements)
    (out / "evaluation.json").write_text(json.dumps(info, indent=2, allow_nan=False) + "\n")
    print(json.dumps(info))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    evaluate(p.parse_args().out)
