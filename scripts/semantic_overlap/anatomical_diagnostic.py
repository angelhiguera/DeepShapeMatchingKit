"""Fixed-budget, train-only diagnostic on the frozen five-pair subset."""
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

from scripts.semantic_overlap.anatomy import DISTANCES


@torch.no_grad()
def strict_rank_counts(x, y, ix, iy, temperature, chunk_size):
    """Count one comparison per eligible anchor and strictly ordered target category pair."""
    x = F.normalize(x[ix >= 0].float(), dim=-1)
    y = F.normalize(y[iy >= 0].float(), dim=-1)
    ix, iy = ix[ix >= 0], iy[iy >= 0]
    groups = iy.unique()
    if not len(ix) or len(groups) < 2:
        return 0, 0
    distances = torch.as_tensor(DISTANCES, device=x.device)[:, groups]
    members = [iy == category for category in groups]
    correct = total = 0
    for features, anchors in zip(x.split(chunk_size), ix.split(chunk_size)):
        logits = features @ y.T / temperature
        masses = torch.stack([torch.logsumexp(logits[:, mask], dim=1) for mask in members], dim=1)
        d = distances[anchors]
        closer = d[:, :, None] < d[:, None, :]
        larger = masses[:, :, None] > masses[:, None, :]
        correct += (larger & closer).sum().item()
        total += closer.sum().item()
    return correct, total


def gradient_vector(loss, parameters, retain_graph):
    grads = torch.autograd.grad(loss, parameters, retain_graph=retain_graph, allow_unused=True)
    return torch.cat([(torch.zeros_like(p) if g is None else g.detach()).flatten()
                      for p, g in zip(parameters, grads)])


def measure(model, pairs):
    from losses.groupwise_rnc import anatomical_rnc_loss
    from models.semantic_overlap_model import binary_overlap_metrics, overlap_target

    model.eval()
    masks, aux_values, probabilities, classes = [], [], [], []
    params = tuple(model.networks["semantic_overlap_net"].feature_extractor.parameters())
    sum_bce = sum_aux = 0
    correct = total = 0
    for data in pairs:
        x, y, fx, fy, lx, ly = model._forward_pair(data)
        bx = []
        for shape, logits in ((x, lx), (y, ly)):
            target = overlap_target(shape, logits)
            loss = F.binary_cross_entropy_with_logits(logits, target)
            bx.append(loss)
            score = logits.detach().float().cpu().numpy().ravel()
            gt = target.detach().cpu().numpy().ravel().astype(bool)
            p = torch.sigmoid(logits.detach().double()).cpu().numpy().ravel()
            probabilities.append(p)
            classes.append(gt)
            masks.append(dict(**binary_overlap_metrics(logits.detach(), target), bce=loss.item(),
                              auroc=roc_auc_score(gt, score), average_precision=average_precision_score(gt, score),
                              predicted_positive_fraction=(score > 0).mean()))
        ix, iy = x["anatomical_ids"][0], y["anatomical_ids"][0]
        aux = anatomical_rnc_loss(fx[0], fy[0], ix, iy, **model.rnc_options)
        aux_values.append(aux.item())
        sum_bce = sum_bce + gradient_vector((bx[0] + bx[1]) / 2, params, retain_graph=True)
        sum_aux = sum_aux + gradient_vector(aux * 0.1, params, retain_graph=False)
        for a, b, ia, ib in ((fx[0], fy[0], ix, iy), (fy[0], fx[0], iy, ix)):
            hits, comparisons = strict_rank_counts(a, b, ia, ib, model.rnc_options["temperature"],
                                                  model.rnc_options["chunk_size"])
            correct += hits
            total += comparisons

    bce_grad, aux_grad = sum_bce / len(pairs), sum_aux / len(pairs)
    bnorm, anorm = bce_grad.norm().item(), aux_grad.norm().item()
    cosine = F.cosine_similarity(bce_grad, aux_grad, dim=0).item() if bnorm and anorm else None
    row = {key: float(np.mean([m[key] for m in masks])) for key in masks[0]}
    row.update(anatomical_rnc=float(np.mean(aux_values)), bce_extractor_grad_norm=bnorm,
               weighted_rnc_extractor_grad_norm=anorm, gradient_cosine=cosine,
               strict_correct=correct, strict_comparisons=total, strict_agreement=correct / total)
    probs, gt = np.concatenate(probabilities), np.concatenate(classes)
    for name, mask in (("positive", gt), ("negative", ~gt)):
        row[f"{name}_prob_mean"] = float(probs[mask].mean())
        row[f"{name}_prob_std"] = float(probs[mask].std())
    model.train()
    return row


def network_digest(net):
    h = hashlib.sha256()
    for name, value in sorted(net.state_dict().items()):
        h.update(name.encode())
        h.update(value.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def run(arm, out):
    from models import build_model
    from train import create_train_val_dataloader
    from utils import get_root_logger, set_random_seed

    base = Path(f"options/semantic_overlap/train/anatomical_{arm.lower()}.yaml")
    opt = yaml.safe_load(base.read_text())
    opt["train"].update(json.loads(Path("options/semantic_overlap/train/anatomical_1000.json").read_text()))
    opt["datasets"]["val_dataset"]["load_anatomy"] = True
    opt.update(is_train=True, dist=False, world_size=1, rank=0)
    out.mkdir(parents=True, exist_ok=False)
    opt["path"]["models"] = str(out)
    (out / "config.json").write_text(json.dumps(opt, indent=2) + "\n")
    set_random_seed(opt["manual_seed"])
    loader, sampler, monitor, epochs, budget = create_train_val_dataloader(opt, get_root_logger())
    assert len(loader) == len(monitor) == 5 and budget == 1000
    model = build_model(opt)
    net = model.networks["semantic_overlap_net"]
    opt_name = "semantic_overlap_net"
    optimizer = model.optimizers[opt_name]
    scheduler = model.schedulers[opt_name]
    assert isinstance(scheduler, torch.optim.lr_scheduler.LambdaLR) and not opt["path"].get("resume_state")
    initial = network_digest(net)
    # Cache only the fixed five monitoring batches. Monitor loading cannot consume training RNG.
    with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
        pairs = list(monitor)
    order = hashlib.sha256()
    learning_rates = set()
    with (out / "curve.csv").open("x", newline="") as file:
        def record(step, writer=None):
            with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
                row = dict(step=step, lr=optimizer.param_groups[0]["lr"], **measure(model, pairs))
            json.dumps(row, allow_nan=False)
            if writer is None:
                writer = csv.DictWriter(file, fieldnames=row)
                writer.writeheader()
            writer.writerow(row)
            file.flush()
            print(f"{arm} update {step}: BCE={row['bce']:.6f}, IoU={row['iou']:.6f}, "
                  f"strict agreement={row['strict_agreement']:.6f}", flush=True)
            return writer

        writer = record(0)
        for epoch in range(1, epochs + 1):
            model.curr_epoch = epoch
            sampler.set_epoch(epoch)
            for data in loader:
                lrs = [group["lr"] for group in optimizer.param_groups]
                if any(lr != 0.001 for lr in lrs):
                    raise RuntimeError(f"Unexpected optimizer learning rates {lrs}")
                learning_rates.update(lrs)
                for key in ("first", "second"):
                    order.update((data[key]["name"][0] + "\n").encode())
                model.curr_iter += 1
                model.feed_data(data)
                if not all(v.isfinite().item() for v in model.loss_metrics.values()):
                    raise FloatingPointError(f"Nonfinite objective at step {model.curr_iter}")
                model.optimize_parameters()
                model.update_model_per_iteration()
                if model.curr_iter % 50 == 0:
                    record(model.curr_iter, writer)
            model.update_model_per_epoch()
    assert model.curr_iter == budget and model.get_current_learning_rate() == [0.001]
    assert {int(state["step"]) for state in optimizer.state.values()} == {budget}
    model.save_model(save_filename="step-1000.pth")
    checkpoint = out / "step-1000.pth"
    manifest = Path(opt["datasets"]["train_dataset"]["subset_manifest"])
    summary = dict(arm=arm, job=os.environ["SLURM_JOB_ID"], gpu=torch.cuda.get_device_name(),
                   torch=str(torch.__version__), seed=opt["manual_seed"], optimizer_updates=budget,
                   observed_update_lrs=sorted(learning_rates), scheduler=type(scheduler).__name__,
                   initial_network_sha256=initial, sample_order_sha256=order.hexdigest(),
                   subset_sha256=hashlib.sha256(manifest.read_bytes()).hexdigest(),
                   checkpoint=str(checkpoint.resolve()), checkpoint_sha256=hashlib.sha256(checkpoint.read_bytes()).hexdigest())
    (out / "run.json").write_text(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("arm", choices=("E0", "E1"))
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    run(args.arm, args.out)
