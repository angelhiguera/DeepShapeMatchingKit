"""Fixed-update, identity-separated PartialSMAL experiment. Run in the Marvin environment."""
import argparse
from collections import Counter
from contextlib import nullcontext
import csv
import hashlib
import json
import os
from pathlib import Path
from unittest.mock import patch

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score
import torch
import torch.nn.functional as F
import yaml

from datasets.anatomical_partialsmal_dataset import AnatomicalPartialSMALDataset, check_file
from datasets.data_sampler import EnlargedSampler
from losses.groupwise_rnc import anatomical_rnc_loss, groupwise_rnc_loss
from models import build_model
from models.semantic_overlap_model import binary_overlap_metrics, overlap_target
from scripts.semantic_overlap.anatomical_diagnostic import gradient_vector, network_digest, strict_rank_counts
from utils.collate_utils import custom_collate_fn
from utils.misc import set_random_seed
from utils.tensor_util import to_device

EXPANSION = Path("research-results/semantic-overlap/anatomical-expansion-v1")
FULL = EXPANSION.with_name("anatomical-expansion-v2")
PILOT = Path("docs/research-protocols/manifests/partialsmal-pilot.json")
HISTORICAL_UPDATES = 15200
LR_STEP_SIZE = 7600
SEED = 1234
NET = "semantic_overlap_net"


def read(path):
    return json.loads(path.read_text())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write(path, obj):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def extra_manifest(train):
    selection = read(EXPANSION / "manifest.json")
    check_file(PILOT, selection["source_sha256"])
    pilot = read(PILOT)
    fit = set(selection["fitting_identities"])
    reserved = set(selection["validation_identities"])
    assert fit.isdisjoint(reserved)
    directions = {(d["source"], d["target"]): d for d in pilot["directions"]}
    assert {d["map"] for d in directions.values()} == {p.name for p in (train / "maps").glob("*.vts")}
    annotated = {tuple(p["meshes"]) for p in selection["pairs"]["fitting"]}
    allowed = {e for e in directions if e[0] < e[1] and all(n.split("_", 2)[2] in fit for n in e)}
    assert annotated <= allowed and len(annotated) == 50 and len(allowed) == 94
    pairs = [dict(meshes=e, sample_map=directions[e]["map"], directions=[directions[e], directions[e[::-1]]])
             for e in sorted(allowed - annotated)]
    return dict(categories=read(EXPANSION / "vertices/fitting.json")["categories"],
                meshes={n: pilot["meshes"][n] for n in sorted({n for p in pairs for n in p["meshes"]})},
                pairs=pairs)


def load_pairs(opt, subset, anatomy, device):
    ds = AnatomicalPartialSMALDataset(**opt, subset_manifest=subset, load_anatomy=anatomy)
    batches = {}
    for i, p in enumerate(read(subset)["pairs"]):
        data = custom_collate_fn([ds[i]])
        assert all(s["verts"].shape[1] == s["partiality_mask"].numel() for s in data.values())
        assert all(("anatomical_ids" in s) == anatomy for s in data.values())
        key = tuple(p["meshes"])
        assert tuple(sorted(s["name"][0] for s in data.values())) == key
        batches[key] = to_device(data, device)
    return batches


def evaluate(model, pairs, gradients, diagnostic_weight=0.1):
    model.eval()
    rows = []
    bsum = asum = 0
    params = tuple(model.networks[NET].feature_extractor.parameters())
    with torch.set_grad_enabled(gradients):
        for key, data in pairs.items():
            x, y, fx, fy, lx, ly = model._forward_pair(data)
            ix, iy = x["anatomical_ids"][0], y["anatomical_ids"][0]
            graph_options = {k:v for k,v in model.rnc_options.items() if k != "allow_empty"}
            graph_loss = anatomical_rnc_loss(fx[0], fy[0], ix, iy, **graph_options)
            diagnostics = {"anatomical_rnc":graph_loss.item()}
            aux = graph_loss
            if "region_ids" in x:
                aux = groupwise_rnc_loss(fx[0], fy[0], x["region_ids"][0], y["region_ids"][0],
                                         x["text_embeddings"][0], y["text_embeddings"][0], **model.rnc_options)
                diagnostics["fine_name_rnc"] = aux.item()
            bces = []
            for shape, logits, a, b, ia, ib in ((x, lx, fx, fy, ix, iy), (y, ly, fy, fx, iy, ix)):
                target = overlap_target(shape, logits)
                bce = F.binary_cross_entropy_with_logits(logits, target)
                bces.append(bce)
                score = logits.detach().cpu().numpy().ravel()
                gt = target.detach().cpu().numpy().ravel()
                assert np.unique(gt).size == 2, key
                hits, comps = strict_rank_counts(a[0], b[0], ia, ib, 0.1, 256)
                rows.append(dict(pair="|".join(key), source=shape["name"][0], bce=bce.item(),
                                 **binary_overlap_metrics(logits.detach(), target), auroc=roc_auc_score(gt, score),
                                 average_precision=average_precision_score(gt, score),
                                 predicted_positive_fraction=(score > 0).mean(), **diagnostics,
                                 strict_correct=hits, strict_comparisons=comps))
            if gradients:
                bsum += gradient_vector(sum(bces) / 2, params, retain_graph=True)
                asum += gradient_vector(aux * diagnostic_weight, params, retain_graph=False)
    summary = {k:float(np.mean([r[k] for r in rows])) for k in rows[0]
               if k not in ("pair","source","strict_correct","strict_comparisons")}
    correct, total = [sum(r[k] for r in rows) for k in ("strict_correct","strict_comparisons")]
    summary.update(strict_correct=correct, strict_comparisons=total, strict_agreement=correct/total)
    if gradients:
        bg, ag = bsum / len(pairs), asum / len(pairs)
        summary.update(bce_grad_norm=bg.norm().item(), weighted_rnc_grad_norm=ag.norm().item(),
                       grad_cosine=F.cosine_similarity(bg, ag, dim=0).item() if bg.norm() and ag.norm() else None)
    model.train()
    return summary, rows


def smoke(model, fitting, extra, validation, out, full=False, weight=0.1, dino=False):
    model.measure_gradients = True
    stats = read(EXPANSION / "pair-supervision.json")["fitting"]
    informative = next(tuple(p["meshes"]) for p in stats if p["informative"])
    empty = next(tuple(p["meshes"]) for p in stats if not p["informative"])
    records = []
    cases = [("informative", informative, fitting[informative], weight),
             ("no_eligible_target", empty, fitting[empty], weight)]
    if full:
        new_stats = read(FULL / "pair-supervision.json")["additional_fitting"]
        sample = next(tuple(p["meshes"]) for p in new_stats if p["informative"])
        cases.append(("informative", sample, extra[sample], weight))
    else:
        cases.append(("unannotated", next(iter(extra)), next(iter(extra.values())), 0.))
    if dino:
        cases.append(("bce_only", informative, fitting[informative], 0.))
    for kind, key, data, case_weight in cases:
        model.rnc_weight = case_weight
        model.feed_data(data)
        metrics = {k:float(v) for k,v in model.get_loss_metrics().items()}
        assert metrics["bce_loss"] > 0 and metrics["bce_extractor_grad_norm"] > 0
        if kind == "informative":
            np.testing.assert_allclose(metrics["weighted_rnc_extractor_grad_norm"],
                                       case_weight * metrics["rnc_extractor_grad_norm"], rtol=1e-6)
            assert metrics["weighted_rnc_extractor_grad_norm"] > 0 and metrics["rnc_loss_weighted"] > 0
        elif kind == "no_eligible_target":
            assert metrics["weighted_rnc_extractor_grad_norm"] == metrics["rnc_loss_weighted"] == 0
        else:
            assert "rnc_loss_weighted" not in metrics
        model.optimize_parameters()
        if dino:
            grad = model.networks[NET].overlap_head.dino_projection.weight.grad
            assert grad is not None and grad.isfinite().all() and grad.norm() > 0
            metrics["projection_grad_norm_after_clip"] = grad.norm().item()
        records.append(dict(kind=kind, pair=key, **metrics))
    model.eval()
    net = model.networks[NET]
    with torch.no_grad():
        x,y = fitting[informative]["first"], fitting[informative]["second"]
        clean = [{k:v for k,v in s.items() if k not in ("anatomical_ids","region_ids","text_embeddings","corr","partiality_mask")} for s in (x,y)]
        for actual, expected in zip(net(*clean), net(x,y)):
            torch.testing.assert_close(actual, expected)
    # Exercise the complete monitoring path before allocating full jobs.
    fv,_ = evaluate(model, {**fitting, **extra} if full else fitting, False)
    vv,_ = evaluate(model, validation, True, weight)
    write(out / "smoke.json", dict(job=os.environ["SLURM_JOB_ID"], annotated=len(fitting), extra=len(extra),
          validation=len(validation), records=records, inference_input_check=True, fitting=fv, validation_metrics=vv))


def run(arm, out, train, seed=SEED, save_selected=False, smoke_receipt=None, updates=HISTORICAL_UPDATES):
    if updates <= 0 or (updates != HISTORICAL_UPDATES and arm not in ("E2", "E5")):
        raise ValueError("A custom positive training budget is supported for E2 and E5")
    endpoints = {HISTORICAL_UPDATES, updates}
    out.mkdir(parents=True, exist_ok=False)
    opt = yaml.safe_load(Path("options/semantic_overlap/train/anatomical_e1.yaml").read_text())
    dino = arm in ("E7", "E8", "smoke-E8")
    if dino:
        from scripts.semantic_overlap import dino_controls
        opt["networks"][NET]["use_dino"] = True
    full = arm in ("E5", "smoke-E5", "E6", "smoke-E6", "E8", "smoke-E8")
    weight = 0.05 if arm in ("E6", "smoke-E6") else 0.1
    expanded = full or arm in ("E7", "E2", "E3", "smoke", "E4", "smoke-E4")
    auxiliary_enabled = full or arm in ("E1", "E3", "smoke", "E4", "smoke-E4")
    fine_names = arm in ("E4","smoke-E4")
    if fine_names:
        from scripts.semantic_overlap import e4_inputs
        e4_inputs.verify()
        opt["train"]["rnc_type"] = "fine_names"
        opt["train"]["rnc_options"]["allow_empty"] = True
    dsopt = dict(opt["datasets"]["train_dataset"])
    for k in ("name","type","subset_manifest","load_anatomy"):
        dsopt.pop(k)
    dsopt["data_root"] = str(train)
    opt["datasets"] = dict(common=dsopt, annotated="vertices/fitting.json", validation="vertices/validation.json",
                           additional="additional.json" if expanded else None)
    if full:
        opt["datasets"]["additional_anatomy"] = str(FULL / "vertices/additional_fitting.json")
    opt.update(manual_seed=seed, is_train=True, dist=False, world_size=1, rank=0)
    opt["path"]["models"] = str(out)
    opt["train"].pop("total_epochs")
    opt["train"].update(total_updates=updates, measure_extractor_gradients=False,
                        rnc_weight=weight if auxiliary_enabled else 0.)
    opt["train"]["schedulers"][NET].update(step_size=LR_STEP_SIZE)
    write(out / "config.json", opt)
    write(out / "additional.json", extra_manifest(train))
    set_random_seed(seed)
    model = build_model(opt)
    with patch("utils.geometry_util.compute_operators", side_effect=RuntimeError("operator cache miss")), \
         patch("utils.dino_util.compute_shape_dino_features", side_effect=RuntimeError("DINO cache miss")):
        fit = load_pairs(dsopt, EXPANSION / "vertices/fitting.json", True, model.device)
        val = load_pairs(dsopt, EXPANSION / "vertices/validation.json", True, model.device)
        extra_path = FULL / "vertices/additional_fitting.json" if full else out / "additional.json"
        extra = load_pairs(dsopt, extra_path, full, model.device) if expanded else {}
    if fine_names:
        e4_inputs.attach(fit, model.device)
        e4_inputs.attach(val, model.device)
    if full:
        frozen_extra = read(out / "additional.json")
        assert read(extra_path)["pairs"] == frozen_extra["pairs"]
        assert len(fit) == 50 and len(extra) == 44 and len(val) == 9
        assert set(fit).isdisjoint(extra)
        stats = read(FULL / "pair-supervision.json")["additional_fitting"] + read(EXPANSION / "pair-supervision.json")["fitting"]
        signal = {tuple(p["meshes"]): p for p in stats}
    init = dino_controls.initialization(model.networks[NET], seed) if dino else {}
    if dino and full:
        expected = read(dino_controls.historical(seed, "E5") / "supervision-hashes.json")
        assert expected == {p.name: sha(p) for p in (extra_path, FULL / "vertices/fitting.json")}
    if arm == "smoke-E8":
        from networks.semantic_overlap_network import SemanticOverlapNet
        expected = {}
        for matched_seed in (1234, 42, 2027):
            with torch.random.fork_rng(devices=[]):
                torch.random.default_generator.manual_seed(matched_seed)
                net = SemanticOverlapNet(use_dino=True)
                expected[str(matched_seed)] = dict(initial_sha256=network_digest(net),
                                                   **dino_controls.initialization(net, matched_seed))
        write(out / "initializations.json", expected)
        # Replay the production sampler before allocating six full budgets.
        keys = sorted({**fit, **extra})
        sampler = EnlargedSampler(keys, 1, 0)
        counts, order = Counter(), hashlib.sha256()
        for epoch in range(1, (updates + len(keys) - 1) // len(keys) + 1):
            sampler.set_epoch(epoch)
            for index in list(sampler)[:updates - (epoch - 1) * len(keys)]:
                pair = "|".join(keys[index])
                counts[pair] += 1
                order.update((pair + "\n").encode())
        parity = dict(pairs=len(keys), updates=sum(counts.values()), exposures=counts,
                      sample_order_sha256=order.hexdigest(), additional_sha256=sha(out / "additional.json"),
                      fitting_manifest_sha256=sha(EXPANSION / "vertices/fitting.json"),
                      validation_manifest_sha256=sha(EXPANSION / "vertices/validation.json"))
        for matched_seed in (1234, 42, 2027):
            dino_controls.verify_run(dict(seed=matched_seed, **parity))
        write(out / "sampler-parity.json", parity)
    if arm.startswith("smoke"):
        return smoke(model, fit, extra, val, out, full, weight, dino)
    training = {**fit, **extra}
    keys = sorted(training)
    sampler = EnlargedSampler(keys, 1, 0)
    initial = network_digest(model.networks[NET])
    if dino:
        expected = read(smoke_receipt.parent / "initializations.json")[str(seed)]
        assert read(smoke_receipt)["inference_input_check"]
        assert dict(initial_sha256=initial, **init) == expected
    if full and not dino:
        from scripts.semantic_overlap.e5_controls import references, finish
        assert all(r["initial_sha256"] == initial for r in references(seed).values())
    reference = None
    if updates > HISTORICAL_UPDATES:
        from scripts.semantic_overlap.dino_controls import historical
        reference_dir = historical(seed, arm)
        reference = read(reference_dir / "run.json")
        assert (initial, torch.cuda.get_device_name(), str(torch.__version__)) == (
            reference["initial_sha256"], reference["gpu"], reference["torch"])
        if full:
            assert read(reference_dir / "supervision-hashes.json") == {
                p.name: sha(p) for p in (extra_path, FULL / "vertices/fitting.json")}
    optimizer = model.optimizers[NET]
    scheduler = model.schedulers[NET]
    assert (scheduler.step_size, scheduler.gamma, scheduler.base_lrs) == (LR_STEP_SIZE, 0.5, [0.001])
    actual = {key: Counter() for key in keys} if full else {}
    order = hashlib.sha256()
    exposures = Counter()
    freq = Counter()
    checkpoints = {}
    curve = []
    selected = {}
    def record(step):
        with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
            splits = [("annotated_fitting",fit),("validation",val)]
            if full and step in endpoints:
                splits.insert(1, ("full_fitting",training))
            for split, pairs in splits:
                summary, rows = evaluate(model, pairs, step in (0, 7500) or step in endpoints, weight)
                curve.append(dict(step=step, split=split, **summary))
                if split=="validation" or step in endpoints:
                    write(out / f"{split}-{step}.json", rows)
        write(out / "curve.json", curve)
        print(arm, step, "validation IoU", curve[-1]["iou"], flush=True)
        if save_selected:
            for metric, better in (("iou", max), ("bce", min)):
                current = curve[-1][metric]
                previous = selected.get(metric)
                if previous is None or (current != previous["value"] and better(current, previous["value"]) == current):
                    name = f"best-{metric}.pth"
                    model.save_model(save_filename=name)
                    selected[metric] = dict(step=step, value=current, file=name, sha256=sha(out / name))
            write(out / "selected.json", selected)
        if step and (step % 2500 == 0 or step in endpoints):
            name = f"step-{step}.pth"
            model.save_model(save_filename=name)
            checkpoints[name] = sha(out / name)
            write(out / "checkpoint-hashes.json", checkpoints)
    record(0)
    step = 0
    epoch = 0
    with ((out / "training-loss.csv").open("x", newline="") if dino else nullcontext()) as stream:
        if dino:
            log = csv.writer(stream)
            log.writerow(("step", "epoch", "pair", "lr", "bce", "anatomical_rnc", "weight", "weighted_rnc", "total"))
        while step < updates:
            epoch += 1
            sampler.set_epoch(epoch)
            for index in sampler:
                key = keys[index]
                step += 1
                model.curr_epoch, model.curr_iter = epoch, step
                active = auxiliary_enabled and (full or key in fit)
                model.rnc_weight = weight if active else 0.
                assert optimizer.param_groups[0]["lr"] == scheduler.base_lrs[0] * scheduler.gamma ** ((step - 1) // LR_STEP_SIZE)
                model.feed_data(training[key])
                for loss in model.loss_metrics.values():
                    if not loss.isfinite().item():
                        raise FloatingPointError((arm, step, key))
                freq["bce"] += 1
                freq["annotated_pair"] += int(full or key in fit)
                freq["aux_enabled"] += int(active)
                if active:
                    freq["nonzero_aux"] += int(model.loss_metrics["rnc_loss_weighted"].item() > 0)
                if full:
                    counts = actual[key]
                    loss = model.loss_metrics["rnc_loss_weighted"].item()
                    counts["positive" if loss > 0 else "zero"] += 1
                    pair = signal[key]
                    ties = [d["counts"]["tie_only"] for d in pair["directions"]]
                    counts["informative"] += int(pair["informative"])
                    counts["tie_only_pair"] += int(any(ties) and not pair["informative"])
                    counts["directions_with_tie_only_anchors"] += sum(n > 0 for n in ties)
                    counts["tie_only_anchors"] += sum(ties)
                if dino:
                    bce = model.loss_metrics["bce_loss"]
                    weighted = model.loss_metrics.get("rnc_loss_weighted")
                    log.writerow((step, epoch, "|".join(key), optimizer.param_groups[0]["lr"],
                                  bce.item(), model.raw_anatomical_loss.item() if active else "",
                                  model.rnc_weight, weighted.item() if active else 0.,
                                  (bce + weighted).item() if active else bce.item()))
                model.optimize_parameters()
                scheduler.step()
                order.update(("|".join(key)+"\n").encode())
                exposures["|".join(key)] += 1
                if step % 500 == 0 or step in endpoints:
                    if dino:
                        stream.flush()
                    record(step)
                if step == HISTORICAL_UPDATES and reference is not None:
                    prefix = dict(updates=step, sample_order_sha256=order.hexdigest(),
                                  exposures=dict(exposures), counts=dict(freq),
                                  fitting_manifest_sha256=sha(EXPANSION / "vertices/fitting.json"),
                                  validation_manifest_sha256=sha(EXPANSION / "vertices/validation.json"),
                                  additional_sha256=sha(out / "additional.json"))
                    assert all(prefix[k] == reference[k] for k in prefix), "Historical prefix controls differ"
                    prefix["identical_curve"] = curve == read(reference_dir / "curve.json")
                    prefix["identical_checkpoints"] = {
                        name: digest == reference["checkpoints"][name] for name, digest in checkpoints.items()}
                    write(out / "historical-prefix.json", prefix)
                if step == updates:
                    break
    assert {int(state["step"]) for state in optimizer.state.values()} == {updates}
    assert scheduler.last_epoch == updates
    if full:
        write(out / "supervision-hashes.json", {p.name: sha(p) for p in (extra_path, FULL / "vertices/fitting.json")})
        write(out / "aux-exposures.json", {"|".join(k): v for k,v in actual.items()})
    write(out / "run.json", dict(arm=arm, job=os.environ["SLURM_JOB_ID"], gpu=torch.cuda.get_device_name(),
          torch=str(torch.__version__), seed=seed, **init, initial_sha256=initial, sample_order_sha256=order.hexdigest(),
          pairs=len(keys), updates=step, counts=freq, exposures=exposures, checkpoints=checkpoints,
          output=str(out.resolve()), fitting_manifest_sha256=sha(EXPANSION/"vertices/fitting.json"),
          validation_manifest_sha256=sha(EXPANSION/"vertices/validation.json"), additional_sha256=sha(out/"additional.json")))

    if dino:
        dino_controls.verify_run(read(out / "run.json"))
    if arm == "E5" and updates == HISTORICAL_UPDATES:
        finish(model, training, out, seed)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("arm", choices=("smoke","smoke-E4","E0","E1","E2","E3","E4","E5","smoke-E5","E6","smoke-E6","E7","E8","smoke-E8"))
    parser.add_argument("out", type=Path)
    parser.add_argument("--train", type=Path, required=True)
    parser.add_argument("--updates", type=int, default=HISTORICAL_UPDATES)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--save-selected", action="store_true")
    parser.add_argument("--smoke-receipt", type=Path)
    args = parser.parse_args()
    if args.arm in ("E7", "E8") and args.smoke_receipt is None:
        parser.error("E7/E8 require --smoke-receipt from smoke-E8")
    run(args.arm, args.out, args.train, args.seed, args.save_selected, args.smoke_receipt, args.updates)
