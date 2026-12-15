"""Overlap-only training using the existing DeepShapeMatchingKit trainer."""
from pathlib import Path
import json

import torch
import torch.nn.functional as F

from .base_model import BaseModel
from losses.groupwise_rnc import anatomical_rnc_loss, groupwise_rnc_loss
from utils import get_root_logger
from utils.registry import MODEL_REGISTRY
from utils.tensor_util import to_device


def overlap_target(shape, logits):
    target = shape["partiality_mask"].reshape_as(logits).to(dtype=logits.dtype)
    if not torch.all((target == 0) | (target == 1)):
        raise ValueError("Expected binary ground-truth overlap")
    return target


def binary_overlap_metrics(logits, target):
    pred = logits > 0  # sigmoid(logits) > 0.5
    gt = target.bool()
    tp = (pred & gt).sum().item()
    fp = (pred & ~gt).sum().item()
    fn = (~pred & gt).sum().item()
    tn = (~pred & ~gt).sum().item()
    recall = tp / (tp + fn) if tp + fn else 0.0
    specificity = tn / (tn + fp) if tn + fp else 0.0
    rates = ([recall] if tp + fn else []) + ([specificity] if tn + fp else [])
    return {
        "iou": tp / (tp + fp + fn) if tp + fp + fn else 1.0,
        "balanced_accuracy": sum(rates) / len(rates),
        "precision": tp / (tp + fp) if tp + fp else 0.0,
        "recall": recall,
    }


@MODEL_REGISTRY.register()
class SemanticOverlapModel(BaseModel):
    def __init__(self, opt):
        if opt["num_gpu"] > 1:
            raise ValueError("Semantic overlap currently supports one GPU or CPU (batch size 1)")
        if not opt["is_train"]:
            ckpt = opt["path"].get("resume_state")
            if not ckpt or not Path(ckpt).is_file():
                raise FileNotFoundError(f"Missing test checkpoint: {ckpt}")
        super().__init__(opt)
        self.rnc_weight = float(opt.get("train", {}).get("rnc_weight", 0.0))
        self.rnc_options = opt.get("train", {}).get("rnc_options", {})
        self.anatomical = opt.get("train", {}).get("rnc_type") == "anatomical"
        self.measure_gradients = opt.get("train", {}).get("measure_extractor_gradients", False)
        self.gradient_metrics = {}
        if self.rnc_weight < 0:
            raise ValueError("rnc_weight must be nonnegative")

    def _forward_pair(self, data):
        data = to_device(data, self.device)
        x, y = data["first"], data["second"]
        fx, fy, lx, ly = self.networks["semantic_overlap_net"](x, y)
        if fx.shape[0] != 1 or fy.shape[0] != 1:
            raise ValueError("Expected batch size 1")
        return x, y, fx, fy, lx, ly

    def feed_data(self, data):
        x, y, fx, fy, lx, ly = self._forward_pair(data)
        bx = F.binary_cross_entropy_with_logits(lx, overlap_target(x, lx))
        by = F.binary_cross_entropy_with_logits(ly, overlap_target(y, ly))
        self.loss_metrics = {"bce_loss": 0.5 * (bx + by)}
        if self.rnc_weight and self.anatomical:
            loss = anatomical_rnc_loss(fx[0], fy[0], x["anatomical_ids"][0],
                                       y["anatomical_ids"][0], **self.rnc_options)
            self.raw_anatomical_loss = loss.detach()
            self.loss_metrics["rnc_loss_weighted"] = self.rnc_weight * loss
        elif self.rnc_weight:
            loss = groupwise_rnc_loss(
                fx[0], fy[0], x["region_ids"][0], y["region_ids"][0],
                x["text_embeddings"][0], y["text_embeddings"][0],
                **self.rnc_options,
            )
            self.loss_metrics["rnc_loss_weighted"] = self.rnc_weight * loss

        if self.measure_gradients:
            extractor = self.networks["semantic_overlap_net"].feature_extractor
            def norm(objective):
                grads = torch.autograd.grad(objective, tuple(extractor.parameters()), retain_graph=True,
                                            allow_unused=True)
                return torch.stack([g.detach().norm() for g in grads if g is not None]).norm()
            self.gradient_metrics = {"bce_extractor_grad_norm": norm(self.loss_metrics["bce_loss"])}
            if self.rnc_weight:
                aux_norm = norm(loss)
                self.gradient_metrics.update(rnc_extractor_grad_norm=aux_norm,
                                             weighted_rnc_extractor_grad_norm=self.rnc_weight * aux_norm)

    def get_loss_metrics(self):
        # BaseModel sums loss_metrics before backward. Keep diagnostics outside that dictionary.
        return {**super().get_loss_metrics(), **self.gradient_metrics}

    @torch.no_grad()
    def validation(self, dataloader, tb_logger, update=True):
        self.eval()
        rows = []
        for data in dataloader:
            x, y, _, _, lx, ly = self._forward_pair(data)
            for shape, logits in ((x, lx), (y, ly)):
                target = overlap_target(shape, logits)
                metrics = binary_overlap_metrics(logits, target)
                metrics["bce"] = F.binary_cross_entropy_with_logits(logits, target).item()
                rows.append(metrics)
        if not rows:
            raise ValueError("Empty evaluation dataset")
        summary = {k: sum(row[k] for row in rows) / len(rows) for k in rows[0]}
        logger = get_root_logger()
        logger.info("Overlap evaluation (%d directional masks): %s", len(rows),
                    " | ".join(f"{k}: {v:.6f}" for k, v in summary.items()))
        if tb_logger is not None:
            for k, v in summary.items():
                tb_logger.add_scalar(f"overlap/{k}", v, self.curr_iter)
        # For the fixed-budget training configuration this is called only at
        # the end, on training data for diagnostics. Never select on test.
        if update and self.opt["is_train"]:
            self.best_metric = -summary["iou"]
            self.best_networks_state_dict = self._get_networks_state_dict()
            self.no_improvement_counter = 0
            self.save_model(net_only=False, best=True, save_filename="best.pth")
        elif not self.opt["is_train"]:
            out = Path(self.opt["path"]["results_root"])
            out.mkdir(parents=True, exist_ok=True)
            (out / "overlap_metrics.json").write_text(json.dumps(summary, indent=2) + "\n")
        self.train()
        return summary
