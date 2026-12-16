"""Export both sides of each reserved pair with the historical overlap head outputs."""
import base64
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from datasets.anatomical_partialsmal_dataset import AnatomicalPartialSMALDataset, check_file
from metrics.overlap_metric import calculate_overlap_iou
from networks.semantic_overlap_network import SemanticOverlapNet
from scripts.semantic_overlap.descriptor_eval.score import MANIFEST, ROOT, WORK
from scripts.semantic_overlap.dino_controls import historical
from scripts.semantic_overlap.descriptor_eval.within_region import read
from utils.collate_utils import custom_collate_fn

OUT = ROOT / "overlap-error-viewer"
STEP, SEED = 15200, 1234


def pack(values, dtype):
    return base64.b64encode(np.asarray(values, dtype=dtype).tobytes()).decode("ascii")


def geometry(shape):
    xyz = shape["verts"][0].cpu().numpy()
    faces = shape["faces"][0].cpu().numpy()
    gt = shape["partiality_mask"].flatten().cpu().numpy()
    assert xyz.shape == (len(gt), 3) and np.isfinite(xyz).all()
    assert faces.shape[1] == 3 and 0 <= faces.min() <= faces.max() < len(gt) < 65536
    edges = np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]])
    boundary = np.unique(np.sort(edges[gt[edges[:, 0]] != gt[edges[:, 1]]], axis=1), axis=0)
    return dict(name=shape["name"][0], vertices=pack(xyz, "<f4"), faces=pack(faces, "<u2"),
                boundary=pack(boundary, "<u2"), gt=pack(gt, "u1"))


@torch.inference_mode()
def validation_pairs():
    for line in (ROOT / "e6-lambda005/validation-cache.sha256").read_text().splitlines():
        digest, name = line.split()
        if name.startswith(("train/dino/", "train/diffusion/")):
            check_file(WORK / name, digest)
    common = read(historical(SEED, "E2") / "config.json")["datasets"]["common"]
    with patch("utils.geometry_util.compute_operators", side_effect=RuntimeError("operator cache miss")), \
         patch("utils.dino_util.compute_shape_dino_features", side_effect=RuntimeError("DINO cache miss")):
        dataset = AnatomicalPartialSMALDataset(**dict(common, data_root=str(WORK / "train")),
                                              subset_manifest=MANIFEST, load_anatomy=False)
        pairs = {tuple(p["meshes"]): custom_collate_fn([dataset[i]])
                 for i, p in enumerate(read(MANIFEST)["pairs"])}
    assert len(pairs) == 9
    return pairs


@torch.inference_mode()
def verified_predictions(pairs, arm, seed, *, return_logits=False):
    """Return verified directional probabilities or the original pre-sigmoid logits."""
    folder = historical(seed, arm)
    run = read(folder / "run.json")
    assert (run["arm"], run["seed"], run["updates"]) == (arm, seed, STEP)
    check_file(MANIFEST, run["validation_manifest_sha256"])
    path = Path("results/semantic_overlap") / folder.relative_to(ROOT) / f"step-{STEP}.pth"
    digest = read(folder / "checkpoint-hashes.json")[path.name]
    assert digest == run["checkpoints"][path.name]
    check_file(path, digest)
    state = torch.load(path, weights_only=True, map_location="cpu")
    assert state["iter"] == STEP
    net = SemanticOverlapNet().eval()
    net.load_state_dict(state["networks"]["semantic_overlap_net"], strict=True)
    archived = {(r["pair"], r["source"]): r for r in read(folder / f"validation-{STEP}.json")}
    assert len(archived) == 18
    predictions = {}
    for key, batch in pairs.items():
        first, second = batch["first"], batch["second"]
        _, _, lx, ly = net(first, second)
        for shape, logits in ((first, lx), (second, ly)):
            target = shape["partiality_mask"].reshape_as(logits)
            source = shape["name"][0]
            ref = archived.pop(("|".join(key), source))
            probs = logits.sigmoid().ravel().numpy()
            decision = (logits > 0).ravel().numpy()
            assert np.isfinite(probs).all()
            np.testing.assert_array_equal(probs > 0.5, decision)
            iou = calculate_overlap_iou(probs, target.ravel().numpy(), threshold=0.5)
            if iou != ref["iou"] or decision.mean() != ref["predicted_positive_fraction"]:
                raise ValueError(f"{arm} {key} {source}: IoU {iou} vs archived {ref['iou']}")
            bce = torch.nn.functional.binary_cross_entropy_with_logits(logits, target).item()
            np.testing.assert_allclose(bce, ref["bce"], rtol=2e-5, atol=1e-5)
            scores = logits.ravel().numpy() if return_logits else probs
            predictions[key, source] = (scores, ref["iou"])
    assert not archived
    print(f"{arm} seed {seed}: verified all 18 directions · SHA-256 {digest}", flush=True)
    return predictions, digest


def export():
    pairs = validation_pairs()
    records = {key: {s["name"][0]: geometry(s) for s in batch.values()} for key, batch in pairs.items()}
    for arm in ("E2", "E5"):
        predictions, _ = verified_predictions(pairs, arm, SEED)
        for (key, source), (probs, iou) in predictions.items():
            records[key][source][arm] = dict(probability=pack(probs, "<f4"), iou=iou)
    data = [[meshes[name] for name in key] for key, meshes in records.items()]
    template = Path(__file__).with_name("overlap_viewer.html").read_text()
    assert template.count("__PAIR_DATA__") == 1
    OUT.mkdir(exist_ok=True)
    (OUT / "viewer.html").write_text(template.replace("__PAIR_DATA__", json.dumps(data, separators=(",", ":"))))


if __name__ == "__main__":
    export()
